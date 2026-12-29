"""Fixed-pelvis XCBOT V14 fixture. Joint gains and armatures follow SuperMimic."""

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

from .excitation import MAX_HZ, bandlimit, motor_commands, waveform
from .parallel_ankle.kinematics import DEFAULT_GEOMETRY, ParallelAnkle

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
PARAMETERS = ["armature", "damping", "frictionloss", "bias", "delay"]
# Passive damping is separate from velocity feedback Kd. Delay is in recorded feedback samples.
BOUNDS = np.array([[1e-6, 0.4], [0.0, 10.0], [0.0, 0.5], [-0.1, 0.1], [0.0, 10.0]])
# (physics step in seconds, number of physics steps per position command)
TIMING = {"pace": (0.0025, 1), "supermimic": (0.005, 4)}
SAMPLE_DT = TIMING["pace"][0]


def provenance():
    source = json.loads((ASSETS / "provenance.json").read_text())
    hashes = {**source["files_sha256"], "display.json": source["display_sha256"]}
    for name, sha in hashes.items():
        if hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Stale XCBOT asset {name}. Check tools/sync_xcbot.py")
    return source


def load_mechanics(parameters_root=None):
    """Optional partial sysid run. Only transfer joint-side mechanical fields."""
    source = provenance()
    actuators = json.loads((ASSETS / "actuators.json").read_text())
    parameters = {
        name: dict(armature=cfg["armature"], damping=0.0, frictionloss=0.0)
        for name, cfg in actuators.items()
    }
    if parameters_root is None:
        return parameters
    folder = Path(parameters_root)
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        manifest.get("source") != source
        or manifest.get("joint_names") != list(actuators)
        or manifest.get("status") != "completed"
        or manifest.get("parameters") != PARAMETERS
        or manifest.get("exploratory_only", False)
        or manifest.get("backend") == "isaac"
    ):
        raise ValueError("Expected a completed sysid run for these XCBOT assets")
    selected = manifest["selected_joints"]
    if (
        not selected
        or manifest.get("completed_joints") != selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(actuators)
    ):
        raise ValueError("Invalid XCBOT joint selection")
    for name in selected:
        row = json.loads((folder / name / "best_parameters.json").read_text())
        values = np.asarray([row["parameters"][key] for key in PARAMETERS[:3]], dtype=float)
        if (
            row["joint"] != name
            or values.shape != (3,)
            or not np.all(np.isfinite(values))
            or np.any(values < BOUNDS[:3, 0])
            or np.any(values > BOUNDS[:3, 1])
        ):
            raise ValueError(f"Invalid mechanical parameters for {name}")
        parameters[name] = dict(zip(PARAMETERS[:3], values.tolist()))
    return parameters


LEG_JOINTS = tuple(
    f"{side}_{axis}_joint"
    for side in ("left", "right")
    for axis in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
)


def default_pose(names):
    """HNU_R1_DEFAULT_KEYFRAME in the model's joint order."""
    values = json.loads((ASSETS / "default_pose.json").read_text())
    return np.array([values[name] for name in names])


def assembly_pose(names):
    """Auxiliary delay fixtures start with unloaded cranks at assembly zero."""
    pose = default_pose(names)
    for i, name in enumerate(names):
        if "_ankle_" in name:
            pose[i] = 0.0
    return pose


def _compile_urdf(source):
    urdf = ET.parse(ASSETS / "xcbot_v14.urdf").getroot()
    # Match the mjlab body inventory, retaining the head mass and inertia.
    for joint in urdf.findall("joint"):
        if joint.get("name") in source["fixed_joints"]:
            joint.set("type", "fixed")
        elif joint.find("child").get("link") in source["excluded_links"]:
            if joint.get("type") != "fixed":
                raise ValueError("Cannot omit a movable XCBOT link")
            urdf.remove(joint)
    for link in urdf.findall("link"):
        if link.get("name") in source["excluded_links"]:
            urdf.remove(link)
        for geom in link.findall("visual") + link.findall("collision"):
            link.remove(geom)
    compiler = urdf.find("mujoco/compiler")
    compiler.set("fusestatic", "false")
    compiler.attrib.pop("meshdir", None)
    return mujoco.MjModel.from_xml_string(ET.tostring(urdf, encoding="unicode"))


def validate_actuators(model, actuators):
    for name, cfg in actuators.items():
        if not BOUNDS[0, 0] <= cfg["armature"] <= BOUNDS[0, 1]:
            raise ValueError(f"Nominal armature outside identification bounds for {name}")
        if cfg["effort"] > model.jnt_actfrcrange[model.joint(name).id, 1] + 1e-8:
            raise ValueError(f"Recorded effort exceeds XCBOT limit for {name}")


def validate_recordings(train, valid):
    """Check the offline fixture without starting a rollout or clipping encoder data."""
    model = _compile_urdf(provenance())
    names = train["joint_names"]
    validate_actuators(model, train["metadata"]["actuators"])
    limits = model.jnt_range[[model.joint(n).id for n in names]]
    # Encoder frame and physical frame may differ by a fitted offset.
    lo, hi = limits[:, 0] - BOUNDS[3, 1], limits[:, 1] - BOUNDS[3, 0]
    for label, record in (("train", train), ("validation", valid)):
        for key in ("applied_dof_pos", "dof_pos"):
            x = record[key]
            invalid = np.flatnonzero((x.min(0) < lo - 1e-6) | (x.max(0) > hi + 1e-6))
            if invalid.size:
                raise ValueError(
                    f"{label} {key} outside URDF and bias bounds for {names[invalid[0]]}. Check units and zero calibration"
                )


def prepare_model(path, *, mechanics=None, dt=SAMPLE_DT, actuators=None):
    """Build a standalone MJCF with all passive mechanical parameters serialized."""
    model = _compile_urdf(provenance())
    if actuators is None:
        actuators = json.loads((ASSETS / "actuators.json").read_text())
    names = [model.joint(i).name for i in range(model.njnt)]
    if len(names) != 29 or names != list(actuators):
        raise ValueError("XCBOT V14 joint order differs from actuator definitions")
    if mechanics is None:
        mechanics = {
            name: dict(armature=cfg["armature"], damping=0.0, frictionloss=0.0)
            for name, cfg in actuators.items()
        }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveLastXML(str(path), model)
    scene = ET.parse(path)
    root = scene.getroot()
    world = root.find("worldbody")
    world.find("body[@name='pelvis']").set("pos", "0 0 1.2")
    # The original STL files are unnecessary for a contact-free fixture.
    display = json.loads((ASSETS / "display.json").read_text())
    for name, geoms in display.items():
        body = world.find(f".//body[@name='{name}']")
        for geom in geoms:
            geom.update(contype="0", conaffinity="0", density="0", group="2", rgba=".45 .58 .75 1")
            ET.SubElement(body, "geom", geom)
    # Massless toe reference frames are added by HNU_R1.xml after URDF export.
    for side in ("left", "right"):
        foot = world.find(f".//body[@name='{side}_ankle_roll_link']")
        ET.SubElement(foot, "body", name=f"{side}_toe_link", pos="0.085 0 -0.02")
    ET.SubElement(
        world,
        "geom",
        name="display_floor",
        type="plane",
        size="3 3 .1",
        pos="0 0 0",
        rgba=".18 .22 .28 1",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(world, "light", pos="1 1 4", dir="-1 -1 -3", diffuse=".8 .8 .8")
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(dt))
    option.set("integrator", "implicitfast")
    validate_actuators(model, actuators)
    actuator = ET.SubElement(root, "actuator")
    for name, cfg in actuators.items():
        kp, kd, effort = cfg["kp"], cfg["kd"], cfg["effort"]
        joint = world.find(f".//joint[@name='{name}']")
        for field in PARAMETERS[:3]:
            joint.set(field, str(mechanics[name][field]))
        ET.SubElement(
            actuator,
            "general",
            name="pd_" + name,
            joint=name,
            gainprm=str(kp),
            biastype="affine",
            biasprm=f"0 {-kp} {-kd}",
            forcelimited="true",
            forcerange=f"{-effort} {effort}",
        )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1000", offheight="760")
    ET.SubElement(visual, "headlight", ambient=".45 .45 .45", diffuse=".65 .65 .65")
    ET.indent(scene)
    scene.write(path, encoding="unicode")
    compiled = mujoco.MjModel.from_xml_path(str(path))
    if not np.isclose(compiled.body_mass.sum(), model.body_mass.sum(), atol=1e-8):
        raise ValueError("Display primitives changed robot mass")
    return compiled, names


class R1Simulator:
    def __init__(
        self, model, names, threads=4, decimation=1, reference="nominal", *, geometry=DEFAULT_GEOMETRY
    ):
        self.base = model
        self.names = names
        self.n = len(names)
        self.dt = model.opt.timestep
        self.decimation = decimation
        ids = np.array([model.joint(name).id for name in names])
        self.qids = model.jnt_qposadr[ids]
        self.dids = model.jnt_dofadr[ids]
        self.aids = np.array([model.actuator("pd_" + name).id for name in names])
        self.pool = rollout.Rollout(nthread=threads)
        self.datas = [mujoco.MjData(model) for _ in range(threads)]
        self.models = []
        self.info = {"engine": "MuJoCo", "version": mujoco.__version__, "threads": threads}
        self.nominal = np.column_stack(
            (
                model.dof_armature[self.dids],
                model.dof_damping[self.dids],
                model.dof_frictionloss[self.dids],
                np.zeros((self.n, 2)),
            )
        )
        self.hold = default_pose(names)
        self.truth = self.nominal.copy()
        if reference == "perturbed":
            # Test rig only. At an upper stop the bias must point inwards.
            self.truth[:, 1:] = [1.0, 0.05, 0.025, round(0.010 / self.dt)]
            self.truth[self.hold + 0.025 > model.jnt_range[ids, 1], 3] = -0.025
        self.geometry = geometry

    @cached_property
    def ankles(self):
        # Imported records already contain joint-space observations. Only
        # planning and synthetic collection need to instantiate the linkage.
        ankles = {}
        for side in ("left", "right"):
            indices = [self.names.index(f"{side}_ankle_{axis}_joint") for axis in ("pitch", "roll")]
            ankles[side] = (ParallelAnkle(side, self.geometry), indices)
        return ankles

    def commands(self, joints, duration=8.0, f0=0.2, f1=MAX_HZ, amplitude=0.18):
        """Only the specified joint or all twelve leg axes receive excitation."""
        selected = [joints] if isinstance(joints, str) else list(joints)
        if len(selected) != 1 and tuple(selected) != LEG_JOINTS:
            raise ValueError("Select one joint or the complete lower body")
        if not np.isfinite(amplitude) or amplitude <= 0:
            raise ValueError("Expected a positive finite amplitude")
        if not (0 < f0 <= MAX_HZ and 0 < f1 <= MAX_HZ):
            raise ValueError("Excitation frequencies must be positive and at most 3 Hz")
        dt = self.dt * self.decimation
        count = round(duration / dt)
        t = np.arange(count) * dt
        cmd = np.tile(self.hold, (count, 1))
        for i, name in enumerate(selected):
            j = self.names.index(name)
            lo, hi = self.base.joint(name).range
            lower, upper = self.hold[j] - lo, hi - self.hold[j]
            if min(lower, upper) < 0:
                raise ValueError(f"Default pose outside URDF range for {name}")
            if min(lower, upper) == 0:
                # Elbows and wrist roll start exactly at a hard stop. Squaring
                # a half-band signal gives an inward excursion of at most 3 Hz.
                wave = waveform(t, duration, f0 / 2, f1 / 2, channel=i) ** 2
                amp = min(amplitude, hi - lo) * (1 if lower == 0 else -1)
            else:
                wave = waveform(t, duration, f0, f1, channel=i)
                amp = min(amplitude, lower, upper)
            cmd[:, j] += amp * wave
        times = np.arange(count * self.decimation) * self.dt
        return times, np.repeat(cmd, self.decimation, axis=0)

    def plan(self, joints, **options):
        """Plan a joint-space experiment without creating observations."""
        t, desired = self.commands(joints, **options)
        applied = desired.copy()
        signals = {}
        for side, (ankle, indices) in self.ankles.items():
            # Filter nonlinear IK harmonics on the command clock, then decode
            # what the two drives actually receive, including any cross-axis error.
            q = desired[:: self.decimation, indices]
            motors = motor_commands(ankle, q, self.dt * self.decimation)
            decoded = ankle.forward(motors, initial=self.hold[indices])
            signals[f"{side}_decoded_target_rad"] = np.repeat(decoded, self.decimation, axis=0)
            # Nonlinear FK can reintroduce harmonics. Project only the commanded
            # axes back into the passband. Keep the other PD setpoints at q0.
            active = np.ptp(q, axis=0) > 0
            if active.any():
                offset = decoded[:, active] - decoded[:, active].mean(axis=0)
                effective = q.copy()
                effective[:, active] = q[0, active] + bandlimit(
                    offset, self.dt * self.decimation, normalize=False
                )
                applied[:, indices] = np.repeat(effective, self.decimation, axis=0)
            signals[f"{side}_motor_command_rad"] = np.repeat(motors, self.decimation, axis=0)
        return dict(time=t, des_dof_pos=desired, applied_dof_pos=applied, **signals)

    def reference_parameters(self, joints):
        """Synthetic generator only. Unselected actuators remain nominal."""
        selected = [joints] if isinstance(joints, str) else joints
        ids = [self.names.index(name) for name in selected]
        parameters = self.nominal.copy()
        parameters[ids] = self.truth[ids]
        parameters[:, 4] = self.truth[ids[0], 4]
        return parameters

    def collect(self, joints, **options):
        """Generate synthetic observations. The estimator never calls this method."""
        signals = self.plan(joints, **options)
        selected = [joints] if isinstance(joints, str) else joints
        truth = self.reference_parameters(selected)
        params = truth[[self.names.index(name) for name in selected]]
        observed = self.simulate(
            selected, params[None], signals["applied_dof_pos"], full=True, initial=self.hold
        )[0]
        for side, (ankle, indices) in self.ankles.items():
            bias = truth[indices, 3]
            motor_position = ankle.inverse(observed[:, indices] + bias)
            signals[f"{side}_motor_position_rad"] = motor_position
            observed[:, indices] = ankle.forward(motor_position, initial=self.hold[indices]) - bias
        return dict(dof_pos=observed, **signals)

    def simulate(self, joints, params, targets, full=False, *, initial):
        """One full-body rollout per candidate, changing all selected axes together."""
        single = isinstance(joints, str)
        selected = [joints] if single else joints
        ids = [self.names.index(name) for name in selected]
        params = np.asarray(params, dtype=float)
        if params.ndim != 3 or params.shape[1:] != (len(ids), len(PARAMETERS)):
            raise ValueError("MuJoCo expects [batch, selected joints, 5] joint parameters")
        batch = len(params)
        steps = len(targets)
        while len(self.models) < batch:
            self.models.append(copy.copy(self.base))
        states = np.zeros((batch, mujoco.mj_stateSize(self.base, mujoco.mjtState.mjSTATE_FULLPHYSICS)))
        controls = np.empty((batch, steps, self.base.nu))
        physical = np.tile(self.nominal, (batch, 1, 1))
        physical[:, ids] = params
        # PACE: q_enc = q - b. Match the first measured encoder sample
        # exactly and use the same biased feedback inside the position servo.
        states[:, 1 + self.qids] = np.asarray(initial) + physical[:, :, 3]
        # The shared command delay is applied after offline signal preparation.
        # All simultaneously excited axes see the same delayed command frame.
        if np.any(params[:, :, 4] != params[:, :1, 4]):
            raise ValueError("This task uses one common delay for all commands")
        samples = np.arange(steps)
        for i, p in enumerate(physical):
            model = self.models[i]
            model.dof_armature[self.dids] = p[:, 0]
            model.dof_damping[self.dids] = p[:, 1]
            model.dof_frictionloss[self.dids] = p[:, 2]
            delay = int(params[i, 0, 4])
            # Kp*(target - (q-b)) is implemented by commanding target+b.
            controls[i][:, self.aids] = targets[np.maximum(samples - delay, 0)] + p[:, 3]
        result, _ = self.pool.rollout(self.models[:batch], self.datas, states, controls)
        physical_q = np.concatenate(
            [states[:, None, 1 : 1 + self.base.nq], result[:, :-1, 1 : 1 + self.base.nq]], axis=1
        )
        encoder = physical_q[:, :, self.qids] - physical[:, None, :, 3]
        if not np.isfinite(encoder).all():
            raise FloatingPointError("Nonfinite MuJoCo rollout")
        if full:
            return encoder
        return encoder[:, :, ids[0] if single else ids]

    def close(self):
        self.pool.close()
