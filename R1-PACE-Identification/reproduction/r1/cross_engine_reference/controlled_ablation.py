"""只打开/关闭传动交叉项的严格配对试验，另带无交叉传动的反向检查。

以 XCBOT V14 的两自由度固定台架比较并联传动模型。
身体、坐标、初态、增益、力矩限幅、步长、参数范围和搜索预算完全相同。
唯一结构开关：两个电机是否同时影响pitch/roll（T矩阵的两个交叉项）。
"""

import argparse
import copy
import csv
import os
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
from mujoco import rollout
import numpy as np

from ..deps.cmaes import CMA
from ..excitation import MAX_HZ
from .signals import validate_signal
from .protocol import (
    KP,
    KD,
    EFFORT,
    SAMPLE_DT,
    SAMPLE_MS,
    STEP_DT,
    GRID_COUNT,
    DELAY_STEPS,
    model_hashes,
    write,
    sha,
    verify_records,
    resolve_reference,
)
from ..parallel_ankle.kinematics import ParallelAnkle
from ..parallel_ankle.delay import delayed_commands

MODES = ["cross_terms_off", "cross_terms_on"]
LABELS = {
    "cross_terms_off": "Cross transmission omitted",
    "cross_terms_on": "Cross transmission retained",
}
COLORS = {"cross_terms_off": "#d55e00", "cross_terms_on": "#0072b2"}
NAMES = [
    "armature_pitch",
    "armature_roll",
    "viscous_pitch",
    "viscous_roll",
    "coulomb_pitch",
    "coulomb_roll",
    "delay_upper_ms",
    "delay_lower_ms",
]
BOUNDS = np.array(
    [[1e-6, 0.1]] * 2 + [[0.0, 10.0]] * 2 + [[0.0, 0.5]] * 2 + [[0.0, DELAY_STEPS * SAMPLE_MS]] * 2
)


def parameters(xs):
    p = BOUNDS[:, 0] + (np.atleast_2d(xs) + 1) / 2 * (BOUNDS[:, 1] - BOUNDS[:, 0])
    p[:, 6:8] = np.floor(p[:, 6:8] / SAMPLE_MS + 0.5) * SAMPLE_MS
    return p


def build_pair(folder, source_urdf, side):
    """从同一份固定台架URDF只生成一次基础模型，再复制出配对模型。"""
    r = ET.parse(source_urdf).getroot()
    mj = ET.SubElement(r, "mujoco")
    ET.SubElement(mj, "compiler", balanceinertia="true", fusestatic="false")
    urdf = folder / "shared_fixture.urdf"
    urdf.write_text(ET.tostring(r, encoding="unicode"))
    model = mujoco.MjModel.from_xml_path(str(urdf))
    assert model.nv == 2
    base = folder / "shared_base.xml"
    mujoco.mj_saveLastXML(str(base), model)
    zeroJ = ParallelAnkle(side).jacobian(np.zeros(2))
    for mode in MODES:
        r = ET.parse(base).getroot()
        option = r.find("option")
        if option is None:
            option = ET.SubElement(r, "option")
        option.set("timestep", str(STEP_DT))
        option.set("integrator", "implicitfast")
        option.set("gravity", "0 0 -9.81")
        T = zeroJ.copy()
        if mode == "cross_terms_off":
            T[0, 1] = 0.0
            T[1, 0] = 0.0
        tendons = ET.SubElement(r, "tendon")
        acts = ET.SubElement(r, "actuator")
        for i, motor in enumerate(("upper", "lower")):
            tendon = ET.SubElement(tendons, "fixed", name=motor)
            for j, axis in enumerate(("pitch", "roll")):
                ET.SubElement(tendon, "joint", joint=f"{side}_ankle_{axis}_joint", coef=str(T[i, j]))
            ET.SubElement(
                acts,
                "general",
                name="pd_" + motor,
                tendon=motor,
                gainprm=str(KP),
                biastype="affine",
                biasprm=f"0 {-KP} {-KD}",
                forcelimited="true",
                forcerange=f"{-EFFORT} {EFFORT}",
            )
        ET.ElementTree(r).write(folder / f"{mode}.xml", encoding="unicode")
    return audit_pair(folder, zeroJ)


def audit_pair(folder, zeroJ):
    trees = [ET.parse(folder / f"{m}.xml").getroot() for m in MODES]
    coefs = [
        np.array([float(n.get("coef")) for n in t.findall("tendon/fixed/joint")]).reshape(2, 2)
        for t in trees
    ]
    assert np.allclose(coefs[1], zeroJ)
    assert coefs[0][0, 1] == coefs[0][1, 0] == 0
    assert np.array_equal(np.diag(coefs[0]), np.diag(coefs[1]))
    for t in trees:
        for node in t.findall("tendon/fixed/joint"):
            node.set("coef", "IGNORED_FOR_STRUCTURE_AUDIT")
    assert ET.tostring(trees[0]) == ET.tostring(trees[1]), (
        "Pair differs in more than tendon coefficients"
    )
    models = [mujoco.MjModel.from_xml_path(str(folder / f"{m}.xml")) for m in MODES]
    fields = [
        "body_mass",
        "body_inertia",
        "body_pos",
        "body_quat",
        "qpos0",
        "jnt_axis",
        "jnt_pos",
        "jnt_range",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
        "dof_armature",
        "dof_damping",
        "dof_frictionloss",
    ]
    for f in fields:
        assert np.array_equal(getattr(models[0], f), getattr(models[1], f)), f
    audit = {
        "identical_except_cross_transmission_coefficients": True,
        "different_coefficients": [[0, 1], [1, 0]],
        "matrices": {m: a.tolist() for m, a in zip(MODES, coefs)},
        "equal_model_fields": fields,
        "nq": models[0].nq,
        "nv": models[0].nv,
        "motor_kp": KP,
        "motor_kd": KD,
        "effort_limit_Nm": EFFORT,
        "physics_dt_s": STEP_DT,
        "parameter_dimension_each": 8,
    }
    write(folder / "pair_structure_audit.json", audit)
    return audit


class MatchedTransmission:
    def __init__(self, path, side, threads=2):
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.ids = [self.model.joint(f"{side}_ankle_{axis}_joint").id for axis in ("pitch", "roll")]
        self.dofs = self.model.jnt_dofadr[self.ids]
        self.qids = self.model.jnt_qposadr[self.ids]
        self.aids = [self.model.actuator("pd_" + m).id for m in ("upper", "lower")]
        self.pool = rollout.Rollout(nthread=threads)
        self.datas = [mujoco.MjData(self.model) for _ in range(threads)]
        self.models = []
        self.substeps = round(SAMPLE_DT / self.model.opt.timestep)
        if not np.isclose(self.substeps * self.model.opt.timestep, SAMPLE_DT):
            raise ValueError("Incompatible sample and integration periods")

    def predict(self, data, ps):
        ps = np.atleast_2d(ps)
        while len(self.models) < len(ps):
            self.models.append(copy.copy(self.model))
        for m, p in zip(self.models, ps):
            m.dof_armature[self.dofs] = p[:2]
            m.dof_damping[self.dofs] = p[2:4]
            m.dof_frictionloss[self.dofs] = p[4:6]
        targets = delayed_commands(data["time_s"], data["motor_command_rad"], ps[:, 6:8])
        controls = np.empty((len(ps), len(data["time_s"]), self.model.nu))
        controls[:, :, self.aids] = targets
        controls = np.repeat(controls, self.substeps, axis=1)
        initial = np.zeros(
            (len(ps), mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        )
        state, _ = self.pool.rollout(self.models[: len(ps)], self.datas, initial, controls)
        starts = np.concatenate((initial[:, None], state[:, :-1]), axis=1)[:, :: self.substeps]
        q = starts[:, :, 1 + self.qids]
        if not np.isfinite(q).all():
            raise FloatingPointError("Nonfinite matched pair prediction")
        return q

    def close(self):
        self.pool.close()


def prepare(out, reference, generations=120, population=10):
    rp = json.loads((reference / "protocol.json").read_text())
    if generations < 1 or population < 2:
        raise ValueError("CMA-ES requires generations >= 1 and population >= 2")
    if rp.get("max_excitation_hz") != MAX_HZ:
        raise ValueError("Regenerate XCBOT reference records with the 3 Hz excitation limit")
    if rp["model_sha256"] != model_hashes():
        raise ValueError("Reference and candidate model specifications differ")
    verify_records(reference)
    out.mkdir(parents=True, exist_ok=False)
    for side in ("left", "right"):
        folder = out / "models" / side
        folder.mkdir(parents=True)
        a = reference / "parallel_linkage" / side / f"bullet_fixture_{side}.urdf"
        b = reference / "separate_axes_control" / side / f"bullet_separate_{side}.urdf"
        assert a.read_bytes() == b.read_bytes(), (
            "Fixture URDF specifications differ across reference objects"
        )
        build_pair(folder, a, side)
    protocol = {
        "reference_root": os.path.relpath(reference.resolve(), out.resolve().parent),
        "model_sha256": rp["model_sha256"],
        "max_excitation_hz": rp["max_excitation_hz"],
        "objects": rp["reference_objects"],
        "train": rp["train"],
        "holdout": rp["holdout"],
        "seeds": rp["noise_seeds"],
        "reference_manifest_sha256": sha(reference / "frozen_reference_manifest.json"),
        "modes": MODES,
        "generations": generations,
        "population": population,
        "cma_evaluations_each": generations * population,
        "training_only_delay_grid_each": GRID_COUNT,
        "parameters": NAMES,
        "bounds": BOUNDS.tolist(),
        "known_encoder_bias_rad": [0.0, 0.0],
        "primary_question": "Under identical conditions, does retaining cross-transmission terms improve held-out prediction of a parallel mechanism?",
        "negative_control": "On a separate-axis transmission, retaining spurious cross terms should NOT win systematically.",
        "only_structural_difference": "two off-diagonal fixed-tendon transmission coefficients",
        "no_hardware_claim": True,
        "no_controller_tracking_claim": True,
        "reference_specification_shared": "XCBOT V14 URDF and nominal parallel linkage geometry",
        "parameter_selection": "training MSE only; all fits finish before evaluation loads held-out arrays",
        "source_sha256": sha(Path(__file__)),
        "reference_limitations": [
            "parallel plant has physical link inertia; both tested approximations omit it",
            "on model is a zero-pose linearization, not the latest full physical closed chain",
            "result is conditional on the declared virtual fixtures, not real R1 accuracy",
        ],
    }
    write(out / "protocol.json", protocol)


def record(out, obj, side, kind, seed):
    protocol = json.loads((out / "protocol.json").read_text())
    reference = resolve_reference(out, protocol)
    manifest = json.loads((reference / "frozen_reference_manifest.json").read_text())
    rel = f"{obj}/{side}/{kind}_seed{seed}.npz"
    assert sha(reference / rel) == manifest["files"][rel]
    with np.load(reference / rel) as z:
        data = {k: z[k].copy() for k in z.files}
    validate_signal(data["time_s"], data["motor_command_rad"], SAMPLE_DT)
    return data, manifest["files"][rel]


def cma_fit(score, transform, dimension, generations, population, seed, folder):
    opt = CMA(
        mean=np.zeros(dimension),
        sigma=0.5,
        population_size=population,
        bounds=np.tile([-1.0, 1.0], (dimension, 1)),
        seed=seed,
    )
    best_score = np.inf
    best = None
    history = []
    start = time.perf_counter()
    for g in range(generations):
        xs = np.array([opt.ask() for _ in range(population)])
        if g == 0:
            xs[0] = 0.0
        ps = transform(xs)
        values = score(ps)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite training loss")
        index = int(np.argmin(values))
        if values[index] < best_score:
            best_score, best = float(values[index]), ps[index].copy()
        opt.tell([(x, float(y)) for x, y in zip(xs, values)])
        history.append(
            {
                "generation": g + 1,
                "candidate_evaluations": (g + 1) * population,
                "best_training_rmse_mrad": float(np.sqrt(best_score) * 1000),
            }
        )
        if (g + 1) % 10 == 0 or g == 0:
            write(
                folder / "progress.json",
                {
                    "generation": g + 1,
                    "of": generations,
                    "training_rmse_mrad": np.sqrt(best_score) * 1000,
                    "wall_seconds": time.perf_counter() - start,
                },
            )
            print(folder, g + 1, "/", generations, "train mrad", np.sqrt(best_score) * 1000, flush=True)
    return best, {
        "training_rmse_mrad": float(np.sqrt(best_score) * 1000),
        "history": history,
        "candidate_evaluations": generations * population,
        "wall_seconds": time.perf_counter() - start,
    }


def fit(out, obj, side, mode):
    protocol = json.loads((out / "protocol.json").read_text())
    folder = out / obj / side / mode
    folder.mkdir(parents=True, exist_ok=True)
    sim = MatchedTransmission(out / "models" / side / f"{mode}.xml", side)
    try:
        for seed in protocol["seeds"]:
            dest = folder / f"seed{seed}"
            dest.mkdir(exist_ok=True)
            if (dest / "fit.json").exists():
                continue
            data, digest = record(out, obj, side, "train_chirp", seed)

            def score(ps):
                return np.mean((sim.predict(data, ps) - data["observed_encoder_rad"]) ** 2, axis=(1, 2))

            best, info = cma_fit(
                score, parameters, 8, protocol["generations"], protocol["population"], seed, dest
            )
            cma_best = best.copy()
            best_score = float(score([best])[0])
            # 每边都给完全相同的121次训练网格检查，减少离散延迟被CMA漏掉的影响。
            grid = np.array(
                [
                    (a, b)
                    for a in np.arange(DELAY_STEPS + 1) * SAMPLE_MS
                    for b in np.arange(DELAY_STEPS + 1) * SAMPLE_MS
                ]
            )
            for start in range(0, len(grid), 10):
                group = grid[start : start + 10]
                ps = np.tile(best, (len(group), 1))
                ps[:, 6:8] = group
                values = score(ps)
                i = int(np.argmin(values))
                if values[i] < best_score:
                    best, best_score = ps[i].copy(), float(values[i])
            info.update(
                parameters=best.tolist(),
                parameter_names=NAMES,
                cma_parameters_before_grid=cma_best.tolist(),
                training_rmse_mrad=float(np.sqrt(best_score) * 1000),
                training_sha256=digest,
                delay_grid_candidates=GRID_COUNT,
                holdout_used_for_selection=False,
                object=obj,
                side=side,
                mode=mode,
                seed=seed,
            )
            write(dest / "fit.json", info)
            print("MATCHED_FIT_DONE", obj, side, mode, seed, info["training_rmse_mrad"], flush=True)
    finally:
        sim.close()


def evaluate(out):
    protocol = json.loads((out / "protocol.json").read_text())
    fits = {
        (obj, side, mode, seed): json.loads(
            (out / obj / side / mode / f"seed{seed}/fit.json").read_text()
        )
        for obj in protocol["objects"]
        for side in ("left", "right")
        for mode in MODES
        for seed in protocol["seeds"]
    }
    rows = []
    for side in ("left", "right"):
        sims = {m: MatchedTransmission(out / "models" / side / f"{m}.xml", side) for m in MODES}
        try:
            for obj in protocol["objects"]:
                folder = out / obj / side / "evaluation"
                folder.mkdir(exist_ok=True)
                for seed in protocol["seeds"]:
                    for kind in protocol["holdout"]:
                        data, digest = record(out, obj, side, kind, seed)
                        saved = {"time_s": data["time_s"], "reference_rad": data["observed_encoder_rad"]}
                        for mode, sim in sims.items():
                            pred = sim.predict(data, [fits[obj, side, mode, seed]["parameters"]])[0]
                            error = pred - data["observed_encoder_rad"]
                            saved[mode + "_rad"] = pred
                            rows.append(
                                {
                                    "object": obj,
                                    "side": side,
                                    "seed": seed,
                                    "trajectory": kind,
                                    "mode": mode,
                                    "rmse_mrad": float(np.sqrt(np.mean(error**2)) * 1000),
                                    "pitch_rmse_mrad": float(np.sqrt(np.mean(error[:, 0] ** 2)) * 1000),
                                    "roll_rmse_mrad": float(np.sqrt(np.mean(error[:, 1] ** 2)) * 1000),
                                    "max_abs_error_mrad": float(np.max(np.abs(error)) * 1000),
                                    "reference_sha256": digest,
                                }
                            )
                        np.savez_compressed(folder / f"{kind}_seed{seed}.npz", **saved)
        finally:
            for sim in sims.values():
                sim.close()
    summary = {}
    for obj in protocol["objects"]:
        summary[obj] = {}
        for side in ("left", "right"):
            modes = {}
            for mode in MODES:
                subset = [r for r in rows if (r["object"], r["side"], r["mode"]) == (obj, side, mode)]
                modes[mode] = {
                    "rmse_mrad": float(np.sqrt(np.mean([r["rmse_mrad"] ** 2 for r in subset]))),
                    "pitch_rmse_mrad": float(
                        np.sqrt(np.mean([r["pitch_rmse_mrad"] ** 2 for r in subset]))
                    ),
                    "roll_rmse_mrad": float(
                        np.sqrt(np.mean([r["roll_rmse_mrad"] ** 2 for r in subset]))
                    ),
                    "seed_rmse_mrad": {
                        str(s): float(
                            np.sqrt(np.mean([r["rmse_mrad"] ** 2 for r in subset if r["seed"] == s]))
                        )
                        for s in protocol["seeds"]
                    },
                }
            paired_wins = sum(
                next(
                    r["rmse_mrad"]
                    for r in rows
                    if (r["object"], r["side"], r["seed"], r["trajectory"], r["mode"])
                    == (obj, side, seed, kind, MODES[1])
                )
                < next(
                    r["rmse_mrad"]
                    for r in rows
                    if (r["object"], r["side"], r["seed"], r["trajectory"], r["mode"])
                    == (obj, side, seed, kind, MODES[0])
                )
                for seed in protocol["seeds"]
                for kind in protocol["holdout"]
            )
            summary[obj][side] = {
                "modes": modes,
                "cross_on_wins": paired_wins,
                "paired_records": len(protocol["seeds"]) * len(protocol["holdout"]),
            }
    write(
        out / "summary.json",
        {
            "summary": summary,
            "all_24_fits_finished_before_evaluation": True,
            "metric_rows": len(rows),
            "synthetic_only": True,
        },
    )
    write(out / "all_cases.json", rows)
    with (out / "cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report(out, summary, protocol)


def report(out, summary, protocol):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    locations = [(o, s) for o in protocol["objects"] for s in ("left", "right")]
    fig, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
    for index, mode in enumerate(MODES):
        x = np.arange(4) + (index - 0.5) * 0.3
        vals = [summary[o][s]["modes"][mode]["rmse_mrad"] for o, s in locations]
        ax.bar(x, vals, 0.28, color=COLORS[mode], label=LABELS[mode])
        for xi, value, (obj, side) in zip(x, vals, locations):
            ax.text(xi, value * 1.12, f"{value:.3f}", ha="center", fontsize=9)
            dots = list(summary[obj][side]["modes"][mode]["seed_rmse_mrad"].values())
            ax.plot([xi] * len(dots), dots, "k.", ms=4)
    ax.set_yscale("log")
    ax.set(ylabel="Held-out joint prediction RMSE [mrad, log scale]")
    ax.set_xticks(
        np.arange(4),
        [
            "Parallel linkage\nLeft",
            "Parallel linkage\nRight",
            "Separate-axis control\nLeft",
            "Separate-axis control\nRight",
        ],
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    budget = protocol["cma_evaluations_each"] + protocol["training_only_delay_grid_each"]
    fig.suptitle(f"XCBOT V14 ankle coupling ablation · {budget} candidates per fit")
    fig.supxlabel(
        "Bullet reference, MuJoCo prediction. Synthetic fixtures, 12 holdouts and 3 seeds per side.",
        fontsize=9,
    )
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--object", choices=["parallel_linkage", "separate_axes_control"])
    p.add_argument("--side", choices=["left", "right"])
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--generations", type=int, default=120)
    p.add_argument("--population", type=int, default=10)
    a = p.parse_args()
    if a.prepare and not a.reference:
        p.error("--prepare requires --reference")
    if a.mode and not (a.side and a.object):
        p.error("--mode requires --side and --object")
    if a.prepare:
        prepare(a.output, a.reference, a.generations, a.population)
    if a.mode:
        fit(a.output, a.object, a.side, a.mode)
    if a.evaluate:
        evaluate(a.output)
