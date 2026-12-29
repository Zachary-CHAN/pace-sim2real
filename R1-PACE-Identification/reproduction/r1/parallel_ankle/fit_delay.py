"""离线延迟辨识入口：固定 XCBOT 关节侧机械参数，无在线更新。"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..parallel_ankle_physics.model import DEFAULT_DYNAMICS
from ..parallel_ankle_physics.simulator import ClosedChainSimulator
from ..r1_model import provenance
from .dataset import load_dataset
from .kinematics import DEFAULT_GEOMETRY, ParallelAnkle
from .search import search_delays
from .simulator import AnkleDelaySimulator


def fit(
    sim,
    train,
    validation,
    out,
    *,
    independent=False,
    generations=30,
    population=8,
    seed=0,
    max_delay_ms=25.0,
    initial_delay_ms=None,
    mode="integer",
):
    dt_ms = sim.sample_dt * 1000
    best, initial_pair, cma_best, cache, history = search_delays(
        sim,
        train,
        independent=independent,
        generations=generations,
        population=population,
        seed=seed,
        max_delay_ms=max_delay_ms,
        initial_delay_ms=initial_delay_ms,
        mode=mode,
    )
    cma_score = cache[cma_best]
    qb, mb = sim.predict(train, initial_pair, mode)
    qa, ma = sim.predict(train, best, mode)
    vqb, vmb = sim.predict(validation, initial_pair, mode)
    vqa, vma = sim.predict(validation, best, mode)

    def errors(q, m, data):
        return dict(
            joint_rmse_rad=float(np.sqrt(np.mean((q[0] - data["joint_position_rad"]) ** 2))),
            motor_rmse_rad=float(np.sqrt(np.mean((m[0] - data["motor_position_rad"]) ** 2))),
        )

    closed = isinstance(sim, ClosedChainSimulator)
    result = dict(
        source=provenance(),
        side=sim.ankle.side,
        plant="closed" if closed else "ideal",
        nominal_dynamics=sim.cfg if closed else None,
        delay_kind="motor_target_command_effective_delay",
        delay_unit="ms",
        delay_ms=best.tolist(),
        delay_steps=(best / dt_ms).tolist(),
        dt_ms=dt_ms,
        independent_motors=independent,
        delay_mode=mode,
        initial_delay_ms=initial_pair.tolist(),
        initial_delay_note="Baseline is zero unless explicitly supplied. Joint-side delay is not applied to motors.",
        cma_best_delay_ms=list(cma_best),
        cma_best_motor_rmse_rad=float(np.sqrt(cma_score)),
        selected_by="CMA-ES with complete discrete-grid verification"
        if mode == "integer"
        else "CMA-ES with fractional-command linear interpolation approximation",
        training_before=errors(qb, mb, train),
        training_after=errors(qa, ma, train),
        validation_before=errors(vqb, vmb, validation),
        validation_after=errors(vqa, vma, validation),
        evaluated_unique_candidates=len(cache),
        all_other_parameters_fixed=True,
        online_identification=False,
        fixed_parameters=sim.parameters,
        geometry_verified_for_r1=sim.ankle.config["verified_for_r1"],
        data_kind=train["meta"].get("data_kind", "unspecified"),
        hardware_validated=False,
        limitations=[
            "Rigid-link fixture with nominal motor and rod parameters"
            if closed
            else "Ideal massless transmission over XCBOT joint dynamics",
            "Existing armature/damping/friction are joint-side effective parameters, not identified motor-side physical parameters",
            "Unknown command/encoder clock offset or feedback transport delay cannot be separated from effective command delay by this fit alone",
            "Fixed wrong mechanics/controller parameters may bias fitted delay; the result is conditional on fixed joint mechanics",
            "Geometry, zero, output-shaft ratio and directions must be confirmed before hardware interpretation",
        ],
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (out / "delay_profile.json").write_text(
        json.dumps([dict(delay_ms=k, mse_rad2=v) for k, v in sorted(cache.items())], indent=2) + "\n"
    )
    np.savez_compressed(
        out / "responses.npz",
        time_s=train["time_s"],
        joint_reference=train["joint_position_rad"],
        joint_before=qb[0],
        joint_after=qa[0],
        validation_time_s=validation["time_s"],
        validation_joint_reference=validation["joint_position_rad"],
        validation_joint_before=vqb[0],
        validation_joint_after=vqa[0],
    )
    export(out, result)
    return result


def export(out, result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(out / "responses.npz") as f:
        fig, axs = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
        for col, prefix, title in [
            (0, "", "Fitting trajectory"),
            (1, "validation_", "Independent validation trajectory"),
        ]:
            for i, axis in enumerate(["Pitch", "Roll"]):
                ax = axs[i, col]
                t = f[prefix + "time_s"]
                label = (
                    "Synthetic reference response"
                    if result["data_kind"] == "synthetic"
                    else "Measured reference response"
                )
                ax.plot(t, f[prefix + "joint_reference"][:, i], color="black", label=label)
                ax.plot(
                    t,
                    f[prefix + "joint_before"][:, i],
                    color="#c65050",
                    label="Before delay-only identification",
                )
                ax.plot(
                    t,
                    f[prefix + "joint_after"][:, i],
                    "--",
                    color="#1676ad",
                    label="After delay-only identification",
                )
                ax.set(
                    title=title + " / " + axis, xlabel="Time [s]", ylabel="Physical joint position [rad]"
                )
                ax.grid(alpha=0.25)
                ax.legend(fontsize=8)
        fig.suptitle(
            "Parallel ankle: fixed joint mechanics; only command delay fitted\nUpper/lower delay [ms] = "
            + str(result["delay_ms"])
            + "; geometry unverified" * (not result["geometry_verified_for_r1"])
        )
        fig.savefig(out / "before_after.png", dpi=150)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--side", choices=["left", "right"], required=True)
    p.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    p.add_argument("--parameters-root", type=Path)
    p.add_argument("--dynamics", type=Path, help="Closed-chain motor and linkage settings")
    p.add_argument("--plant", choices=["ideal", "closed"], default="ideal")
    p.add_argument("--independent-motors", action="store_true")
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--population", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-delay-ms", type=float, default=25.0)
    p.add_argument("--initial-delay-ms", type=float)
    p.add_argument("--mode", choices=["integer", "linear"], default="integer")
    p.add_argument(
        "--allow-unverified-geometry",
        action="store_true",
        help="Only for exploratory analysis; results remain explicitly unverified",
    )
    a = p.parse_args(argv)
    if a.generations < 1 or a.population < 4 or a.max_delay_ms <= 0:
        p.error("Invalid optimizer settings")
    ankle = ParallelAnkle(a.side, a.geometry)
    train = load_dataset(a.data, ankle)
    validation = load_dataset(a.validation, ankle)
    if train["meta"].get("data_kind") != validation["meta"].get("data_kind"):
        p.error("Training and validation data kinds differ")
    if (
        not ankle.config["verified_for_r1"]
        and train["meta"].get("data_kind") != "synthetic"
        and not a.allow_unverified_geometry
    ):
        p.error(
            "Geometry is not confirmed for R1. Confirm geometry or explicitly label this exploratory with --allow-unverified-geometry"
        )
    if all(np.array_equal(train[k], validation[k]) for k in ("motor_command_rad", "motor_position_rad")):
        p.error("Use a distinct validation dataset")
    if a.dynamics and a.plant != "closed":
        p.error("--dynamics requires --plant closed")
    if a.plant == "closed":
        for data in (train, validation):
            if (
                not np.allclose(data["motor_command_rad"][0], 0, atol=1e-10)
                or np.max(np.abs(data["motor_position_rad"][0])) > 0.005
            ):
                p.error(
                    "Closed-chain fit requires a stationary ankle at assembly zero (initial motor angles within 0.005 rad)"
                )
    a.output.mkdir(parents=True, exist_ok=False)
    if a.plant == "closed":
        sim = ClosedChainSimulator(
            a.output / "r1_model.xml",
            a.side,
            a.geometry,
            dynamics=a.dynamics or DEFAULT_DYNAMICS,
            parameters_root=a.parameters_root,
        )
    else:
        sim = AnkleDelaySimulator(ankle, a.output / "r1_model.xml", a.parameters_root)
    start = time.perf_counter()
    try:
        result = fit(
            sim,
            train,
            validation,
            a.output,
            independent=a.independent_motors,
            generations=a.generations,
            population=a.population,
            seed=a.seed,
            max_delay_ms=a.max_delay_ms,
            initial_delay_ms=a.initial_delay_ms,
            mode=a.mode,
        )
        result.update(
            source_data_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
            validation_data_sha256=hashlib.sha256(a.validation.read_bytes()).hexdigest(),
            geometry_sha256=hashlib.sha256(a.geometry.read_bytes()).hexdigest(),
            wall_seconds=time.perf_counter() - start,
        )
        (a.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in [
                        "delay_ms",
                        "delay_steps",
                        "validation_before",
                        "validation_after",
                        "geometry_verified_for_r1",
                    ]
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        sim.close()


if __name__ == "__main__":
    main()
