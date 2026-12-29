"""XCBOT V14 离线 PACE 辨识。两个后端共用已采集的训练和验证记录。"""

import argparse
import json
import subprocess
import time
from contextlib import closing
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .experiments import generate, load_pair, save_record, write
from .pace import ParameterSpace, optimize, pace_scores
from .parallel_ankle.kinematics import DEFAULT_GEOMETRY
from .r1_model import ASSETS, BOUNDS, TIMING, R1Simulator, prepare_model, provenance
from .report import export


def build_backend(args, model, names, actuators):
    if args.backend == "isaac":
        from .isaac_backend import IsaacSimulator

        return IsaacSimulator(
            args.output,
            names,
            model.opt.timestep,
            args.batch_size,
            args.device,
            actuators,
            substeps=args.physx_substeps,
        )
    return R1Simulator(model, names, args.threads, geometry=args.geometry)


def evaluate(sim, chosen, record, midpoint, params):
    """Use a record's own encoder initial state. No reference dynamics are consulted."""
    return sim.simulate(
        chosen,
        np.stack([midpoint, params]),
        record["applied_dof_pos"],
        full=True,
        initial=record["dof_pos"][0],
    ).astype(float)


def errors(train, valid, predictions, selection, *, global_scores=False):
    result = {}
    for prefix, record in (("", train), ("validation_", valid)):
        for key, label in (("before", "baseline_"), ("after", "")):
            delta = predictions[prefix + key][:, selection] - record["dof_pos"][:, selection]
            result[label + prefix + "rmse_rad"] = float(np.sqrt(np.mean(delta**2)))
            if global_scores and key == "after":
                result[prefix + "pace_score"] = float(pace_scores(delta[None])[0])
    return result


def fit(args):
    train, valid, inputs = load_pair(args)
    meta = train["metadata"]
    names = train["joint_names"]
    chosen = meta["selected_joints"]
    ids = [names.index(n) for n in chosen]
    root = args.output
    root.mkdir(parents=True, exist_ok=args.mode == "run")
    folder = root / chosen[0] if len(chosen) == 1 else root
    if folder != root:
        folder.mkdir()
    hardware = meta["data_kind"] == "hardware"
    exploratory = any(r["metadata"].get("exploratory_only", False) for r in (train, valid))
    label = "hardware log (unverified)" if hardware else "synthetic"
    if exploratory:
        label += " | EXPLORATORY ONLY"
    print(f"[XCBOT V14] {args.backend} | {label} | {', '.join(chosen)}", flush=True)
    # The same fixture also supplies display geometry and hard ranges to the
    # PhysX path. Its dynamics are never stepped by the PhysX optimizer.
    actuators = {n: meta["actuators"][n] for n in names}
    model, model_names = prepare_model(root / "r1_mujoco.xml", dt=meta["dt_s"], actuators=actuators)
    if names != model_names:
        raise ValueError("Unexpected XCBOT joint order")
    split = args.friction_model == "split"
    space = ParameterSpace(chosen, train["dof_pos"][0, ids], model.jnt_range[ids], split)
    midpoint = space.unpack(np.zeros(len(space.bounds)))[0]
    manifest = dict(
        schema_version=2,
        status="running",
        robot="xcbot_v14",
        source=provenance(),
        joint_names=names,
        selected_joints=chosen,
        task=meta["task"],
        data_dir=str(folder.relative_to(root)),
        completed_joints=[],
        backend=args.backend,
        data_kind=meta["data_kind"],
        exploratory_only=exploratory,
        hardware_identification=hardware and not exploratory,
        hardware_validated=False,
        reference=meta.get("reference", "recorded"),
        fixed_base=True,
        contacts=False,
        parameters=space.parameters,
        parameter_order=space.order,
        search_dimension=len(space.bounds),
        bounds=BOUNDS.tolist() + ([[0.0, 1.0]] if split else []),
        vector_bounds=space.bounds.tolist(),
        midpoint_parameters=midpoint.tolist(),
        baseline="bounds_midpoint",
        objective="mean_time_sum_squared_encoder_error_rad2",
        estimator=args.estimator,
        population=args.population,
        batch_size=args.batch_size,
        generations=args.generations,
        sigma=0.5,
        seed=args.seed,
        epsilon=args.epsilon,
        refine_steps=args.refine_steps,
        dt_s=meta["dt_s"],
        command_dt_s=meta["command_dt_s"],
        timing=meta.get("timing", "recorded"),
        actuators=actuators,
        delay_unit="feedback_samples",
        delay_mode="command",
        shared_delay=True,
        delay_discretization="truncate",
        friction_model=args.friction_model,
        bias_convention="q0 = encoder[0] + bias, PD feedback and observation = q - bias",
        control_mode=meta["control_mode"],
        reference_engine=meta.get("reference_engine"),
        ankle_coordinates=meta["ankle_coordinates"],
        geometry_sha256=meta.get("geometry_sha256"),
        ankle_decoupling=dict(
            source=meta.get("ankle_coordinates", "synthetic_ideal"),
            sides=["left", "right"],
            geometry_verified_for_r1=meta.get("geometry_verified_for_r1"),
        ),
        excitation=dict(
            max_hz=3.0,
            fit=meta.get("excitation"),
            validation=valid["metadata"].get("excitation"),
            soft_limits=False,
            initial_pose_rad=train["applied_dof_pos"][0].tolist(),
        ),
        **inputs,
    )
    write(root / "manifest.json", manifest)
    history = []

    def progress(row, last):
        history.append(row)
        g = row["generation"]
        if last or g == 1 or g % 10 == 0:
            write(folder / "history.json", history)
            manifest.update(current_generation=g, current_rmse_rad=row["best_rmse_rad"])
            write(root / "manifest.json", manifest)
            print(
                f"[CMA-ES] {chosen[0] if len(chosen) == 1 else 'legs'} {g}/{args.generations}"
                f" best score={row['best_pace_score']:.7g}",
                flush=True,
            )

    started = time.monotonic()
    try:
        save_record(folder / "collection.npz", train)
        save_record(folder / "validation.npz", valid)
        with closing(build_backend(args, model, names, actuators)) as sim:
            manifest["simulator"] = sim.info
            if sim.info.get("stability_warning") and any("_wrist_" in j for j in chosen):
                print("[PhysX]", sim.info["stability_warning"], flush=True)
            params, report = optimize(sim, chosen, train, space, args, progress)
            manifest.update(report)
            before, after = evaluate(sim, chosen, train, midpoint, params)
            vbefore, vafter = evaluate(sim, chosen, valid, midpoint, params)
        predictions = dict(
            before=before, after=after, validation_before=vbefore, validation_after=vafter
        )
        np.savez_compressed(
            folder / "comparison.npz",
            **predictions,
            validation_time=valid["time"],
            validation_command=valid["des_dof_pos"],
            validation_reference=valid["dof_pos"],
            validation_applied_dof_pos=valid["applied_dof_pos"],
            **{
                "validation_" + key: val
                for key, val in valid.items()
                if key.startswith(("left_", "right_"))
            },
        )
        results = []
        for name, j, vector in zip(chosen, ids, params):
            row = dict(
                joint=name,
                parameters=dict(zip(space.parameters, vector.tolist())),
                parameter_vector=vector.tolist(),
                delay_ms=float(vector[4] * meta["dt_s"] * 1000),
                data_kind=meta["data_kind"],
                independent_trajectory_validation=True,
                hardware_identification=manifest["hardware_identification"],
                exploratory_only=exploratory,
                source_data_sha256=inputs["train_sha256"],
                **errors(train, valid, predictions, j),
            )
            if not hardware and "truth" in meta:
                row["synthetic_truth"] = dict(zip(space.parameters, meta["truth"][j]))
            (root / name).mkdir(exist_ok=True)
            write(root / name / "best_parameters.json", row)
            results.append(row)
        write(root / "summary.json", results)
        metrics = errors(train, valid, predictions, ids, global_scores=True)
        manifest.setdefault("cma_rmse_rad", metrics["rmse_rad"])
        manifest.update(
            completed_joints=chosen,
            completed_joint_count=len(chosen),
            shared_delay_ms=results[0]["delay_ms"],
            seconds=time.monotonic() - started,
            metrics=metrics,
            current_rmse_rad=metrics["rmse_rad"],
        )
        write(root / "manifest.json", manifest)
        export(root)
        manifest.update(status="completed")
        write(root / "manifest.json", manifest)
        print(
            f"[HOLDOUT] {label} | {args.backend} | RMSE={metrics['validation_rmse_rad']:.6g} rad"
            f" | delay={manifest['shared_delay_ms']:.4g} ms",
            flush=True,
        )
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        write(root / "manifest.json", manifest)
        raise


def paired(args):
    """Isolate Isaac Lab and MuJoCo dependencies in separate interpreters."""
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    opts = [
        "--" + key.replace("_", "-") + "=" + str(getattr(args, key))
        for key in (
            "train",
            "validation",
            "geometry",
            "population",
            "batch_size",
            "generations",
            "seed",
            "threads",
            "refine_steps",
            "estimator",
            "epsilon",
            "device",
        )
    ]
    if args.allow_unverified_geometry:
        opts.append("--allow-unverified-geometry")
    cmd = ["bash", "scripts/r1.sh"]
    physx = [f"--physx-substeps={args.physx_substeps}"] if args.physx_substeps else []
    for backend in ("isaac", "mujoco"):
        subprocess.run(
            [
                *cmd,
                "fit",
                *opts,
                *(physx if backend == "isaac" else []),
                "--backend",
                backend,
                "--output",
                root / backend,
            ],
            check=True,
        )
    subprocess.run(
        [
            *cmd,
            "compare",
            "--isaac",
            root / "isaac",
            "--mujoco",
            root / "mujoco",
            "--output",
            root / "comparison",
        ],
        check=True,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("plan", "collect", "check", "fit", "dual", "run", "export"):
        parser = sub.add_parser(mode, allow_abbrev=False)
        if mode != "check":
            parser.add_argument("--output", type=Path, required=mode != "run")
        if mode != "export":
            parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
        if mode in ("plan", "collect", "run"):
            parser.add_argument("--task", "--scope", choices=["single", "legs"], default="single")
            parser.add_argument("--joint", help="用完整关节名指定单关节")
            parser.add_argument("--duration", type=float, default=8.0)
            parser.add_argument("--validation-duration", type=float, default=6.0)
            parser.add_argument("--timing", choices=TIMING, default="pace")
            parser.set_defaults(reference="nominal")
            if mode != "plan":
                parser.add_argument(
                    "--reference",
                    choices=["nominal", "perturbed"],
                    default="nominal",
                    help="仅用于生成 MuJoCo 合成记录",
                )
        if mode == "run":
            parser.add_argument("--list-joints", action="store_true")
        if mode in ("fit", "dual", "check"):
            parser.add_argument("--train", type=Path, required=True)
            parser.add_argument("--validation", type=Path, required=True)
            parser.add_argument(
                "--allow-unverified-geometry", action="store_true", help="仅探索未核验踝几何"
            )
        if mode in ("fit", "dual", "run"):
            parser.add_argument(
                "--physx-substeps",
                type=int,
                help="每个反馈周期的 PhysX 积分次数，默认内步长不超过 1.25 ms",
            )
            parser.add_argument("--device", default="cuda:0", help="PhysX device, e.g. cpu or cuda:0")
            parser.add_argument("--threads", type=int, default=4)
            parser.add_argument("--generations", type=int, default=60)
            parser.add_argument("--population", type=int, default=8)
            parser.add_argument("--batch-size", type=int, help="并行仿真数，可分批评估同一代")
            parser.add_argument("--seed", type=int, default=0)
            parser.add_argument(
                "--epsilon", type=float, default=0.0, help="种群相对分差提前停止阈值，0 为固定预算"
            )
            parser.add_argument("--estimator", choices=("mean", "best"), default="mean")
            parser.add_argument(
                "--refine-steps", type=int, default=0, help="可选高斯牛顿对照，默认只用 CMA-ES"
            )
            parser.set_defaults(backend="mujoco", friction_model="coulomb")
        if mode == "fit":
            parser.add_argument("--backend", choices=["isaac", "mujoco"], default="isaac")
            parser.add_argument("--friction-model", choices=["coulomb", "split"], default="coulomb")
    args = p.parse_args(argv)
    if args.mode == "check":
        train, valid, checks = load_pair(args)
        meta = train["metadata"]
        protocol = {
            k: meta.get(k)
            for k in (
                "task",
                "selected_joints",
                "data_kind",
                "control_mode",
                "dt_s",
                "command_dt_s",
                "ankle_coordinates",
                "geometry_verified_for_r1",
            )
        }
        print(
            json.dumps(
                dict(
                    **protocol,
                    **checks,
                    train_frames=len(train["time"]),
                    validation_frames=len(valid["time"]),
                    hardware_validated=False,
                    exploratory_only=any(
                        r["metadata"].get("exploratory_only", False) for r in (train, valid)
                    ),
                ),
                indent=2,
            )
        )
        return
    if args.mode == "export":
        return export(args.output)
    if args.mode in ("run", "collect", "plan"):
        names = list(json.loads((ASSETS / "actuators.json").read_text()))
        if getattr(args, "list_joints", False):
            print("\n".join(names))
            return
        if args.task == "single" and args.joint not in names:
            p.error(f"单关节任务需指定 --joint，收到 {args.joint!r}。运行 sysid --list-joints 查询")
        if args.task == "legs" and args.joint is not None:
            p.error("下肢联动不能同时指定 --joint")
        if any(not np.isfinite(v) or v < 2 for v in [args.duration, args.validation_duration]):
            p.error("两个激励时长均须至少 2 秒")
    if args.output is None or args.output.exists():
        p.error("请使用 --output 指定新的目录")
    if args.mode in ("plan", "collect"):
        return generate(args, args.output, plan_only=args.mode == "plan")
    if args.physx_substeps is not None and args.mode != "dual" and args.backend != "isaac":
        p.error("--physx-substeps requires an Isaac Lab fit")
    if args.physx_substeps is not None and args.physx_substeps < 1:
        p.error("physx-substeps >= 1")
    if args.population < 4 or args.generations < 1 or args.threads < 1 or args.refine_steps < 0:
        p.error("population >= 4, generations >= 1, threads >= 1, refine-steps >= 0")
    if not np.isfinite(args.epsilon) or args.epsilon < 0 or not 0 <= args.seed < 2**32:
        p.error("Invalid epsilon or seed")
    if args.batch_size is None:
        args.batch_size = min(args.population, 32)
    if not 2 <= args.batch_size <= args.population:
        p.error("Require 2 <= batch-size <= population")
    if args.friction_model == "split" and args.backend != "isaac":
        p.error("Split static and dynamic friction requires PhysX")
    if args.mode == "dual":
        return paired(args)
    if args.mode == "run":
        records = args.output / "records"
        generate(args, records)
        args.train, args.validation = records / "train.npz", records / "validation.npz"
        args.allow_unverified_geometry = False
    fit(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
