"""View XCBOT encoder traces or re-simulate MuJoCo identification results.

1/2/3 switch reference/before/after. Reference and Isaac Lab traces are saved
encoder playback only. MuJoCo before/after use native mj_step dynamics.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np


class Replay:
    """Present a sample before advancing its command, as in the offline fit."""

    def __init__(self, args):
        import mujoco

        self.mj = mujoco
        self.run = args.run
        self.manifest = m = json.loads((self.run / "manifest.json").read_text())
        self.legacy = "task" not in m  # Old archives fitted 29 independent experiments.
        self.schema2 = m.get("schema_version") == 2
        self.isaac = m.get("backend") == "isaac"
        if self.schema2 and m.get("backend") not in ("isaac", "mujoco"):
            raise ValueError("Unknown fit backend")
        names = m["joint_names"]
        selected = m["selected_joints"]
        if args.joint and args.joint not in selected:
            raise ValueError(f"{args.joint} was not fitted. Choose from {', '.join(selected)}")
        if self.legacy:
            selected = [args.joint or selected[0]]
        task = m.get("task", "single")
        if len(selected) != {"single": 1, "legs": 12}.get(task):
            raise ValueError("Expected a single-joint or 12-joint legs run")
        focus = args.joint or (selected[0] if task == "single" else None)
        self.fitted = [names.index(name) for name in selected]
        self.highlighted = [names.index(focus)] if focus else self.fitted
        self.folder = self.run / (selected[0] if self.legacy else m["data_dir"])
        self.prefix = "validation_" if args.split == "validation" else ""
        record = self.folder / ("validation.npz" if self.prefix else "collection.npz")
        if self.prefix and not record.is_file():
            raise ValueError("--split validation requires an archived validation.npz")
        with np.load(record, allow_pickle=False) as z:
            if z["joint_names"].tolist() != names:
                raise ValueError("Archive and manifest disagree on joint order")
            meta = json.loads(z["metadata"].item())
            self.times = z["time"]
            self.targets = z["des_dof_pos" if self.legacy else "applied_dof_pos"]
            self.reference = z["dof_pos"]
            self.initial = self.reference[0] if self.schema2 else z["des_dof_pos"][0]
        kind = m.get("data_kind", meta.get("data_kind", "synthetic"))
        if kind not in ("synthetic", "hardware") or meta.get("data_kind", kind) != kind:
            raise ValueError("Inconsistent input data_kind")
        if kind == "hardware" and meta.get("truth") is not None:
            raise ValueError("Hardware records cannot include synthetic truth")
        if meta.get("split", args.split) != args.split:
            raise ValueError("Wrong input split")
        self.info = dict(
            task=task,
            joint=focus,
            selected_joints=selected,
            split=args.split,
            backend=m.get("backend", "mujoco"),
            data_kind=kind,
            synthetic=kind == "synthetic",
            exploratory_only=bool(m.get("exploratory_only") or meta.get("exploratory_only")),
        )
        self.origin = "Synthetic" if kind == "synthetic" else "Hardware log (unverified)"
        if self.info["exploratory_only"]:
            self.origin += " / exploratory only"
        self.model = model = mujoco.MjModel.from_xml_path(str(self.run / "r1_mujoco.xml"))
        self.data = mujoco.MjData(model)
        self.dt = model.opt.timestep
        if (
            self.times.ndim != 1
            or len(self.times) < 2
            or not np.allclose(np.diff(self.times), self.dt, rtol=1e-4, atol=1e-10)
            or not np.isclose(self.dt, m.get("dt_s", self.dt))
        ):
            raise ValueError("Invalid or inconsistent replay clock")
        self._check_trace(self.targets)
        self._check_trace(self.reference)
        ids = np.array([model.joint(name).id for name in names])
        self.qids = model.jnt_qposadr[ids]
        self.dids = model.jnt_dofadr[ids]
        self.aids = np.array([model.actuator("pd_" + name).id for name in names])
        # For v2 the saved MJCF contains nominal mechanics for every axis.
        # Neither observations nor any synthetic truth set unselected parameters.
        self.base = np.column_stack(
            (
                model.dof_armature[self.dids],
                model.dof_damping[self.dids],
                model.dof_frictionloss[self.dids],
                np.zeros((len(names), 2)),
            )
        )
        if not self.schema2 and "truth" in meta:
            self.base[:] = meta["truth"]
        self.bias = np.zeros(len(names))
        highlighted_bodies = set(model.jnt_bodyid[ids[self.highlighted]])
        for geom in range(model.ngeom):
            body = int(model.geom_bodyid[geom])
            if not body:
                continue
            model.geom_rgba[geom] = [0.45, 0.58, 0.75, 1.0]
            while body > 0:
                if body in highlighted_bodies:
                    model.geom_rgba[geom] = [1.0, 0.55, 0.08, 1.0]
                    break
                body = int(model.body_parentid[body])
        self.reset(args.variant)

    def _check_trace(self, values):
        shape = (len(self.times), len(self.manifest["joint_names"]))
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Expected finite replay values of shape {shape}")

    def _parameters(self, variant):
        if variant == "before":
            if self.schema2:
                values = self.manifest["midpoint_parameters"]
            else:
                values = np.tile(np.mean(self.manifest["bounds"], axis=1), (len(self.fitted), 1))
        else:
            values = [
                json.loads((self.run / name / "best_parameters.json").read_text())[
                    "parameter_vector"
                ]
                for name in self.info["selected_joints"]
            ]
        p = np.asarray(values, dtype=float)
        if p.shape != (len(self.fitted), 5) or not np.isfinite(p).all() or np.any(p[:, 4] < 0):
            raise ValueError("Invalid MuJoCo parameters")
        if not self.legacy and np.any(p[:, 4] != p[0, 4]):
            raise ValueError("Expected one shared command delay")
        return p

    def reset(self, variant):
        self.variant = variant
        self.step = 0
        self.live = variant != "reference" and not self.isaac
        self.mj.mj_resetData(self.model, self.data)
        self.bias.fill(0)
        if variant == "reference":
            self.saved = self.reference
        else:
            with np.load(self.folder / "comparison.npz", allow_pickle=False) as z:
                self.saved = z[self.prefix + variant]
            self._check_trace(self.saved)
        if self.live:
            self.physics = "native MuJoCo mj_step"
            params = self._parameters(variant)
            full = self.base.copy()
            full[self.fitted] = params
            if not self.legacy:
                full[:, 4] = params[0, 4]
            self.model.dof_armature[self.dids] = full[:, 0]
            self.model.dof_damping[self.dids] = full[:, 1]
            self.model.dof_frictionloss[self.dids] = full[:, 2]
            self.bias[:] = full[:, 3]
            self.delay = np.floor(full[:, 4] + (0 if self.schema2 else 0.5)).astype(int)
            # Intermediate archives used observation-only bias. PACE closes
            # the loop on q - bias and initializes from the first encoder frame.
            self.offset = self.bias if self.schema2 or self.legacy else 0.0
            self.data.qpos[self.qids] = self.initial + self.offset
            self.mj.mj_forward(self.model, self.data)
        else:
            source = "reference" if variant == "reference" else "saved PhysX prediction"
            self.physics = f"encoder playback ({source})"
            self._show_sample()

    def _show_sample(self):
        # Encoder coordinates are a display pose, not reconstructed physical q.
        self.data.qpos[self.qids] = self.saved[self.step]
        self.data.time = self.times[self.step]
        self.mj.mj_forward(self.model, self.data)

    def advance(self):
        if self.live:
            index = np.maximum(self.step - self.delay, 0)
            command = self.targets[index, np.arange(len(self.qids))]
            self.data.ctrl[self.aids] = command + self.offset
            self.mj.mj_step(self.model, self.data)
        self.step += 1
        if not self.live and self.step < len(self.times):
            self._show_sample()

    def encoders(self):
        return self.data.qpos[self.qids] - self.bias

    def advance_to(self, seconds):
        # Round absolute frame times once to avoid drift on non-divisor clocks.
        stop = min(len(self.times), round(seconds / self.dt))
        while self.step < stop:
            self.advance()
        if self.live:
            self.mj.mj_fwdPosition(self.model, self.data)

    def status(self):
        return dict(
            **self.info, variant=self.variant, physics=self.physics, dynamics_recomputed=self.live
        )

    def audit(self):
        report = self.status()
        error = 0.0
        for expected in self.saved:
            actual = self.encoders()
            if not np.isfinite(actual).all():
                raise ValueError("Nonfinite replay")
            error = max(error, float(np.max(np.abs(actual - expected))))
            self.advance()
        field = "live_vs_rollout_max_abs_error" if self.live else "playback_vs_record_max_abs_error"
        if error > 1e-8:
            raise ValueError(f"{field} = {error}")
        report[field] = error
        report["audit_scope"] = (
            "MuJoCo dynamics vs saved rollout"
            if self.live
            else ("Displayed encoder samples vs archive only. No physics engine was re-run.")
        )
        if self.variant != "reference" and self.schema2:
            delta = self.saved[:, self.fitted] - self.reference[:, self.fitted]
            key = ("baseline_" if self.variant == "before" else "") + self.prefix + "rmse_rad"
            rmse = float(np.sqrt(np.mean(delta**2)))
            if not np.isclose(rmse, self.manifest["metrics"][key], rtol=1e-6, atol=1e-11):
                raise ValueError(f"Saved predictions disagree with manifest {key}")
            report[key] = rmse
        return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--joint", help="Highlight one fitted joint without changing the replay")
    p.add_argument("--variant", choices=["reference", "before", "after"], default="after")
    p.add_argument("--split", choices=["train", "validation"], default="train")
    p.add_argument("--record", type=Path, help="Render the selected replay to MP4")
    p.add_argument("--seconds", type=float, default=0.0)
    p.add_argument(
        "--audit-only",
        action="store_true",
        help="Check mj_step against MuJoCo rollouts, or verify displayed archive samples only",
    )
    a = p.parse_args(argv)
    if a.record:
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    try:
        replay = Replay(a)
        if a.audit_only:
            print(json.dumps(replay.audit(), allow_nan=False))
            return
    except (KeyError, ValueError, OSError) as exc:
        p.error(str(exc))

    model, data = replay.model, replay.data
    label = replay.info["joint"] or "Both legs"
    print(f"{label} | {a.variant} | {a.split} | {replay.origin} | {replay.physics}", flush=True)

    def camera(cam):
        cam.lookat[:] = [0.0, 0.0, 1.2]
        cam.distance = 3.6
        cam.azimuth = 135
        cam.elevation = -10

    def reading():
        q = replay.encoders()[replay.highlighted]
        if replay.info["joint"]:
            return f"q={q[0]:+.3f} rad"
        return f"12 encoders [{q.min():+.3f}, {q.max():+.3f}] rad"

    if a.record:
        from PIL import Image, ImageDraw, ImageFont

        a.record.parent.mkdir(parents=True, exist_ok=True)
        writer = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1000x760",
                "-framerate",
                "25",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                str(a.record),
            ],
            stdin=subprocess.PIPE,
        )
        cam = mujoco.MjvCamera()
        camera(cam)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        frames = 0
        try:
            with mujoco.Renderer(model, height=760, width=1000) as renderer:
                while replay.step < len(replay.times):
                    renderer.update_scene(data, camera=cam)
                    image = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((0, 0, 1000, 95), fill=(18, 24, 34))
                    draw.text(
                        (18, 8),
                        f"XCBOT | {label} | {a.variant} | {a.split}",
                        font=font,
                        fill="yellow",
                    )
                    draw.text(
                        (18, 37),
                        f"{replay.origin} | {replay.physics}",
                        font=font,
                        fill="white",
                    )
                    draw.text(
                        (18, 66),
                        f"t={data.time:.2f}s | {reading()}",
                        font=font,
                        fill="white",
                    )
                    writer.stdin.write(np.asarray(image).tobytes())
                    if frames == 40:
                        image.save(a.record.with_suffix(".png"))
                    frames += 1
                    replay.advance_to(frames / 25)
        finally:
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("Video encoding failed")
        a.record.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    **replay.status(),
                    frames=frames,
                    fps=25,
                    model_source=replay.manifest["source"],
                ),
                indent=2,
            )
            + "\n"
        )
        print(a.record.resolve())
    else:
        import mujoco.viewer

        paused = [False]
        requested_variant = [None]

        def key(code):
            if code == 32:
                paused[0] = not paused[0]
            if code in [49, 50, 51]:
                requested_variant[0] = {49: "reference", 50: "before", 51: "after"}[code]

        with mujoco.viewer.launch_passive(model, data, key_callback=key) as viewer:
            with viewer.lock():
                camera(viewer.cam)
            start = time.monotonic()
            last_status = -1
            elapsed = 0.0
            while viewer.is_running():
                frame_start = time.monotonic()
                if a.seconds and frame_start - start >= a.seconds:
                    break
                with viewer.lock():
                    if requested_variant[0] is not None:
                        replay.reset(requested_variant[0])
                        elapsed = 0.0
                        requested_variant[0] = None
                    if not paused[0]:
                        if replay.step >= len(replay.times):
                            replay.reset(replay.variant)
                            elapsed = 0.0
                        elapsed += 0.02
                        replay.advance_to(elapsed)
                viewer.set_texts(
                    (
                        None,
                        None,
                        f"XCBOT | {label} | {a.split}\n{replay.origin}\n{replay.physics}",
                        replay.variant
                        + f" | t={data.time:.2f}s | {reading()}\n1=reference 2=before 3=after\nSpace=pause / resume",
                    )
                )
                viewer.sync()
                time.sleep(max(0, 0.02 - (time.monotonic() - frame_start)))
                if int(time.monotonic() - start) != last_status:
                    last_status = int(time.monotonic() - start)
                    (replay.folder / "view-status.json").write_text(
                        json.dumps(
                            dict(
                                status="running",
                                **replay.status(),
                                simulation_time_s=float(data.time),
                                updated_unix=time.time(),
                            )
                        )
                        + "\n"
                    )
        (replay.folder / "view-status.json").write_text(
            json.dumps(dict(**replay.status(), status="closed", updated_unix=time.time())) + "\n"
        )


if __name__ == "__main__":
    main()
