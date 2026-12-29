"""离线预览 XCBOT 71 mm 并联踝或旧 V14 基准。每一帧求解 URDF 闭环运动学，不执行动力学仿真。"""

import argparse
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco

from ..r1_model import ASSETS, default_pose
from .kinematics import ParallelAnkle
from .validation import LoopSolver, configured_models

INK, SLATE, BORDER = "#10243B", "#53687D", "#DCE4EC"
TEAL, ORANGE = "#007874", "#BC4907"
WIDTH, HEIGHT = 568, 600
FPS = 30


@lru_cache
def font(size, bold=False, mono=False):
    family = "DejaVuSansMono" if mono else "DejaVuSans"
    suffix = "-Bold" if bold else ""
    if not mono and CHINESE:
        return ImageFont.truetype(
            f"NotoSansCJK{suffix or '-Regular'}.ttc", size, index=2
        )
    filename = f"{family}{suffix}.ttf"
    try:
        return ImageFont.truetype(filename, size)
    except OSError:
        from matplotlib import get_data_path

        return ImageFont.truetype(
            Path(get_data_path()) / "fonts" / "ttf" / filename, size
        )


try:
    ImageFont.truetype("NotoSansCJK-Regular.ttc", 20, index=2)
    ImageFont.truetype("NotoSansCJK-Bold.ttc", 20, index=2)
    CHINESE = True
except OSError:
    CHINESE = False


def label(zh, en):
    return zh if CHINESE else en


class Preview:
    def __init__(self, side, *, v14=False):
        if v14:
            path = ASSETS / "ankle" / f"{side}_ankle.urdf"
            self.solver = LoopSolver(mujoco.MjModel.from_xml_path(str(path)), side)
        else:
            self.solver, _, _ = configured_models(ParallelAnkle(side))
        self.model = model = self.solver.model
        self.data = mujoco.MjData(model)
        self.indices = [*self.solver.q, *self.solver.m]
        self.names = [model.joint(i).name for i in self.indices]
        base = default_pose(self.names[:2])
        self.poses = np.array([np.zeros(2), base, base + [0, 0.18]])
        self.titles = (
            label("装配零位", "Assembly zero"),
            label("SuperMimic 默认姿态", "SuperMimic default"),
            label("默认姿态加横滚", "Default with roll"),
        )
        self.sign = 1 if side == "left" else -1
        ankle = "左踝" if side == "left" else "右踝"
        design = "V14  75 mm" if v14 else "71 mm"
        self.title = f"XCBOT  {design}   /   " + label(
            f"{ankle}并联机构", f"{side.title()} parallel ankle"
        )
        self.note = label(
            "MuJoCo 闭环逆运动学仿真   ·   角度单位 rad   ·   几何未经实机标定",
            "MuJoCo kinematic simulation   /   radians   /   uncalibrated geometry",
        )

        # Draw only URDF visual geoms. The original collision meshes coincide with them.
        self.options = mujoco.MjvOption()
        self.options.geomgroup[0] = 0
        model.vis.global_.offwidth = 640
        model.vis.global_.offheight = 2 * HEIGHT
        model.vis.global_.fovy = 24
        model.vis.quality.offsamples = 0  # Supersample after compositing on white.
        model.vis.headlight.ambient[:] = (0.18, 0.21, 0.25)
        model.vis.headlight.diffuse[:] = (0.46, 0.48, 0.53)
        model.vis.headlight.specular[:] = 0.14

    def render(self, renderer, q):
        """Show both sides of one solved state, keeping the camera scale fixed."""
        self.data.qpos[:] = self.solver.solve(q, mode="ik")
        mujoco.mj_forward(self.model, self.data)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (0.016, 0, -0.23)
        cam.distance = 1.54
        image = Image.new("RGB", (WIDTH, HEIGHT), "white")
        views = (
            (0, 320, 61, TEAL, label("上电机侧", "Upper motor side")),
            (320, WIDTH - 320, -24, ORANGE, label("下电机侧", "Lower motor side")),
        )
        for x, w, az, color, caption in views:
            cam.azimuth = az * self.sign
            cam.elevation = -10
            renderer.update_scene(self.data, camera=cam, scene_option=self.options)
            scene = renderer.scene
            light = scene.lights[scene.nlight]
            light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
            light.dir[:] = (0.36, np.sign(cam.azimuth) * 0.6, -0.72)
            light.diffuse[:] = (0.54, 0.49, 0.42)
            light.specular[:] = 0.36
            scene.nlight += 1
            rgb = renderer.render()
            # The untextured URDF uses opaque, lit materials on MuJoCo's black clear color.
            rgb[(rgb[:, :, 0] | rgb[:, :, 1] | rgb[:, :, 2]) == 0] = 255
            crop = Image.fromarray(rgb).crop((320 - w, 0, 320 + w, HEIGHT * 2))
            image.paste(crop.resize((w, HEIGHT), Image.Resampling.LANCZOS), (x, 0))
            ImageDraw.Draw(image).text(
                (x + w // 2, HEIGHT - 11), caption, color, font(18, True), anchor="mm"
            )
        return image

    def readout(self, draw, x, y, spacing):
        for i, (name, color) in enumerate(zip(self.names, (INK, INK, TEAL, ORANGE))):
            angle = self.data.qpos[self.indices[i]]
            value = "0.000" if abs(angle) < 0.0005 else f"{angle:+.3f}"
            draw.line((x, y, x + 500, y), fill=BORDER)
            center = y + spacing // 2
            if i >= 2:
                draw.ellipse((x, center - 7, x + 14, center + 7), fill=color)
            draw.text((x + 28, center), name, color, font(22, mono=True), anchor="lm")
            draw.text(
                (x + 500, center), value, color, font(27, True, True), anchor="rm"
            )
            y += spacing

    def comparison(self, renderer):
        image = Image.new("RGB", (1800, 1080), "#EDF2F6")
        draw = ImageDraw.Draw(image)
        draw.text((40, 50), self.title, INK, font(36, True), anchor="lm")
        draw.text((1760, 50), self.note, SLATE, font(23), anchor="rm")
        for i, q in enumerate(self.poses):
            x = 24 + i * 592
            draw.rounded_rectangle((x, 100, x + WIDTH, 1056), 20, "white")
            draw.text(
                (x + 34, 150), f"0{i + 1}", SLATE, font(24, True, True), anchor="lm"
            )
            draw.text((x + 92, 150), self.titles[i], INK, font(30, True), anchor="lm")
            image.paste(self.render(renderer, q), (x, 190))
            self.readout(draw, x + 34, 810, 56)
        return image

    def motion(self, renderer, path):
        args = [
            "ffmpeg",
            "-nostdin",
            "-n",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "1280x720",
            "-framerate",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        # A two-second minimum-jerk interpolation per segment returns to assembly zero.
        count = 2 * FPS
        with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
            for frame in range(count * len(self.poses)):
                i, k = divmod(frame, count)
                j = (i + 1) % len(self.poses)
                u = k / count
                s = u**3 * (10 - 15 * u + 6 * u**2)
                q = self.poses[i] * (1 - s) + self.poses[j] * s
                image = Image.new("RGB", (1280, 720), "white")
                image.paste(self.render(renderer, q), (30, 60))
                draw = ImageDraw.Draw(image)
                draw.line((628, 60, 628, 660), fill=BORDER, width=2)
                draw.text((688, 100), self.title, INK, font(30, True), anchor="lm")
                draw.text((688, 147), self.note, SLATE, font(15), anchor="lm")
                route = f"{self.titles[i]}   →   {self.titles[j]}"
                draw.text((688, 226), route, INK, font(21, True), anchor="lm")
                self.readout(draw, 688, 278, 76)
                draw.line((688, 628, 1188, 628), fill=BORDER, width=5)
                draw.line((688, 628, 688 + 500 * u, 628), fill=TEAL, width=5)
                process.stdin.write(image.tobytes())
        if process.returncode:
            raise RuntimeError(f"ffmpeg failed with code {process.returncode}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="输出目录")
    parser.add_argument("--side", choices=("left", "right"), default="left")
    parser.add_argument(
        "--video",
        nargs="?",
        const="mp4",
        choices=["mp4"],
        help="同时用 ffmpeg 导出 MP4",
    )
    parser.add_argument(
        "--v14", action="store_true", help="改用原始 V14 的 75 mm 网格基准"
    )
    args = parser.parse_args(argv)
    png = args.output / f"{args.side}_ankle.png"
    mp4 = png.with_suffix(".mp4")
    if args.video and not shutil.which("ffmpeg"):
        parser.error("--video 需要 ffmpeg")
    if png.exists() or (args.video and mp4.exists()):
        parser.error("目标文件已存在，请更换 --output 目录")
    preview = Preview(args.side, v14=args.v14)
    args.output.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(preview.model, width=640, height=2 * HEIGHT) as renderer:
        preview.comparison(renderer).save(png)
        print(png.resolve())
        if args.video:
            preview.motion(renderer, mp4)
            print(mp4.resolve())


if __name__ == "__main__":
    main()
