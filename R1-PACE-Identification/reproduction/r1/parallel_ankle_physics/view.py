"""显示闭链仿真实际积分得到的状态：全身R1 + 脚踝机构特写。

动画读取本模块保存的物理状态，不调用inverse把杆画上去；杆与脚的姿态均来自MuJoCo。
--record输出MP4；不加则打开交互窗口。--axis pitch/roll显示仅一个关节的激励。
"""

import argparse
import os
import subprocess
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--axis", choices=["pitch", "roll", "both"], default="pitch")
    p.add_argument("--record", type=Path)
    a = p.parse_args()
    if a.record:
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(a.run / "r1_closed_chain.xml"))
    data = mujoco.MjData(model)
    archive = a.run / ("animation_states.npz" if a.axis == "both" else a.axis + "_single_joint.npz")
    with np.load(archive) as z:
        states, times = z["states"].copy(), z["time_s"].copy()

    def set_state(k):
        mujoco.mj_setState(model, data, states[k], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        mujoco.mj_forward(model, data)

    set_state(0)
    full = mujoco.MjvCamera()
    full.lookat[:] = [0, 0, 1.1]
    full.distance = 3.2
    full.azimuth = 125
    full.elevation = -12
    detail = mujoco.MjvCamera()
    # 从本次模型脚踝位置取特写，左右脚均可使用。
    import json

    side = json.loads((a.run / "result.json").read_text())["side"]
    # 原URDF的小腿圆柱会挡住后侧连杆；只改变透明度，不改质量或碰撞设置。
    shin_id = model.body(side + "_knee_link").id
    model.geom_rgba[model.geom_bodyid == shin_id, 3] = 0.14
    detail.lookat[:] = data.body(side + "_ankle_pitch_link").xpos + [0, 0, 0.12]
    detail.distance = 0.68
    detail.azimuth = 155 if side == "left" else 25
    detail.elevation = -8
    if a.record:
        from PIL import Image, ImageDraw, ImageFont

        a.record.parent.mkdir(parents=True, exist_ok=True)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
        fps = 25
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
                "1000x600",
                "-framerate",
                str(fps),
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
        try:
            with mujoco.Renderer(model, height=600, width=500) as renderer:
                for frame, k in enumerate(range(0, len(times), round(1 / fps / (times[1] - times[0])))):
                    set_state(k)
                    images = []
                    for camera in [full, detail]:
                        renderer.update_scene(data, camera=camera)
                        images.append(renderer.render())
                    image = Image.fromarray(np.concatenate(images, axis=1))
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((0, 0, 1000, 78), fill=(20, 25, 35))
                    draw.text(
                        (12, 7),
                        f"R1 / {side} ankle / {a.axis}-only excitation"
                        if a.axis != "both"
                        else f"R1 / {side} ankle / combined excitation",
                        font=font,
                        fill="white",
                    )
                    draw.text(
                        (12, 31),
                        "Motor-driven rigid links + physical closed-loop constraints",
                        font=font,
                        fill="yellow",
                    )
                    draw.text(
                        (12, 55),
                        f"t = {times[k]:.2f} s | Orange: cranks / Green & pink: rods / Blue: foot",
                        font=font,
                        fill="white",
                    )
                    writer.stdin.write(np.asarray(image).tobytes())
                    if frame == 40:
                        image.save(a.record.with_suffix(".png"))
        finally:
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("Video encoding failed")
        print(a.record.resolve())
    else:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = detail.lookat
            viewer.cam.distance = detail.distance
            viewer.cam.azimuth = detail.azimuth
            viewer.cam.elevation = detail.elevation
            start = time.monotonic()
            while viewer.is_running():
                k = int(
                    ((time.monotonic() - start) % (times[-1] + times[1] - times[0]))
                    / (times[1] - times[0])
                )
                with viewer.lock():
                    set_state(k)
                viewer.sync()
                time.sleep(0.01)


if __name__ == "__main__":
    main()
