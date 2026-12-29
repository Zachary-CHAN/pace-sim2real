"""Tests for the walking-log audit without requiring the hardware trace."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from .walk_check import (
    FRAME_END,
    IDS,
    geometry_check,
    load_models,
    match_driver,
    parse_body,
    read_driver,
    replay,
)


def body_sample():
    def info(text):
        return f"[INFO] [1234.100000000] [body_control_node]: {text}\n"

    def ids(tag):
        return "".join(f"id: {i}, {tag}: {i:.6f}, other fields\n" for i in IDS)

    def channels(names, tag):
        return "".join(
            f"{name}: q_{tag}: {i:.6f}, qdot_{tag}: 0.000000, tor_{tag}: 0.000000\n"
            for name, i in zip(names, IDS)
        )

    motors = ("左踝上电机", "左踝下电机", "右踝上电机", "右踝下电机")
    joints = ("左踝pitch", "左踝roll", "右踝pitch", "右踝roll")
    msg = (
        info("------主控循环-频率100hz------")
        + info("------MOTION 发布------")
        + info("------主控循环-频率100hz------")
        + info("有同步的消息robot_states: encos + imu")
        + info("------MOTION 发布------")
        + ids("Q_a")
        + "p_to_s\n电机\n"
        + channels(motors, "a")
        + "关节\n"
        + channels(joints, "a")
        + ids("q_a")
        + "当前时间timer: 0.010000\ngait_a: 0.000000\n"
        + "".join(f"command_vel_{k}: 0.000000\n" for k in "xyz")
        + ids("q_d")
        + "s_to_p\n关节\n"
        + channels(joints, "d")
        + "电机\n"
        + channels(motors, "d")
        + ids("Q_d")
    )
    return msg.replace(
        "q_d: 11.000000, qdot", "q_d: 11.00" + info("插入日志") + "0000, qdot"
    ).encode()


class WalkCheckTests(unittest.TestCase):
    def test_interleaving_and_incomplete_blocks(self):
        raw = body_sample()
        values, _, _, info = parse_body(raw)
        self.assertEqual(info["skipped_cycles"], 1)
        np.testing.assert_equal(values[0, :, :, 0], np.tile(IDS, (4, 1)))
        for a, b in [(b"Q_a: 5", b"Q_a: 6"), ("左踝上电机".encode(), b"lost")]:
            with self.assertRaises(ValueError):
                parse_body(raw.replace(a, b, 1))

    def test_driver_requires_same_frame_without_reuse(self):
        def packet(i):
            return f"motor_id={i} pos=0.365 spd=0.200 cur=1.000 temperature=22 error_code=0 info_code=1\n".encode()

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "driver.log"
            full = b"".join(packet(i) for i in IDS)
            path.write_bytes(
                FRAME_END.join([packet(5), full[len(packet(5)) :], full, full])
            )
            frames, info = read_driver(path)
        self.assertEqual(info["complete_ankle_frames"], 1)
        states = np.tile([0.364500, 0.2, 2.1], (3, 4, 1))
        np.testing.assert_equal(
            match_driver(frames, states, [False, True, True]), [0, 3, 0]
        )

    def test_log_replay_distinguishes_axis_and_handles_invalid_commands(self):
        models = load_models()
        for key, left_expected in {
            "legacy": [0.60115661, -0.48125006],
            "axis_only": [0.60115661, -0.59781242],
            "previous": [0.60048319, -0.60007228],
            "current": [0.63834854, -0.67640890],
            "mesh": [0.6, -0.6],
        }.items():
            for sign, ankle in zip((1, -1), models[key]):
                np.testing.assert_allclose(
                    ankle.inverse([-0.6, 0]),
                    sign * np.array(left_expected),
                    atol=5e-9,
                    rtol=0,
                )
        values = np.zeros((3, 4, 4, 3))
        q = np.array([[-0.40, 0.15], [-0.25, -0.2], [-0.35, 0.12]])
        for i, ankle in enumerate(models["legacy"]):
            ids = slice(2 * i, 2 * i + 2)
            m = ankle.inverse(q)
            values[:, 0, ids, 0] = values[:, 3, ids, 0] = m
            values[:, 1, ids, 0] = values[:, 2, ids, 0] = q
            length, _ = geometry_check(ankle, q, m)
            np.testing.assert_allclose(length, 0, atol=1e-10)
        values[0, 2, :2, 0] = [-0.8, 0.8]
        values[0, 3, 0, 0] = 0.0
        values[2, 2, 3, 0] = 0.9
        raw = values[:, 0, :, 0].round(3)
        raw[2] = np.nan
        stats, columns = replay(models, values, raw)
        self.assertEqual(stats["all_commands_outside_urdf"], 1)
        self.assertEqual(
            stats["models"]["legacy"]["zero_vs_no_closure_disagreements"], 0
        )
        self.assertTrue(np.isnan(columns["legacy"]["fk"][2]).all())
        self.assertTrue(np.isnan(columns["legacy"]["command_ik"][0, :2]).all())
        old = stats["models"]["legacy"]["fk_bilateral_rad"]
        self.assertEqual(old["n"], 2)
        self.assertLess(max(old["rmse"]), 1e-9)
        self.assertGreater(
            min(stats["models"]["current"]["fk_bilateral_rad"]["rmse"]), 0.01
        )
        for task, n in (
            ("fk", 2),
            ("driver_fk", 2),
            ("feedback_ik", 2),
            ("command_ik", 1),
        ):
            comp = stats["comparison"][task]
            self.assertEqual(comp["n"], n)
            before, after = (
                np.linalg.norm(stats["models"][key][task + "_bilateral_rad"]["rmse"])
                / 2
                for key in ("previous", "current")
            )
            self.assertAlmostEqual(comp["delta_rad"], after - before)
            self.assertAlmostEqual(comp["change_percent"], 100 * (after / before - 1))

    def test_sw71_and_v14_compare_only_common_samples(self):
        models = load_models()
        values = np.zeros((2, 4, 4, 3))
        # This left target closes for all earlier designs but not for SW71.
        values[0, 2, :2, 0] = [-0.65, -0.6]
        values[1, 2, :2, 0] = [-0.6, 0]
        values[:, 3, :2, 0] = models["legacy"][0].inverse(values[:, 2, :2, 0])
        stats, columns = replay(models, values, values[:, 0, :, 0])
        self.assertEqual(stats["reference"], "controller_log")
        self.assertIsNone(stats["logged_hardware_revision"])
        self.assertFalse(stats["independent_foot_measurement"])
        for key, spacing in (("previous", 75), ("current", 71)):
            report = stats["models"][key]
            self.assertAlmostEqual(report["foot_ball_y_spacing_mm"], spacing)
            np.testing.assert_allclose(report["rod_lengths_mm"], [277, 164.5])
            self.assertEqual(report["command_ik_bilateral_rad"]["n"], 1)
            self.assertEqual(report["right"]["command_ik_rad"]["n"], 2)
        self.assertAlmostEqual(
            stats["models"]["current"]["foot_ball_distance_mm"], np.hypot(71, 3)
        )
        self.assertTrue(np.isfinite(columns["previous"]["command_ik"][0]).all())
        self.assertTrue(np.isnan(columns["current"]["command_ik"][0, :2]).all())
        comparison = stats["comparison"]["command_ik"]
        delta = (
            columns["current"]["command_ik"][1] - columns["previous"]["command_ik"][1]
        )
        self.assertAlmostEqual(
            comparison["prediction_difference_rad"]["overall_rmse"],
            np.linalg.norm(delta) / 2,
        )
