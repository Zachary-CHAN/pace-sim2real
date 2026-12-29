"""实际日志入口。只接收时间日志，不接收关节运动或CMA参数。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .timing import fit_clock_interval, stage_delay_intervals

SYNC = ["t1_controller_send_s", "t2_robot_receive_s", "t3_robot_send_s", "t4_controller_receive_s"]
EVENT = [
    "controller_send_s",
    "robot_receive_s",
    "robot_apply_s",
    "robot_sample_s",
    "controller_receive_s",
]


def read_log(path, id_key, columns):
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(k not in rows[0] for k in [id_key, *columns]):
        raise ValueError("Log columns missing: " + ",".join([id_key, *columns]))
    ids = [r[id_key] for r in rows]
    if len(set(ids)) != len(ids) or any(not x for x in ids):
        raise ValueError("IDs must be nonempty and unique; each row must contain matched events")
    return np.asarray([[float(r[k]) for k in columns] for r in rows])


def analyze(
    sync, events, reference_s, drift_ppm, stamp_error_ms, max_width_ms=2.5, evidence_kind="unverified"
):
    if evidence_kind not in ["synthetic", "recorded", "unverified"]:
        raise ValueError("Unknown evidence kind")
    clock = fit_clock_interval(sync, reference_s, drift_ppm, stamp_error_ms, max_width_ms)
    stage = stage_delay_intervals(events, clock)
    summary = {}
    width = None
    if stage["valid"]:
        for k, v in stage["intervals_ms"].items():
            a = np.asarray(v)
            summary[k] = dict(
                median_interval_ms=np.median(a, axis=0).tolist(),
                maximum_width_ms=float(max(a[:, 1] - a[:, 0])),
            )
        width = max(v["maximum_width_ms"] for v in summary.values())
    precise = bool(
        clock["valid"] and clock["precise_enough"] and stage["valid"] and width <= max_width_ms
    )
    return dict(
        clock=clock,
        stages=stage,
        stage_summary=summary,
        evidence_kind=evidence_kind,
        precision_gate_passed=precise,
        max_stage_width_ms=width,
        hardware_calibrated=False,
        controller_parameters_changed=False,
        review_status="Synthetic verification only"
        if evidence_kind == "synthetic"
        else "Ready for timing-log review"
        if precise
        else "Insufficient consistency or precision",
        assumptions="Correct sequence matching, bounded timestamp errors and clock drift, nonnegative transport, stated software event meaning. Gates do not independently prove these assumptions.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sync-log", required=True, type=Path)
    p.add_argument("--event-log", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference-s", required=True, type=float)
    p.add_argument("--drift-ppm", required=True, type=float)
    p.add_argument("--stamp-error-ms", required=True, type=float)
    p.add_argument("--max-width-ms", type=float, default=2.5)
    p.add_argument(
        "--evidence-kind", choices=["synthetic", "recorded", "unverified"], default="unverified"
    )
    a = p.parse_args()
    sync = read_log(a.sync_log, "exchange_id", SYNC)
    events = read_log(a.event_log, "cycle_id", EVENT)
    result = analyze(
        sync, events, a.reference_s, a.drift_ppm, a.stamp_error_ms, a.max_width_ms, a.evidence_kind
    )
    # 不覆盖现有分析，防止把人工试验记录悄悄替换掉。
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(a.output)


if __name__ == "__main__":
    main()
