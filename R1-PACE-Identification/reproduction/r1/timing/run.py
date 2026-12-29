"""冻结后生成合成日志；真值单独保存，只用于结果复核。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .analyze_logs import EVENT, SYNC, analyze

R1 = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def digest():
    return {
        str(p.relative_to(R1)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*HERE.glob("*.py"), HERE / "protocol.json"]
    }


def write_csv(path, columns, values):
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(values)


def synthetic(name, seed, n, ne):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 0.3, n)
    forward = rng.uniform(0.00015, 0.0006, n)
    reverse = rng.uniform(0.00015, 0.0006, n)
    processing = rng.uniform(0.0001, 0.0003, n)
    rate = 200e-6 if name.startswith("drift_") else 0.0

    def offset(s):
        return 0.0075 + rate * np.asarray(s)

    declared = 200.0 if name == "drift_bounded" else 0.0
    stamp = 0.05 if name == "timestamp_resolution" else 0.0
    if name == "asymmetric":
        reverse = rng.uniform(0.005, 0.008, n)
    t2 = t + forward
    t3 = t2 + processing
    t4 = t3 + reverse
    sync = np.column_stack((t, t2 + offset(t2), t3 + offset(t3), t4))
    if name == "clock_jump":
        sync[n // 2 :, 1:3] += 0.005
    send = np.linspace(1, 8, ne)
    cmd = rng.uniform(0.0148, 0.0152, ne)
    queue = np.full(ne, 0.0005)
    fb = rng.uniform(0.0298, 0.0302, ne)
    if name == "queue_added":
        cmd = rng.uniform(0.0198, 0.0202, ne)
        queue[:] = 0.0075
    receive = send + cmd
    apply = receive + queue
    sample = apply + 0.02
    arrival = sample + fb
    events = np.column_stack(
        (send, receive + offset(receive), apply + offset(apply), sample + offset(sample), arrival)
    )
    truth = np.column_stack(
        (cmd * 1000, queue * 1000, (cmd + queue) * 1000, fb * 1000, offset(send) * 1000)
    )
    if stamp:
        sync = np.round(sync / 0.0001) * 0.0001
        events = np.round(events / 0.0001) * 0.0001
    return sync, events, truth, declared, stamp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    p = json.loads((HERE / "protocol.json").read_text())
    hashes = digest()
    manifest = dict(
        status="running", protocol=p, source_sha256=hashes, new_robot_physics_trials=0, inputs=[]
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "protocol_frozen.json").write_text(
        json.dumps(dict(protocol=p, source_sha256=hashes, frozen_before_data=True), indent=2) + "\n"
    )
    summaries = []
    for i, name in enumerate(p["cases"]):
        folder = out / name
        folder.mkdir()
        sync, events, truth, drift, stamp = synthetic(
            name, p["seed_base"] + i, p["sync_count"], p["event_count"]
        )
        write_csv(folder / "sync.csv", ["exchange_id", *SYNC], [[j, *v] for j, v in enumerate(sync)])
        write_csv(folder / "events.csv", ["cycle_id", *EVENT], [[j, *v] for j, v in enumerate(events)])
        write_csv(
            folder / "truth_evaluation_only.csv",
            [
                "cycle_id",
                "command_transport_ms",
                "robot_queue_ms",
                "send_to_apply_ms",
                "feedback_transport_ms",
                "offset_at_send_ms",
            ],
            [[j, *v] for j, v in enumerate(truth)],
        )
        # 算法调用不接收truth，也不读取机器人运动或动力学参数。
        result = analyze(sync, events, p["reference_s"], drift, stamp, p["max_width_ms"], "synthetic")
        (folder / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
        meta = dict(
            name=name,
            declared_drift_ppm=drift,
            stamp_error_ms=stamp,
            input_sha256={
                f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.glob("*.csv")
            },
        )
        manifest["inputs"].append(meta)
        row = dict(
            case=name,
            clock_valid=result["clock"]["valid"],
            clock_width_ms=result["clock"]["width_ms"],
            maximum_stage_width_ms=result["max_stage_width_ms"],
            precision_gate_passed=result["precision_gate_passed"],
        )
        if result["stages"]["valid"]:
            for k, j in [
                ("command_transport", 0),
                ("robot_queue", 1),
                ("send_to_apply", 2),
                ("feedback_transport", 3),
            ]:
                a = np.asarray(result["stages"]["intervals_ms"][k])
                row[k + "_coverage"] = float(
                    np.mean((truth[:, j] >= a[:, 0] - 1e-8) & (truth[:, j] <= a[:, 1] + 1e-8))
                )
        summaries.append(row)
        print(row, flush=True)
    assert digest() == hashes
    manifest.update(status="completed", synthetic_cases=len(summaries), source_unchanged=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
