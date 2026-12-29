"""Shared physical specification and record integrity, independent of both engines."""

import hashlib
import json
from pathlib import Path

# Structural and numerical protocol checks below rely on Python assertions.
if not __debug__:
    raise RuntimeError("Run the matched experiment without -O to enable its audit checks")

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets/xcbot_v14.urdf"
GEOMETRY = ROOT / "parallel_ankle/geometry.json"
DYNAMICS = ROOT / "parallel_ankle_physics/dynamics.json"
MOTOR = json.loads(DYNAMICS.read_text())
KP = MOTOR["motor_kp_Nm_rad"]
KD = MOTOR["motor_kd_Nm_s_rad"]
EFFORT = MOTOR["motor_effort_limit_Nm"]

# Use the same motor sampling period as the closed chain. Integrate the
# reference and both fitted models with half its nominal physical step.
SAMPLE_DT = MOTOR["sample_dt_s"]
STEP_DT = MOTOR["physics_dt_s"] / 2
SAMPLE_MS = 1000 * SAMPLE_DT
DELAY_STEPS = 10
GRID_COUNT = (DELAY_STEPS + 1) ** 2


def write(path, value):
    temp = path.with_suffix(".pending.json")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_hashes():
    provenance = json.loads(URDF.with_name("provenance.json").read_text())
    if provenance["files_sha256"][URDF.name] != sha(URDF):
        raise ValueError("XCBOT URDF changed. Synchronize the robot assets before running.")
    return {
        str(path.relative_to(ROOT)): sha(path)
        for path in [URDF, URDF.with_name("provenance.json"), GEOMETRY, DYNAMICS]
    }


def resolve_reference(output, protocol):
    reference = (output.parent / protocol["reference_root"]).resolve()
    if sha(reference / "frozen_reference_manifest.json") != protocol["reference_manifest_sha256"]:
        raise ValueError(f"Reference manifest hash mismatch: {reference}")
    return reference


def verify_records(reference):
    manifest = json.loads((reference / "frozen_reference_manifest.json").read_text())
    if manifest["count"] != len(manifest["files"]):
        raise ValueError("Mismatched reference record count")
    for rel, digest in manifest["files"].items():
        if sha(reference / rel) != digest:
            raise ValueError(f"Reference record hash mismatch: {rel}")
    return manifest
