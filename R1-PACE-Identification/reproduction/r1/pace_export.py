"""Export offline V14 observations to the ETH PACE chirp_data.pt tensor format."""

import argparse
import json
from pathlib import Path

from .experiments import sha, write
from .parallel_ankle.kinematics import DEFAULT_GEOMETRY
from .recording import load_record


def export(path, output, *, geometry=DEFAULT_GEOMETRY, allow_unverified_geometry=False):
    import torch

    source_hash = sha(path)
    record = load_record(
        path, geometry=geometry, allow_unverified_geometry=allow_unverified_geometry
    )
    if sha(path) != source_hash:
        raise ValueError("Recording changed during export")
    meta = record["metadata"]
    order = meta["selected_joints"]
    columns = [record["joint_names"].index(name) for name in order]
    # Keep the time axis and an explicit (N, 1) column even for a single joint.
    arrays = {
        "time": record["time"],
        "dof_pos": record["dof_pos"][:, columns],
        "des_dof_pos": record["applied_dof_pos"][:, columns],
    }
    tensors = {k: torch.tensor(a, dtype=torch.float32, device="cpu") for k, a in arrays.items()}
    if not all(torch.isfinite(x).all() for x in tensors.values()):
        raise ValueError("Record exceeds PACE float32 range")

    verified = None
    if meta["ankle_coordinates"] != "driver_joint":
        if meta.get("geometry_sha256") != sha(geometry):
            raise ValueError("Geometry differs from the source recording")
        verified = json.loads(Path(geometry).read_text()).get("verified_for_r1") is True
    info = {
        key: meta.get(key)
        for key in (
            "robot",
            "task",
            "data_kind",
            "split",
            "reference_engine",
            "dt_s",
            "command_dt_s",
            "angle_unit",
            "time_unit",
            "sample_order",
            "control_mode",
            "ankle_coordinates",
            "geometry_sha256",
            "source_sha256",
            "source_json_sha256",
        )
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    target = output / "chirp_data.pt"
    torch.save(tensors, target)
    info.update(
        input_file=Path(path).name,
        input_sha256=source_hash,
        chirp_data_sha256=sha(target),
        joint_order=order,
        samples=len(record["time"]),
        des_dof_pos_source="applied_dof_pos",
        actuators={j: meta["actuators"][j] for j in order},
        geometry_verified_for_r1=verified,
        hardware_validated=False,
        exploratory_only=meta["data_kind"] == "synthetic"
        or verified is False
        or bool(meta.get("exploratory_only")),
        usage="Requires a custom XCBOT task with matching joint_order and one step per row. Export does not certify hardware.",
    )
    write(output / "chirp_data.json", info)
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Saved NPZ or hardware CSV with JSON")
    p.add_argument("--output", type=Path, required=True, help="New directory")
    p.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    p.add_argument("--allow-unverified-geometry", action="store_true", help="Exploratory use only")
    args = p.parse_args(argv)
    try:
        info = export(
            args.input,
            args.output,
            geometry=args.geometry,
            allow_unverified_geometry=args.allow_unverified_geometry,
        )
    except (ValueError, OSError, ImportError, KeyError) as exc:
        p.error(str(exc))
    print(
        f"{args.output}/chirp_data.pt ({info['samples']} samples, {len(info['joint_order'])} joints)"
    )
    print(info["usage"])
    if info["exploratory_only"]:
        print("Exploratory only.")


if __name__ == "__main__":
    main()
