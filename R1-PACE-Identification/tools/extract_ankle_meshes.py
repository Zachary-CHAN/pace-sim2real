"""Extract the two rotating XCBOT V14 ankle cranks from each fixed shank STL.

The CAD geometry is measured in the neutral ankle frame, in mm. The output
binary STLs use metres. No mass, collision or encoder calibration is inferred.
"""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "reproduction/r1/assets"
OUTPUT = ASSETS / "ankle"
FACET = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attribute", "<u2")])


def read_stl(data):
    count = int.from_bytes(data[80:84], "little")
    if not count or len(data) != 84 + 50 * count:
        raise ValueError("Expected binary STL with 50-byte facets")
    faces = np.frombuffer(data, FACET, offset=84)
    if not np.isfinite(faces["v"]).all():
        raise ValueError("Non-finite mesh vertices")
    return faces


def write_stl(faces):
    header = b"XCBOT V14 visual mesh, metres".ljust(80, b"\0")
    return header + len(faces).to_bytes(4, "little") + faces.tobytes()


def fit_radius(points):
    """Fit a circle in XZ or a sphere in XYZ, without constraining the radius."""
    mean = points.mean(axis=0)
    q = points - mean
    matrix = np.column_stack((2 * q, np.ones(len(q))))
    x, _, rank, _ = np.linalg.lstsq(matrix, (q * q).sum(axis=1), rcond=None)
    if rank != matrix.shape[1]:
        raise ValueError("Degenerate feature fit")
    center = mean + x[:-1]
    distances = np.linalg.norm(points - center, axis=1)
    radius = distances.mean()
    errors = distances - radius
    if np.max(np.abs(errors)) > 0.001:
        raise ValueError("Unexpected feature geometry in XCBOT STL")
    return center, dict(
        vertices=len(points),
        radius_mm=round(float(radius), 8),
        rms_mm=round(float(np.sqrt(np.mean(errors**2))), 8),
        max_abs_mm=round(float(np.max(np.abs(errors))), 8),
    )


def measure(shank, foot, sign, height):
    # Use broad spatial windows to isolate the exposed face and the two ball
    # caps. The inner lip consists of the 12 innermost of the face's 27 points.
    x, y, z = shank.T
    band = np.abs(z - height) < 40
    face = shank[band & (sign * y > 42.8) & (x > -40)]
    upper = shank[band & (sign * y > 48.9) & (x < -40)]
    x, y, z = foot.T
    lower = foot[(np.abs(z) < 12) & (sign * y > 33.4) & (x < -40)]
    if (len(face), len(upper), len(lower)) != (27, 77, 77):
        raise ValueError("Expected V14 shaft lip and spherical stud surfaces")
    lip = face[np.argsort(np.linalg.norm(face - face.mean(axis=0), axis=1))[:12]]
    xz, a_fit = fit_radius(lip[:, [0, 2]])
    a = np.array([xz[0], lip[:, 1].mean(), xz[1]])
    b, b_fit = fit_radius(upper)
    c, c_fit = fit_radius(lower)
    if np.ptp(lip[:, 1]) > 0.001 or not np.allclose(
        [f["radius_mm"] for f in (a_fit, b_fit, c_fit)], [13.5, 4.7625, 4.7625], atol=0.001
    ):
        raise ValueError("Unexpected V14 lip plane or ball radii")
    for center, stats in ((a, a_fit), (b, b_fit), (c, c_fit)):
        stats["center_mm"] = center.round(8).tolist()
        stats["nominal_mm"] = (center.round(2) + 0.0).tolist()
    return dict(A=a_fit, B=b_fit, C=c_fit)


def crank_mask(points, indices, a):
    """Include the whole output flange, its six screws, the arm and its stud."""
    x, _, z = (points - a).T
    y = points[:, 1] * np.sign(a[1])
    hub = (y >= 23.999) & (np.hypot(x, z) < 30.001)
    arm = (y > 31) & (np.abs(z) < 45)
    # Screw shanks on a 50 mm bolt circle extend 0.5 mm behind the flange.
    for angle in np.deg2rad(np.arange(30, 360, 60)):
        r = np.hypot(x - 25 * np.cos(angle), z - 25 * np.sin(angle))
        hub |= (y > 23.49) & (r < 2.41)
    return (hub | arm)[indices].all(axis=1)


def edges(faces):
    return np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))


def seal(points, moved, a):
    """Triangulate the stock pair of concentric edge loops at |Y| = 24 mm."""
    pairs, counts = np.unique(np.sort(edges(moved), axis=1), axis=0, return_counts=True)
    rim = np.unique(pairs[counts == 1])
    delta = points[rim] - a
    radius = np.hypot(delta[:, 0], delta[:, 2])
    if len(rim) != 28 or not np.allclose(points[rim, 1], 24 * np.sign(a[1]), atol=0.001):
        raise ValueError("Crank split missed the V14 shaft seam")
    # The two polygons start at +X and advance in equal angular increments.
    # Connect the next vertex of whichever polygon has the smaller next angle.
    angle = np.arctan2(delta[:, 2], delta[:, 0])

    def ring(r, n):
        subset = np.flatnonzero(np.abs(radius - r) < 0.001)
        phase = np.rint(angle[subset] * n / (2 * np.pi)).astype(int) % n
        if not np.array_equal(np.sort(phase), np.arange(n)):
            raise ValueError("Unexpected flange edge ordering")
        return rim[subset[np.argsort(phase)]]

    outer, inner = ring(30, 16), ring(13, 12)
    i = j = 0
    triangles = []
    for _ in range(len(outer) + len(inner)):
        start, end = outer[i % len(outer)], inner[j % len(inner)]
        if (i + 1) * len(inner) <= (j + 1) * len(outer):
            i += 1
            mid = outer[i % len(outer)]
        else:
            j += 1
            mid = inner[j % len(inner)]
        triangles.append((start, mid, end) if a[1] > 0 else (end, mid, start))
    cap = np.array(triangles)
    # Each directed edge of the extracted mesh must have exactly one reverse.
    directed = edges(np.vstack((moved, cap)))
    unique = np.unique(directed, axis=0)
    if len(unique) != len(directed) or not np.array_equal(unique, np.unique(directed[:, ::-1], axis=0)):
        raise ValueError("The extracted crank has an open or inconsistent seam")
    return cap


def cap_faces(vertices):
    faces = np.zeros(len(vertices), dtype=FACET)
    faces["v"] = vertices
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    faces["normal"] = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    return faces


def extract_side(side, sources, ankle):
    name = f"{side}_knee_link.STL"
    shank = read_stl(sources[name])
    foot = read_stl(sources[f"{side}_ankle_roll_link.STL"])
    vertices, ids = np.unique(shank["v"].reshape(-1, 3), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    points = (vertices.astype(float) - ankle) * 1000
    foot_points = np.unique(foot["v"].reshape(-1, 3), axis=0).astype(float) * 1000
    remaining = np.ones(len(shank), dtype=bool)
    caps = []
    outputs = {}
    report = dict(source_knee_triangles=len(shank), ankle_in_knee_m=ankle.tolist())
    mirror = 1 if side == "left" else -1
    for link, sign, height in (("upper", -mirror, 270), ("lower", mirror, 160)):
        stats = measure(points, foot_points, sign, height)
        a = np.array(stats["A"]["nominal_mm"])
        mask = crank_mask(points, ids, a)
        if np.any(mask & ~remaining):
            raise ValueError("Overlapping crank selections")
        remaining[mask] = False
        cap = seal(points, ids[mask], a)
        caps.append(cap_faces(vertices[cap[:, ::-1]].astype(float)))
        crank = np.concatenate((shank[mask], cap_faces(vertices[cap].astype(float))))
        crank["v"] = crank["v"].astype(float) - (ankle + a / 1000)
        outputs[f"{side}_{link}_crank.STL"] = write_stl(crank)
        # A rod between the studs would cross this plane in the rear corridor.
        x, y, z = points[ids].transpose(2, 0, 1)
        crossings = (
            (z.min(axis=1) <= 80)
            & (z.max(axis=1) >= 80)
            & (x.min(axis=1) < -45)
            & ((sign * y).max(axis=1) > 30)
        )
        if crossings.any() or foot_points[:, 2].max() >= 80:
            raise ValueError("Check the source meshes for a newly included rod")
        stats.update(
            moved_triangles=int(mask.sum()),
            cap_triangles=len(cap),
            rear_corridor_crossings_at_z80_mm=int(crossings.sum()),
        )
        report[link] = stats
    outputs[name] = write_stl(np.concatenate([shank[remaining], *caps]))
    report["retained_knee_triangles_before_caps"] = int(remaining.sum())
    return outputs, report


def hashes(files):
    return {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}


def snapshot(meshes):
    urdf = (ASSETS / "xcbot_v14.urdf").read_bytes()
    model = ET.fromstring(urdf)
    inputs = {
        f"{side}_{part}_link.STL": (meshes / f"{side}_{part}_link.STL").read_bytes()
        for side in ("left", "right")
        for part in ("knee", "ankle_pitch", "ankle_roll")
    }
    outputs = {name: data for name, data in inputs.items() if "_ankle_" in name}
    sides = {}
    for side in ("left", "right"):
        origin = model.find(f"joint[@name='{side}_ankle_pitch_joint']/origin")
        roll = model.find(f"joint[@name='{side}_ankle_roll_joint']/origin")
        if (
            any(item.attrib["rpy"] != "0 0 0" for item in (origin, roll))
            or roll.attrib["xyz"] != "0 0 0"
        ):
            raise ValueError("Expected coincident V14 ankle frames at zero pose")
        ankle = np.fromstring(origin.attrib["xyz"], sep=" ")
        files, sides[side] = extract_side(side, inputs, ankle)
        outputs.update(files)
    report = dict(
        robot="xcbot_v14",
        verified_on_hardware=False,
        frame="Neutral ankle XYZ, mm. STL units are metres. Cranks translated to nominal A without rotation.",
        method="Least squares on unique vertices. A uses the XZ inner lip circle at the outer flange face Y. "
        "B and C use the exposed spherical surfaces. Residuals are radial distances to the fit.",
        precision="Nominal centers rounded to 0.01 mm. Fit residuals describe STL tessellation only.",
        partition="Original shank triangles split at |Y|=24 mm. Opposite annular caps close R13 to R30 seams.",
        rod_check="Triangle bounding boxes at Z=80 mm, X<-45 mm, outward Y>30 mm. Foot lies below that plane.",
        urdf_sha256=hashlib.sha256(urdf).hexdigest(),
        source_sha256=hashes(inputs),
        files_sha256=hashes(outputs),
        sides=sides,
    )
    files = {f"meshes/{name}": data for name, data in outputs.items()}
    files["mesh_fit.json"] = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xcbot-root", type=Path, default=ROOT.parent / "XCBOT")
    parser.add_argument("--check", action="store_true", help="Verify local outputs without writing")
    args = parser.parse_args()
    files = snapshot(args.xcbot_root / "meshes")
    for name, data in files.items():
        path = OUTPUT / name
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                parser.error(f"Missing or stale {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    print(f"{'Verified' if args.check else 'Extracted'} bilateral V14 ankle meshes in {OUTPUT}")


if __name__ == "__main__":
    main()
