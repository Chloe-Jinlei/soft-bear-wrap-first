#!/usr/bin/env python3
"""Audit physical cloth/bear surface distances from a saved replay using C++17."""

import argparse
import ctypes as ct
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def build(folder):
    compiler = os.environ.get("CXX", "c++")
    target = folder / "surface_gap.so"
    source = Path(__file__).resolve().with_name("surface_gap.cpp")
    command = [compiler, "-O3", "-std=c++17", "-fPIC", "-shared", str(source), "-o", str(target)]
    if subprocess.run([*command, "-fopenmp"], capture_output=True, check=False).returncode:
        subprocess.run(command, check=True)
    audit = ct.CDLL(str(target)).audit
    xyz = np.ctypeslib.ndpointer(dtype=np.float64, ndim=3, flags="C_CONTIGUOUS")
    idx = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS")
    out = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    audit.argtypes = [xyz, ct.c_int, idx, ct.c_int] * 2 + [ct.c_int] * 3 + [out]
    audit.restype = None
    return audit


def evaluate(fn, x, fx, y, fy, depth, jobs):
    args = []
    for positions, tri in [(x, fx), (y, fy)]:
        if (
            positions.shape[0] != len(x)
            or positions.shape[2] != 3
            or tri.shape[1] != 3
            or not np.isfinite(positions).all()
            or tri.min() < 0
            or tri.max() >= positions.shape[1]
        ):
            raise ValueError("Invalid mesh or frame sequence")
        args.extend(
            [
                np.ascontiguousarray(positions, np.float64),
                positions.shape[1],
                np.ascontiguousarray(tri, np.int32),
                len(tri),
            ]
        )
    rows = np.empty((len(x), 9))
    fn(*args, len(x), depth, jobs, rows)
    return rows


def self_test(fn):
    # Separated triangles, a transverse edge hit, crossing only between frames,
    # and a coplanar edge crossing without an interior vertex.
    p = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    q = np.array([[0.5, 0.5, -1.0], [0.5, 0.5, 1.0], [2.0, 2.0, 1.0]])
    c = np.array([[1.05, 1.05, 0.0], [1.05, -0.1, 0.0], [-0.1, 1.05, 0.0]])
    t = np.array([[0, 1, 2]])
    rows = evaluate(
        fn,
        np.stack([p] * 5),
        t,
        np.stack([p + [0, 0, 1.0], p - [0, 0, 1.0], q, c, p + [3, 0, 0]]),
        t,
        10,
        1,
    )
    if not np.allclose(rows[:, 0], [1.0, 1.0, 0.0, 0.0, 1.0], atol=1e-12) or rows[0, 3] != 2:
        raise RuntimeError("Surface gap kernel failed its reference cases")


def witness(x, y):
    # Independent linear solve for a segment piercing the opposite triangle.
    for name, lines, face in [("cloth", x, y), ("bear", y, x)]:
        for i in range(3):
            start = lines[i]
            edge = lines[(i + 1) % 3] - start
            M = np.column_stack((edge, face[0] - face[1], face[0] - face[2]))
            try:
                t, u, v = np.linalg.solve(M, face[0] - start)
            except np.linalg.LinAlgError:
                continue
            if min(t, 1 - t, u, v, 1 - u - v) >= -1e-9:
                point = start + t * edge
                bary = np.array([1 - u - v, u, v])
                return {
                    "edge_mesh": name,
                    "local_edge": [i, (i + 1) % 3],
                    "fraction": t,
                    "other_triangle_barycentric": bary.tolist(),
                    "position_m": point.tolist(),
                    "residual_m": float(np.linalg.norm(point - bary @ face)),
                }
    return None


def audit(args):
    run = args.run
    if not run.is_absolute():
        run = args.root / run if (args.root / run).is_dir() else args.root / "runs" / run
    replay = np.load(run / "replay-frames.npz", allow_pickle=False)
    cloth = np.load(args.root / "assets/cotton.npz", allow_pickle=False)
    bear = np.load(args.root / "assets/bear.npz", allow_pickle=False)
    x, y = replay["cloth_positions"].astype(float), replay["bear_positions"].astype(float)
    times = replay["time_s"]
    if len(times) != len(x) or len(x) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("Expected one strictly increasing time per replay frame")
    fx = cloth["faces"]
    fy = bear["surface_point_indices"][bear["surface_faces"]]
    cells = bear["tetra"]
    faces = np.vstack([np.delete(cells, j, axis=1) for j in range(4)])
    unique, n = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    if not np.array_equal(unique[n == 1], np.unique(np.sort(fy, axis=1), axis=0)):
        raise ValueError("Bear surface triangles do not match the tetrahedral boundary")
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(Path(tmp))
        self_test(fn)
        rows = evaluate(fn, x, fx, y, fy, args.depth, args.jobs)
    frame_rows = []
    intervals = []
    issues = []
    states = ["clear", "unresolved", "contact_or_intersection"]
    for k, row in enumerate(rows):
        gap, i, j, status, bound, ci, bj, u, depth = row
        frame_rows.append([k, float(times[k]), float(gap * 1000), int(i), int(j)])
        if k + 1 == len(times):
            break
        # A true contact at the right endpoint also belongs to this interval.
        if rows[k + 1, 0] <= 1e-10 and status != 2:
            status, ci, bj, u = 2, rows[k + 1, 1], rows[k + 1, 2], 1.0
            bound = 0.0
        ci, bj = int(ci), int(bj)
        intervals.append([k, states[int(status)], float(bound * 1000), int(depth)])
        if status:
            ia, ib = fx[ci], fy[bj]
            a = (1 - u) * x[k, ia] + u * x[k + 1, ia]
            b = (1 - u) * y[k, ib] + u * y[k + 1, ib]
            issues.append(
                {
                    "frame": k,
                    "bracket_s": [float(times[k]), float(times[k + 1])],
                    "state": states[int(status)],
                    "fraction": float(u),
                    "test_time_s": float(times[k] + u * (times[k + 1] - times[k])),
                    "endpoint_minima_mm": [float(gap * 1000), float(rows[k + 1, 0] * 1000)],
                    "cloth_face": ci,
                    "bear_face": bj,
                    "cloth_indices": ia.tolist(),
                    "bear_indices": ib.tolist(),
                    "edge_face_witness": witness(a, b) if status == 2 else None,
                }
            )
    m = int(rows[:, 0].argmin())
    distance, i, j = rows[m, :3]
    clear = [r[2] for r in intervals if r[1] == "clear"]
    return {
        "run": run.name,
        "frames": len(times),
        "intervals": len(intervals),
        "cloth_faces": len(fx),
        "physical_bear_faces": len(fy),
        "method": "Zero-thickness cloth triangles against the tetrahedral bear boundary. Euclidean vertex-face and edge-edge distances plus edge-face penetration checks. Zero-based face and frame indices.",
        "interpolation": "Linear vertex paths between recorded samples only. Swept bounding boxes or midpoint distance minus half the largest relative vertex displacement bound the gap. Subdivide uncertain intervals. An intersection witness is one example, not a first-contact time.",
        "scope": "The saved frames do not disclose the true substep paths. Interpolated contact is not proof of simulation contact. Floating-point bounds use a 1e-10 m comparison tolerance.",
        "recursion_limit": args.depth,
        "closest_saved_frame": {
            "frame": m,
            "time_s": float(times[m]),
            "gap_mm": float(distance * 1000),
            "cloth_face": int(i),
            "bear_face": int(j),
        },
        "saved_frames_at_or_below_tolerance": int((rows[:, 0] <= 1e-10).sum()),
        "interval_counts": {state: sum(s[1] == state for s in intervals) for state in states},
        "minimum_lower_bound_for_clear_intervals_mm": min(clear, default=None),
        "interval_issues": issues,
        "frame_columns": ["frame", "time_s", "min_gap_mm", "cloth_face", "bear_face"],
        "frame_rows": frame_rows,
        "interval_columns": [
            "from_frame",
            "state",
            "conservative_lower_bound_mm",
            "max_recursion_depth",
        ],
        "interval_rows": intervals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Method B repository root")
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("runs/dressing"),
        help="Run name, repo-relative path or absolute run directory",
    )
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--depth", type=int, default=22)
    args = parser.parse_args()
    if not (1 <= args.depth <= 32 and args.jobs >= 1):
        parser.error("Use --depth 1..32 and positive --jobs")
    report = audit(args)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
