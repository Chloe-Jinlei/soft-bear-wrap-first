#!/usr/bin/env python3
"""Check both deformed sleeve loops against the recorded bear motion. NumPy only."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def arm_embedding(bear, side, centers):
    # Compute the reference curve in the local mesh. The barycentric weights
    # then work in any world pose or deformation of those tetrahedra.
    centers = np.array(centers, dtype=float)
    if side == "left":
        centers[:, 0] *= -1
    samples = np.vstack(
        [np.linspace(a, b, 9, endpoint=False) for a, b in itertools.pairwise(centers)] + [centers[-1:]]
    )
    tet = bear["tetra"]
    v = bear["points"][tet].astype(float)
    inv = np.linalg.inv((v[:, 1:] - v[:, :1]).transpose(0, 2, 1))
    nodes, weights = [], []
    for x in samples:
        w = np.einsum("nij,nj->ni", inv, x - v[:, 0])
        w = np.column_stack((1 - w.sum(1), w))
        k = np.argmax(w.min(1))
        if w[k].min() < -1e-4:
            raise ValueError(f"{side} centerline leaves the reference solid")
        nodes.append(tet[k])
        weights.append(w[k])
    return np.array(nodes), np.array(weights)


def boundary_ids(cotton, side):
    faces = cotton["faces"]
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    loop = cotton[side + "_hole_indices"]
    boundary = {tuple(x) for x in edges[counts == 1]}
    if len(set(loop)) != len(loop) or not all(
        tuple(sorted((a, b))) in boundary for a, b in zip(loop, np.roll(loop, -1))
    ):
        raise ValueError(f"{side} loop is not a simple sequence of free mesh edges")
    return loop


def point_edge_distance(p, loop):
    e = np.roll(loop, -1, axis=0) - loop
    u = np.clip(np.sum((p - loop) * e, axis=1) / np.sum(e * e, axis=1), 0.0, 1.0)
    return np.linalg.norm(p - loop - u[:, None] * e, axis=1).min()


def inside(p, poly):
    a, b = poly, np.roll(poly, -1, axis=0)
    cross = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    x = a[:, 0] + (b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) / (b[:, 1] - a[:, 1] + 1e-30)
    return bool((cross & (x > p[0])).sum() % 2)


def fan_crossings(curve, rim, normal):
    # Intersect each centerline segment with a virtual triangular fan whose
    # perimeter is the actual spatial rim. These faces have no physical role.
    a = rim
    b = np.roll(rim, -1, axis=0)
    normals = np.cross(a, b)
    orient = normals @ normal
    coherent = bool(np.all(orient > 0) or np.all(orient < 0))
    d = curve @ normals.T
    i, j = np.where((d[:-1] * d[1:] <= 0) & (abs(d[:-1] - d[1:]) > 1e-15))
    if len(i) == 0:
        return [], coherent
    t = d[i, j] / (d[i, j] - d[i + 1, j])
    hits = curve[i] + t[:, None] * (curve[i + 1] - curve[i])
    n = normals[j]
    v = np.sum(np.cross(a[j], hits) * n, axis=1) / np.sum(n * n, axis=1)
    u = np.sum(np.cross(hits, b[j]) * n, axis=1) / np.sum(n * n, axis=1)
    valid = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    distinct = []
    for p in hits[valid]:
        if all(np.linalg.norm(p - q) > 1e-7 for q in distinct):
            distinct.append(p)
    return distinct, coherent


def measure(curve, paw, rim, sign):
    c = rim.mean(0)
    rim, curve = rim - c, curve - c
    axes = np.linalg.svd(rim, full_matrices=False)[2]
    n = axes[-1] * (1 if axes[-1, 0] * sign > 0 else -1)
    sd = curve @ n
    depths = (paw - c) @ n
    projected = rim @ axes[:2].T
    margin = 0.0
    for i in np.flatnonzero((sd[:-1] * sd[1:] <= 0) & (abs(np.diff(sd)) > 1e-12)):
        u = sd[i] / (sd[i] - sd[i + 1])
        p = (curve[i] + u * (curve[i + 1] - curve[i])) @ axes[:2].T
        if inside(p, projected):
            margin = max(margin, point_edge_distance(p, projected))
    hits, coherent = fan_crossings(curve, rim, n)
    rim_gap = min((point_edge_distance(p, rim) for p in hits), default=0.0)
    outside = sd[0] < 0 < sd[-1]
    plane_ok = bool(outside and margin > 0.002)
    fan_ok = bool(coherent and len(hits) == 1 and rim_gap > 0.002)
    return {
        "root_mm": sd[0] * 1000,
        "tip_mm": sd[-1] * 1000,
        "paw_mean_mm": depths.mean() * 1000,
        "paw_min_mm": depths.min() * 1000,
        "paw_points_outside": int((depths > 0).sum()),
        "max_rim_plane_error_mm": abs(rim @ n).max() * 1000,
        "plane_margin_mm": margin * 1000,
        "spatial_rim_margin_mm": rim_gap * 1000,
        "spatial_hit_count": len(hits),
        "fan_consistent": coherent,
        "fan_hit_xyz_mm": ((hits[0] + c) * 1000).tolist() if len(hits) == 1 else None,
        "plane_core": plane_ok,
        "spatial_core": fan_ok,
        "fully_out": bool(plane_ok and fan_ok and depths.min() > 0.003 and depths.mean() > 0.030),
    }


def intervals(records, key):
    on = np.array([r[key] for r in records], bool)
    starts = np.flatnonzero(np.diff(np.r_[False, on].astype(int)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[on, False].astype(int)) == -1)
    return [
        {
            "start_s": records[i]["time_s"],
            "end_s": records[j]["time_s"],
            "previous_sample_s": records[i - 1]["time_s"] if i else None,
            "frames": int(j - i + 1),
        }
        for i, j in zip(starts, ends)
    ]


def sweep(path, loops, t, sign):
    # Signed volumes for each moving fan face, relative to the moving apex.
    origins = loops.mean(axis=1)
    a = loops - origins[:, None]
    b = np.roll(a, -1, axis=1)
    p = path - origins
    d = np.sum(np.cross(a, b) * p[:, None], axis=2)
    hits = []
    for i, j in zip(*np.where(d[:-1] * d[1:] < 0)):
        lo, hi = 0.0, 1.0
        for _ in range(32):
            u = 0.5 * (lo + hi)
            A, B, P = [s[i] * (1 - u) + s[i + 1] * u for s in (a[:, j], b[:, j], p)]
            N = np.cross(A, B)
            if N @ P * d[i, j] > 0:
                lo = u
            else:
                hi = u
        v = np.dot(np.cross(A, P), N) / np.dot(N, N)
        w = np.dot(np.cross(P, B), N) / np.dot(N, N)
        if min(v, w, 1 - v - w) < -1e-7:
            continue
        gap = point_edge_distance(P, a[i] * (1 - u) + a[i + 1] * u)
        outward = bool(d[i + 1, j] * N[0] * sign > 0)
        hits.append(
            {
                "bracket_s": [float(t[i]), float(t[i + 1])],
                "interpolated_s": float(t[i] * (1 - u) + t[i + 1] * u),
                "rim_margin_mm": float(gap * 1000),
                "outward": outward,
            }
        )
    return hits


def passage_history(nodes, weights, rim, paws, body, cloth, times, sign):
    """Bracket sign changes using both the rim motion and the paw motion."""
    loops = cloth[:, rim].astype(float)
    arm_tip = body[:, nodes[-1]].astype(float).transpose(0, 2, 1) @ weights[-1]
    paw_mid = body[:, paws].astype(float).mean(1)
    last_hits = {}
    for j in paws:
        hits = sweep(body[:, j].astype(float), loops, times, sign)
        last_hits[str(j)] = hits[-1] if hits else None
    return {
        "arm_tip_events": sweep(arm_tip, loops, times, sign),
        "paw_centroid_events": sweep(paw_mid, loops, times, sign),
        "paw_points_with_crossing": sum(hit is not None for hit in last_hits.values()),
        "paw_points_last_crossing_outward": sum(
            bool(hit and hit["outward"]) for hit in last_hits.values()
        ),
        "paw_point_last_events": last_hits,
    }


def check(root, run=None):
    run = run or root / "runs/dressing"
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    centers = report["geometry"]["bear"]["arm_centerline_centers_local_m"]
    bear = np.load(root / "assets/bear.npz", allow_pickle=False)
    cotton = np.load(root / "assets/cotton.npz", allow_pickle=False)
    replay = np.load(run / "replay-frames.npz", allow_pickle=False)
    times, phases = replay["time_s"], replay["phase"]
    body, cloth = replay["bear_positions"], replay["cloth_positions"]
    if not np.all(np.diff(times) > 0):
        raise ValueError("Replay time is not strictly increasing")
    start = np.flatnonzero(phases == "press")[0]
    audit = {
        "replay": run.name + "/replay-frames.npz",
        "frames_in_replay": len(times),
        "first_checked_s": float(times[start]),
        "last_checked_s": float(times[-1]),
        "max_sample_interval_s": float(np.diff(times).max()),
        "frames_checked_per_side": len(times) - int(start),
        "method": "Each recorded frame from press through final hold. A 28-point tetrahedral "
        "material arm curve must pass through its own deformed hole. The plane check uses "
        "an outward SVD normal, inward root, outward tip and >2 mm polygon margin. "
        "The spatial check requires one hit on a consistently oriented centroid fan "
        "and >2 mm from the actual 3D boundary. Fully out also requires all paw samples "
        "beyond +3 mm and mean above +30 mm along the plane normal.",
        "sweep_method": "Across the entire replay, interpolate the motion of each rim vertex "
        "and tracked paw point linearly between successive samples. Bracket sign changes "
        "relative to each moving fan face, bisect for an intersection, and require "
        "the hit to lie inside that triangle. Times within brackets are estimates. "
        "A paw point can cross as the sleeve wraps around the arm, before grasping.",
        "scope": "The fan fills the opening for measurement only. This sampled test does "
        "not certify continuous-time motion or exclude cloth intersections.",
        "sides": {},
    }
    for side, sign in [("right", 1), ("left", -1)]:
        nodes, weights = arm_embedding(bear, side, centers)
        rim = boundary_ids(cotton, side)
        paws = bear[side + "_paw_indices"]
        history = passage_history(nodes, weights, rim, paws, body, cloth, times, sign)
        rows = []
        for k in range(start, len(times)):
            arm = np.sum(body[k, nodes] * weights[:, :, None], axis=1)
            row = measure(arm, body[k, paws].astype(float), cloth[k, rim].astype(float), sign)
            rows.append(dict(frame=int(k), time_s=float(times[k]), phase=str(phases[k]), **row))
        series = {key: intervals(rows, key) for key in ("plane_core", "spatial_core", "fully_out")}
        selected = {0, len(rows) - 1}
        for key in series:
            for i, row in enumerate(rows):
                if i and row[key] != rows[i - 1][key]:
                    selected.update([i - 1, i])
        grasp = report["wrapping"]["arm_extraction"]["grasps"][side]["time_s"]
        history["last_crossing_before_grasp_ids"] = [
            int(j)
            for j, event in history["paw_point_last_events"].items()
            if event and event["interpolated_s"] < grasp
        ]
        selected.add(int(np.argmin(abs(times[start:] - grasp))))
        final_run = series["fully_out"][-1] if rows[-1]["fully_out"] else None
        minima = None
        if final_run:
            tail = rows[-final_run["frames"] :]
            minima = {
                key: min(r[key] for r in tail)
                for key in ("plane_margin_mm", "spatial_rim_margin_mm", "paw_min_mm", "paw_mean_mm")
            }
        audit["sides"][side] = {
            "boundary_edges": len(rim),
            "paw_samples": len(paws),
            "logged_grasp_s": grasp,
            "intervals": series,
            "moving_aperture_sweep": history,
            "final_continuous_run_minima": minima,
            "transition_samples": [rows[i] for i in sorted(selected)],
        }
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Method B repository root")
    parser.add_argument("--run", type=Path, help="Input simulation directory")
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    args = parser.parse_args()
    result = check(args.root, args.run)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    for side in result["sides"].values():
        sweep_result = side["moving_aperture_sweep"]
        if (
            not side["final_continuous_run_minima"]
            or sweep_result["paw_points_last_crossing_outward"] != side["paw_samples"]
            or not any(e["outward"] for e in sweep_result["arm_tip_events"])
            or not any(e["outward"] for e in sweep_result["paw_centroid_events"])
        ):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
