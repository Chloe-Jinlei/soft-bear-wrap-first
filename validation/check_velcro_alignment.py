#!/usr/bin/env python3
"""Measure corresponding material rows on both physical Velcro strips.

Python >=3.11 and NumPy only. Supply a replay NPZ, a single state NPZ, or
a run directory. Relative inputs resolve under --root, then under the cwd.
By default the primary archive is runs/reality/replay-frames.npz.

python validation/check_velcro_alignment.py --compare reference-motion/upstream.npz
python validation/check_velcro_alignment.py --root . runs/new/replay-frames.npz \
    --compare /path/to/previous.npz --output alignment.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tomllib

import numpy as np


def require(valid, message):
    if not valid:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve(root, path):
    path = Path(path).expanduser()
    return ((root / path) if (root / path).exists() else path).resolve()


def label(root, path):
    return str(path.relative_to(root)) if path.is_relative_to(root) else path.name


def strip_grid(p, f, config):
    """Mirror VelcroGeometry's strip rule and pair material coordinates, never indices."""
    x, y = p[:, :2].T
    inset = float(config.get("strip_inset_m", 0.0))
    width = float(config["strip_width_m"])
    require(0 <= inset < inset + width < np.ptp(x) / 2, "Invalid strip width or inset")
    grids, counts = [], []
    for depth in (x - x.min(), x.max() - x):
        ids = np.flatnonzero((depth >= inset - 1e-9) & (depth <= inset + width + 1e-9))
        # Integer nanometres remove floating-point roundoff from the reflected X coordinates.
        keys = np.rint(np.column_stack([y[ids], depth[ids]]) * 1e9).astype(np.int64)
        rows, cols = (np.unique(v) for v in keys.T)
        require(
            len(rows) >= 2
            and len(cols) >= 2
            and len(ids) == len(rows) * len(cols)
            and len(np.unique(keys, axis=0)) == len(ids),
            "Incomplete material grid on a strip",
        )
        grid = ids[np.lexsort((keys[:, 1], keys[:, 0]))].reshape(len(rows), len(cols))
        faces = f[np.isin(f, ids).all(axis=1)]
        edges = {
            tuple(sorted((a, b))) for i, j, k in faces.tolist() for a, b in ((i, j), (j, k), (k, i))
        }
        for group in (grid, grid.T):
            require(
                all(tuple(sorted(pair)) in edges for line in group for pair in zip(line, line[1:])),
                "Grid neighbors are not connected on a physical strip",
            )
        require(len(faces) == 2 * (len(rows) - 1) * (len(cols) - 1), "Incomplete strip triangulation")
        grids.append(grid)
        counts.append(len(faces))
    left, right = grids
    require(
        left.shape == right.shape
        and np.allclose(y[left], y[right], rtol=0, atol=1e-9)
        and np.allclose(x[left] - x.min(), x.max() - x[right], rtol=0, atol=1e-9),
        "Cannot match both strips by material Y and edge depth",
    )
    info = dict(
        width_mm=width * 1000,
        inset_mm=inset * 1000,
        rows=len(rows),
        columns=len(cols),
        material_y_mm=(rows / 1e6).tolist(),
        depth_mm=(cols / 1e6).tolist(),
        nodes_per_strip=left.size,
        triangles_per_strip=counts[0],
    )
    return grids, info


def read_run_info(archive):
    """Use the last retained segment's bond log for joined runs, when available."""
    folder = archive.parent
    if archive.name != "replay-frames.npz":
        return {}
    manifest = folder / "join-manifest.json"
    if manifest.is_file():
        join = json.loads(manifest.read_text())
        require(sha256(archive) == join["replay_sha256"], "Stale join manifest")
        folder = folder / join["segments"][-1]["directory"]
    report = folder / "report.json"
    return json.loads(report.read_text()) if report.is_file() else {}


def load(root, name, override):
    path = resolve(root, name)
    if path.is_dir():
        path /= "replay-frames.npz"
    report = read_run_info(path)
    with np.load(path, allow_pickle=False) as a:
        cp = a["cloth_positions"]
        meta = json.loads(str(a["metadata"])) if "metadata" in a else {}
        config = (
            meta.get("config")
            or report.get("config")
            or tomllib.loads((root / "config.toml").read_text())
        )
        if cp.ndim == 2:
            cp = cp[None, ...]
            sim = config["simulation"]
            times = np.array([meta["step"] * sim["substeps"] * sim["substep_dt"]])
            phase = np.array([meta["phase"]])
            bonds = meta.get("velcro", {}).get("bonds", [])
            active = np.array([sum(b["active"] for b in bonds)])
        else:
            times = a["time_s"]
            phase = a["phase"].astype(str)
            active = a["active_bonds"]
            bonds = report.get("wrapping", {}).get("velcro", {}).get("activation_events", [])
    require(
        cp.ndim == 3 and len(cp) > 0 and cp.shape[-1] == 3 and np.isfinite(cp).all(),
        "Invalid cloth_positions",
    )
    require(
        times.shape == phase.shape == active.shape == (len(cp),)
        and np.isfinite(times).all()
        and np.all(np.diff(times) > 0),
        "Invalid frame metadata or ordering",
    )
    expected = (meta.get("asset_sha256") or report.get("source_sha256") or {}).get("cotton.npz")
    meshes = (
        [resolve(root, override)]
        if override
        else [
            path.parent / "source-at-run/assets/cotton.npz",
            root / "assets/cotton.npz",
            root / "baseline/cotton.npz",
        ]
    )
    for mesh in meshes:
        if not mesh.is_file() or (expected and sha256(mesh) != expected):
            continue
        with np.load(mesh, allow_pickle=False) as data:
            p, f = data["points"], data["faces"]
        if p.shape == cp.shape[1:]:
            break
    else:
        raise ValueError(f"No matching cotton mesh for {path.name}. Set --mesh or --compare-mesh.")
    (left, right), grid = strip_grid(p, f, config["velcro"])
    info = dict(
        archive=label(root, path),
        archive_sha256=sha256(path),
        mesh=label(root, mesh),
        mesh_sha256=sha256(mesh),
        frames=len(cp),
        grid=grid,
    )
    if bonds:
        events = []
        for b in bonds:
            source = b["source_node"]
            nodes, weights = np.asarray(b["target_nodes"]), np.asarray(b["barycentric"])
            require(
                source in left and np.isin(nodes, right).all() and np.isclose(weights.sum(), 1.0),
                "Bond and physical strip geometry disagree",
            )
            ys = float(p[source, 1]) * 1000
            yt = float(weights @ p[nodes, 1]) * 1000
            events.append(
                dict(
                    id=b["id"],
                    activation_s=b["activation_time_s"],
                    active_at_report_end=b["active"],
                    source_node=source,
                    target_nodes=nodes.tolist(),
                    target_weights=weights.tolist(),
                    source_y_mm=ys,
                    target_y_mm=yt,
                    material_dy_mm=ys - yt,
                )
            )
        info["bond_log"] = events
    return (
        info,
        times,
        phase,
        active,
        cp[:, left].astype(float) * 1000,
        cp[:, right].astype(float) * 1000,
    )


def metrics(left, right):
    """Positions have shape [time, material row, depth, xyz] in millimetres."""
    lrow, rrow = left.mean(axis=2), right.mean(axis=2)
    delta = lrow - rrow
    dz = delta[..., 2]
    lz, rz = left[..., 2], right[..., 2]
    hi_l, hi_r = (z.max(axis=(1, 2)) for z in (lz, rz))
    lo_l, lo_r = (z.min(axis=(1, 2)) for z in (lz, rz))
    overlap = np.maximum(0.0, np.minimum(hi_l, hi_r) - np.maximum(lo_l, lo_r))
    union = (hi_l - lo_l) + (hi_r - lo_r) - overlap
    metrics = dict(
        top_dz_mm=dz[:, 0],
        bottom_dz_mm=dz[:, -1],
        mean_dz_mm=dz.mean(axis=1),
        mean_abs_row_dz_mm=np.abs(dz).mean(axis=1),
        rms_row_dz_mm=np.sqrt((dz**2).mean(axis=1)),
        max_abs_row_dz_mm=np.abs(dz).max(axis=1),
        max_abs_node_dz_mm=np.abs(lz - rz).max(axis=(1, 2)),
        projected_high_dz_mm=hi_l - hi_r,
        projected_low_dz_mm=lo_l - lo_r,
        left_z_span_mm=hi_l - lo_l,
        right_z_span_mm=hi_r - lo_r,
        z_overlap_mm=overlap,
        z_overlap_iou=np.divide(overlap, union, out=np.zeros_like(union), where=union > 1e-9),
        mean_rear_xz_gap_mm=np.linalg.norm(delta[..., [0, 2]], axis=-1).mean(axis=1),
        mean_row_gap_3d_mm=np.linalg.norm(delta, axis=-1).mean(axis=1),
    )
    return metrics, lrow[..., 2], rrow[..., 2]


def summarize(root, name, mesh, requests, series):
    info, t, phase, active, left, right = load(root, name, mesh)
    stats, lz, rz = metrics(left, right)

    def frame(i, rows=True):
        data = dict(frame=int(i), time_s=float(t[i]), phase=str(phase[i]), active_bonds=int(active[i]))
        data.update({k: float(v[i]) for k, v in stats.items()})
        if rows:
            data.update(
                left_row_z_mm=lz[i].tolist(),
                right_row_z_mm=rz[i].tolist(),
                row_dz_mm=(lz[i] - rz[i]).tolist(),
            )
        return data

    indices = {"first_sample": 0}

    def include(label, mask, which=-1):
        ids = np.flatnonzero(mask)
        if len(ids):
            indices[label] = int(ids[which])

    include("wrap_end_sample", phase == "wrap")
    include("press_start_sample", phase == "press", 0)
    include("first_bonded_sample", active > 0, 0)
    include("press_end_sample", phase == "press")
    include("right_pull_last_sample", phase == "pull_right")
    include("left_pull_first_sample", phase == "pull_left", 0)
    include("first_thread_arms_sample", phase == "thread_arms", 0)
    indices["final"] = len(t) - 1
    for target in requests:
        if t[0] <= target <= t[-1]:
            indices[f"nearest_{target:g}s"] = int(np.argmin(abs(t - target)))
    info["stages"] = {key: frame(i) for key, i in indices.items()}
    joined = np.flatnonzero(active > 0)
    if len(joined):
        err = stats["mean_abs_row_dz_mm"][joined]
        info["bonded_samples"] = dict(
            count=len(joined),
            mean_abs_row_dz_mm=float(err.mean()),
            worst_frame=frame(joined[np.argmax(err)], False),
            best_frame=frame(joined[np.argmin(err)], False),
        )
    if series:
        info["series"] = [frame(i, False) for i in range(len(t))]
    return info


def rounded(item):
    if isinstance(item, dict):
        return {k: rounded(v) for k, v in item.items()}
    if isinstance(item, list):
        return [rounded(v) for v in item]
    return round(item, 6) if isinstance(item, float) else item


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("archive", nargs="?", default="runs/reality/replay-frames.npz")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--mesh", help="Explicit cotton.npz for the primary archive")
    ap.add_argument("--compare", help="Earlier replay, checkpoint or run directory")
    ap.add_argument("--compare-root", type=Path, help="Repository containing the earlier version")
    ap.add_argument("--compare-mesh")
    ap.add_argument(
        "--time-s", action="append", type=float, default=[], help="Additional sample time, repeatable"
    )
    ap.add_argument("--series", action="store_true", help="Also include frame-wise scalar metrics")
    ap.add_argument("--output", type=Path, help="JSON path, default stdout")
    args = ap.parse_args()
    root = args.root.resolve()
    data = {
        "method": {
            "units": "millimetres, seconds, zero-based frames",
            "pairing": "Match material Y and mirrored distance from each short edge on physical strip triangles.",
            "height": "World Z, left minus right. Each row averages all its physical strip columns.",
            "edges": "Top is material Y minimum (front at rest), bottom is Y maximum. Labels stay fixed if the cloth folds.",
            "projection": "World Z range of all strip vertices. IoU is 1D overlap divided by union. Rear view uses orthographic XZ.",
            "timing": "Sampled phases and bond counts. A first bonded frame is not an exact activation timestamp.",
            "scope": "Geometric alignment only. Projected overlap does not establish contact or adhesion.",
        }
    }
    try:
        primary = summarize(root, args.archive, args.mesh, args.time_s, args.series)
        data["primary"] = primary
        if args.compare:
            previous = summarize(
                (args.compare_root or root).resolve(),
                args.compare,
                args.compare_mesh,
                args.time_s,
                args.series,
            )
            data["previous"] = previous
            changes = {}
            for stage, row in primary["stages"].items():
                old = previous["stages"].get(stage)
                if old is not None:
                    changes[stage] = {
                        key: row[key] - old[key]
                        for key in row
                        if key.endswith("_mm") and isinstance(row[key], float)
                    }
                    changes[stage]["z_overlap_iou"] = row["z_overlap_iou"] - old["z_overlap_iou"]
            data["primary_minus_previous"] = changes
        text = json.dumps(rounded(data), indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(text)
        else:
            print(text, end="")
    except (OSError, KeyError, ValueError, IndexError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
