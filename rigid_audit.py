#!/usr/bin/env python3
"""Read-only checks for the fixed, pre-posed bear and sleeves-first replay.

Run from repository root with the locked dependencies. The CSV row index is the IPC
state, not a rendered frame number. Use --quick to skip CGAL and C++ distance tests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import multiprocessing as mp
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from fem_ipc.velcro import Velcro
from validation import check_sleeves as sleeves
from validation import check_surface_gap as gap
from validation.check_velcro_alignment import metrics, strip_grid

ROOT = Path(__file__).resolve().parent
# Git 8368ee336dff57cadf5ccef0d5143854c7465fc4
UPSTREAM = {
    "config.toml": "2a84970f5b3b543bc9f6934fc6df75d857666a0c21aacc3c8825545bc9b3052c",
    "configs/fem_ipc.toml": "ead15ab210c96e78a3ca32600814d49409c1ed6c3803025a7f655baec972e6aa",
    "assets/bear.npz": "ff025e7e5402c0a3666672a1f55734df6dc4ae6453122cace95a68ce635fe912",
    "assets/cotton.npz": "84e674720e9620e6ff2db012197a3604fa3fb51d509a9ce29e03cbde548cc630",
    "fem_ipc/solver.py": "217035dffd3bab0dc730273b3d64e091c7be233a4bfa8f52b5305acb130d60d7",
    "fem_ipc/velcro.py": "042fc4c57765abb7c801dbd73cb2656c87b3600db2fa55b6035cae441a9ee32e",
    "velcro_contact.py": "7592665c523bf6327249555189fadbda9f537919dd4f7de216ca9e9b14101983",
}


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, default=lambda v: v.item(), allow_nan=False, indent=2) + "\n")


def read_npz(path):
    with np.load(path, allow_pickle=False) as arr:
        return {k: arr[k] for k in arr.files}


def first(t, mask):
    ids = np.flatnonzero(mask)
    return float(t[ids[0]]) if len(ids) else None


def sustained(t, mask):
    failures = np.flatnonzero(~np.asarray(mask, bool))
    i = failures[-1] + 1 if len(failures) else 0
    return float(t[i]) if i < len(t) else None


def rigid(b, x, columns):
    tet = b["tetra"]

    def det(q):
        return np.linalg.det(q[tet[:, 1:]] - q[tet[:, :1]])

    ref, posed = det(b["points"]), det(x[0])
    drift = np.array([np.linalg.norm(p - x[0], axis=1).max() for p in x])
    columns["bear_max_displacement_mm"] = drift * 1e3
    return {
        "nodes": x.shape[1],
        "tetrahedra": len(tet),
        "max_displacement_mm": drift.max() * 1e3,
        "exactly_fixed": bool(np.all(drift == 0)),
        "reference": "The rigid reference is the first recorded spread-arm pose.",
        "pose_check": "Volume ratios below compare this pre-pose to the original hanging-arm asset only.",
        "initial_volume_m3": posed.sum() / 6,
        "initial_inverted_or_collapsed": int((posed <= 0).sum()),
        "initial_min_volume_ratio_vs_hanging_asset": float((posed / ref).min()),
        "initial_max_volume_ratio_vs_hanging_asset": float((posed / ref).max()),
        "initial_bounds_m": [x[0].min(0).tolist(), x[0].max(0).tolist()],
    }


def parked_pads(cfg, pads, x, y):
    from fem_ipc.pads import pad_box

    xml = ROOT / "vendor/genesis-assets/xml/franka_emika_panda/panda.xml"
    _, half = pad_box(ET.parse(xml), cfg["ipc"])
    if pads.shape != (len(y), 4, 4, 4):
        raise ValueError("Expected four 4x4 pad transforms per frame")
    reach = np.abs(pads[:, :, :3, :3]) @ half
    centers = pads[:, :, :3, 3]
    low = (centers - reach).min(axis=0)
    high = (centers + reach).max(axis=0)

    def bound(points):
        delta = np.maximum(low - points.max((0, 1)), points.min((0, 1)) - high)
        return 1e3 * np.linalg.norm(np.maximum(delta, 0), axis=1).min()

    return {
        "method": "Distance lower bounds between axis-aligned boxes enclosing each pad and each mesh over the entire recording, including straight vertex paths.",
        "max_pad_center_displacement_mm": 1e3 * np.linalg.norm(centers - centers[0], axis=-1).max(),
        "cloth_lower_bound_mm": bound(y),
        "bear_lower_bound_mm": bound(x),
    }


def cloth_health(c, y, t, cfg, columns):
    f, p = c["faces"], c["points"]
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    d = p[e[:, 1]] - p[e[:, 0]]
    lengths = np.linalg.norm(d, axis=1)
    direction = np.where(
        abs(d[:, 1]) <= 1e-6 * lengths, 0, np.where(abs(d[:, 0]) <= 1e-6 * lengths, 1, 2)
    )
    grouped = {}
    for axis, name in enumerate(("warp", "weft", "bias")):
        ids = np.flatnonzero(direction == axis)
        a, b = e[ids].T
        peaks, where = [], []
        for q in y:
            strain = np.linalg.norm(q[a] - q[b], axis=1) / lengths[ids] - 1
            j = int(np.argmax(strain))
            peaks.append(strain[j])
            where.append(j)
        i = int(np.argmax(peaks))
        target = cfg["cloth"][name + "_max_extension"]
        grouped[name] = {
            "max_strain": peaks[i],
            "time_s": t[i],
            "frame": i,
            "nodes": e[ids[where[i]]].tolist(),
            "reference_target": target,
            "frames_above_target": int((np.array(peaks) > target).sum()),
        }
        columns[name + "_max_strain"] = peaks
    areas = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1) / 2
    return {
        "nodes": len(p),
        "faces": len(f),
        "area_m2": float(areas.sum()),
        "mass_g": areas.sum() * cfg["cloth"]["areal_density"] * 1e3,
        "edge_peak_strain": grouped,
        "scope": "Engineering strain of mesh edges relative to cotton.npz. Warp and weft follow material X and Y. Bias includes other directions. Targets are diagnostics.",
    }


def check_arms(b, c, x, y, t, columns):
    centers = json.loads((ROOT / "assets/metadata.json").read_text())["bear"][
        "arm_centerline_centers_local_m"
    ]
    sides = {}
    for side, sign in (("left", -1), ("right", 1)):
        nodes, weights = sleeves.arm_embedding(b, side, centers)
        paw = b[side + "_paw_indices"]
        rim = sleeves.boundary_ids(c, side)
        history = sleeves.passage_history(nodes, weights, rim, paw, x, y, t, sign)
        rows = []
        for i, time in enumerate(t):
            curve = (x[i, nodes] * weights[:, :, None]).sum(1)
            r = sleeves.measure(curve, x[i, paw], y[i, rim], sign)
            rows.append(dict(time_s=float(time), **r))
        for key in r:
            if key != "fan_hit_xyz_mm":
                columns[side + "_" + key] = [row[key] for row in rows]
        intervals = {
            key: sleeves.intervals(rows, key) for key in ("plane_core", "spatial_core", "fully_out")
        }
        v = intervals["fully_out"]
        tail = rows[-v[-1]["frames"] :] if rows[-1]["fully_out"] else []
        ok = history["paw_points_last_crossing_outward"] == len(paw)
        starts = (x[0, nodes] * weights[:, :, None]).sum(1)
        span = starts[-1] - starts[0]
        sides[side] = {
            "sign_x": sign,
            "boundary_edges": len(rim),
            "paw_samples": len(paw),
            "initial_arm_centerline_m": starts.tolist(),
            "initial_outward_reach_mm": span[0] * sign * 1e3,
            "initial_paw_mean_m": x[0, paw].mean(0).tolist(),
            "intervals": intervals,
            "final": rows[-1],
            "first_sustained_fully_out_s": v[-1]["start_s"] if tail else None,
            "sustained_minima": {
                k: min(row[k] for row in tail)
                for k in ("paw_min_mm", "paw_mean_mm", "plane_margin_mm", "spatial_rim_margin_mm")
            }
            if tail
            else None,
            "paw_points_last_crossing_outward": history["paw_points_last_crossing_outward"],
            "sweep_passed": ok
            and all(
                any(hit["outward"] for hit in history[key])
                for key in ("arm_tip_events", "paw_centroid_events")
            ),
            "moving_aperture_sweep": history,
        }
    return {
        "method": "Same criteria as validation/check_sleeves.py, applied from the initial state. The root is inward and tip outward relative to the fitted aperture plane. The arm curve crosses its own polygon and the coherently oriented centroid fan once in 3D with margins above 2 mm. All paw samples are above 3 mm outward and their mean above 30 mm.",
        "sweep": "Sign changes across moving fan triangles between successive samples are bisected with linear vertex motion. Fan faces are measurement surfaces only. Crossing times are estimates.",
        "sides": sides,
    }


def torso(c, y, t, cfg, columns):
    # Measure angular travel along the actual continuous material rows below the arm holes.
    p, faces = c["points"], c["faces"]
    edges = {
        tuple(sorted((int(a), int(b)))) for tri in faces for a, b in zip(tri, np.roll(tri, -1))
    }
    rows = []
    for level in np.unique(p[p[:, 1] >= 0, 1]):
        ids = np.flatnonzero(p[:, 1] == level)
        ids = ids[np.argsort(p[ids, 0])]
        if not all(tuple(sorted(pair)) in edges for pair in itertools.pairwise(ids)):
            raise ValueError("Broken material row below the sleeves")
        rows.append(ids)
    ids = np.array(rows)
    relative = y[:, ids, :2] - cfg["bear"]["position_xy"]
    theta = np.unwrap(np.arctan2(relative[..., 1], relative[..., 0]), axis=2)
    turns = np.abs(theta[:, :, -1] - theta[:, :, 0]) / (2 * np.pi)
    ends_behind = (relative[:, :, [0, -1], 1] > 0).all(2)
    count = ((turns >= 0.9) & ends_behind).sum(1)
    columns["torso_rows_wrapped"] = count
    columns["torso_median_turns"] = np.median(turns, axis=1)
    return {
        "method": "Net angular span around the vertical bear axis along each uninterrupted physical row from Y=0 to the hem. Count rows with at least 0.9 turns and both free edges behind the axis. The wrap test requires a majority of these rows. No seam segment is added.",
        "material_y_mm": (p[ids[:, 0], 1] * 1e3).tolist(),
        "rows": len(ids),
        "final_turns": turns[-1].tolist(),
        "final_rows_wrapped": count[-1],
        "first_majority_s": first(t, count > len(ids) / 2),
        "sustained_majority_s": sustained(t, count > len(ids) / 2),
    }


def fastener(c, y, t, stored, cfg, columns, aux):
    p, f = c["points"], c["faces"]
    (left, right), grid = strip_grid(p, f, cfg["velcro"])
    stats, l, r = metrics(y[:, left] * 1e3, y[:, right] * 1e3)
    columns.update(stats)
    offset = [
        *cfg["cloth"]["position_xy"],
        cfg["table"]["height"] + cfg["cloth"]["initial_clearance"],
    ]
    model = Velcro(p + offset, f, cfg["velcro"])
    # Each step reads the previous committed state before integration.
    reconstructed = np.zeros(len(t), dtype=int)
    errors = np.zeros(len(t))
    mask = np.zeros(y.shape[:2], bool)
    verify_targets = {"bond_k", "bond_target"}.issubset(aux)
    target_error = np.zeros(len(t))
    k_error = np.zeros(len(t))
    h = cfg["simulation"]["substep_dt"] * cfg["simulation"]["substeps"]
    for i in range(1, len(t)):
        model.update(y[i - 1], float(t[i - 1]), h)
        reconstructed[i] = model.active_bonds
        if model.active_bonds:
            mask[i, [b["source_node"] for b in model._active]] = True
            errors[i] = model.geometry.errors(y[i], model._active).max() * 1e3
        if verify_targets:
            locked = np.flatnonzero(aux["guide_k"][i] > 0) if "guide_k" in aux else None
            nodes, positions = model.targets(y[i - 1], locked=locked)
            k = np.zeros(len(p))
            targets = np.zeros_like(p)
            k[nodes] = cfg["ipc"]["bond_stiffness"]
            targets[nodes] = positions
            k_error[i] = np.abs(aux["bond_k"][i] - k).max()
            target_error[i] = np.linalg.norm(aux["bond_target"][i] - targets, axis=1).max()
    columns["recomputed_bonds"] = reconstructed
    columns["max_bond_error_mm"] = errors
    mismatch = (
        np.flatnonzero((aux["bond_mask"] != mask).any(1)).tolist() if "bond_mask" in aux else None
    )
    if verify_targets:
        columns["recomputed_bond_target_max_error_m"] = target_error
        columns["recomputed_bond_stiffness_max_error_N_per_m"] = k_error
    report = model.metrics(y[-1])
    src = np.array([b["source_node"] for b in report["activation_events"] if b["active"]], int)
    return {
        "method": "Re-run the upstream contact, dwell and break model from empty history using each prior committed state. Alignment pairs identical material rows. Contact sites are discrete, with no calibrated bonded area or peel force.",
        "grid": grid,
        "model": report,
        "initial_logged": int(stored[0]),
        "final_logged": int(stored[-1]),
        "peak_logged": int(stored.max()),
        "first_bonded_state_s": first(t, stored > 0),
        "sustained_bonded_s": sustained(t, stored > 0),
        "first_recomputed_activation_s": min(
            (e["activation_time_s"] for e in report["activation_events"]), default=None
        ),
        "recomputed_count_mismatch_frames": np.flatnonzero(stored != reconstructed).tolist(),
        "recomputed_source_mask_mismatch_frames": mismatch,
        "recomputed_target_max_error_m": target_error.max() if verify_targets else None,
        "recomputed_stiffness_max_error_N_per_m": k_error.max() if verify_targets else None,
        "final_bonded_source_nodes": len(src),
        "possible_source_nodes": left.size,
        "final_bonded_material_rows": len(np.unique(p[src, 1])),
        "final_rows_dz_mm": (l[-1] - r[-1]).tolist(),
        "final_mean_abs_row_dz_mm": stats["mean_abs_row_dz_mm"][-1],
        "final_mean_row_gap_3d_mm": stats["mean_row_gap_3d_mm"][-1],
    }


def cgal_check(i):
    from igl.copyleft import cgal

    x, y, fx, fy, static = _surfaces
    return (
        len(cgal.intersect_other(x[i], fx, y[i], fy, True)[0]),
        len(cgal.remesh_self_intersections(y[i], fy, True)[2]),
        len(cgal.remesh_self_intersections(x[i], fx, True)[2]) if i == 0 or not static else 0,
    )


def geometry(b, c, x, y, t, columns, jobs, static):
    global _surfaces
    fx = b["surface_point_indices"][b["surface_faces"]]
    fy = c["faces"]
    faces = np.vstack([np.delete(b["tetra"], j, axis=1) for j in range(4)])
    unique, n = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    if not np.array_equal(unique[n == 1], np.unique(np.sort(fx, axis=1), axis=0)):
        raise ValueError("Surface does not match the tetrahedral boundary")
    _surfaces = x, y, fx, fy, static
    with mp.get_context("fork").Pool(jobs) as pool:
        counts = np.array(list(pool.imap(cgal_check, range(len(t)), chunksize=10)))
    if static:
        counts[:, 2] = counts[0, 2]
    names = ("bear_cloth", "cloth_self", "bear_self")
    events = {}
    for j, name in enumerate(names):
        columns[name + "_intersection_pairs"] = counts[:, j]
        events[name] = np.flatnonzero(counts[:, j]).tolist()
    with tempfile.TemporaryDirectory() as tmp:
        fn = gap.build(Path(tmp))
        gap.self_test(fn)
        table = gap.evaluate(fn, y, fy, x, fx, 22, jobs)
    # Include right endpoints and mark the last sample as having no next interval.
    status = table[:-1, 3].astype(int)
    status[table[1:, 0] <= 1e-10] = 2
    columns.update(
        min_gap_mm=table[:, 0] * 1e3,
        closest_cloth_face=table[:, 1].astype(int),
        closest_bear_face=table[:, 2].astype(int),
        next_interval_status=np.r_[status, -1],
        next_interval_lower_bound_mm=np.r_[np.where(status == 0, table[:-1, 4] * 1e3, 0), 0],
        next_interval_subdivision_depth=np.r_[table[:-1, 8].astype(int), -1],
    )
    m = int(np.argmin(table[:, 0]))
    return {
        "method": "CGAL via libigl at all saved states, reusing the first bear self-test if the pose is exactly fixed. Distances and sweeps via validation/surface_gap.cpp using the cloth midsurface and the tetrahedral boundary. The interpolation test covers straight vertex paths between successive states only. Tolerance is 1e-10 m. Self-intersection checks cover discrete samples only.",
        "scope": "Interval status 0 means separated, 1 unresolved, 2 within tolerance or intersecting, -1 no following interval.",
        "bear_faces": len(fx),
        "cloth_faces": len(fy),
        "intersection_frames": events,
        "minimum_gap_mm": float(table[m, 0] * 1e3),
        "minimum_frame": m,
        "minimum_time_s": float(t[m]),
        "minimum_cloth_face": int(table[m, 1]),
        "minimum_bear_face": int(table[m, 2]),
        "intervals_clear": int((status == 0).sum()),
        "unresolved_intervals": np.flatnonzero(status == 1).tolist(),
        "contact_intervals": np.flatnonzero(status == 2).tolist(),
        "passed": bool(not counts.any() and not status.any() and table[:, 0].min() > 1e-10),
    }


def audit(run, out, jobs=6, quick=False):
    out.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads((ROOT / "config.toml").read_text())
    cfg.update(tomllib.loads((ROOT / "configs/fem_ipc.toml").read_text()))
    b = read_npz(ROOT / "assets/bear.npz")
    c = read_npz(ROOT / "assets/cotton.npz")
    archive = run / "replay-frames.npz"
    with np.load(archive, allow_pickle=False) as a:
        t = a["time" if "time" in a else "time_s"].astype(float)
        phase = a["phase"].astype(str)
        active = a["bonds" if "bonds" in a else "active_bonds"]
        x = a["bear" if "bear" in a else "bear_positions"].astype(float)
        y = a["cloth" if "cloth" in a else "cloth_positions"].astype(float)
        aux = {k: a[k] for k in ("guide_k", "bond_k", "bond_target", "bond_mask", "pads") if k in a}
    if (
        len(t) < 2
        or t.shape != phase.shape
        or t.shape != active.shape
        or x.shape != (len(t), *b["points"].shape)
        or y.shape != (len(t), *c["points"].shape)
        or not all(np.isfinite(v).all() for v in (t, x, y, active, *aux.values()))
        or (np.diff(t) <= 0).any()
    ):
        raise ValueError("Invalid frame count, geometry, numeric data or timestamps")
    sources = {name: sha(ROOT / name) for name in UPSTREAM}
    columns = {"frame": np.arange(len(t)), "time_s": t, "phase": phase, "active_bonds": active}
    checks = {
        "upstream_inputs_match": sources == UPSTREAM,
        "sampling_100hz": np.allclose(np.diff(t), 0.01, rtol=0, atol=2e-6),
    }
    pads = None
    if "pads" in aux:
        pads = parked_pads(cfg, aux["pads"], x, y)
        checks["pads_outside_contact_range"] = min(
            pads["bear_lower_bound_mm"], pads["cloth_lower_bound_mm"]
        ) > 1e3 * (cfg["ipc"]["contact_distance"] + cfg["ipc"]["full_thickness"] / 2)
    if (run / "report.json").is_file():
        report = json.loads((run / "report.json").read_text())
        logged = report.get("config", {})
        checks["logged_cloth_material_and_contact_match"] = all(
            logged.get(k) == cfg[k] for k in ("cloth", "velcro")
        ) and all(
            logged.get("ipc", {}).get(k) == cfg["ipc"][k]
            for k in (
                "full_thickness",
                "warp_E",
                "weft_E",
                "shear_coefficient",
                "contact_distance",
                "resistance",
                "mu_bear_cloth",
                "mu_self",
                "mu_table",
                "bond_stiffness",
            )
        )
    release = None
    if "guide_k" in aux:
        columns["guided_vertices"] = (aux["guide_k"] > 0).sum(1)
        free = columns["guided_vertices"] == 0
        released = sustained(t, free)
        tail = t >= released if released is not None else np.zeros(len(t), bool)
        release = {
            "first_sustained_no_guides_s": released,
            "unguided_observation_s": float(t[-1] - released) if tail.any() else 0,
            "minimum_bonds_after_release": int(active[tail].min()) if tail.any() else None,
            "final_guided_vertices": int(columns["guided_vertices"][-1]),
        }
        checks["held_after_guide_release"] = bool(tail.sum() > 1 and active[tail].min() > 0)
    info = rigid(b, x, columns)
    checks["bear_exactly_fixed"] = info["exactly_fixed"]
    checks["positive_initial_tetrahedra"] = info["initial_inverted_or_collapsed"] == 0
    for obj, pos in (("bear", x), ("cloth", y)):
        h = (pos[:, :, 2].min(1) - cfg["table"]["height"]) * 1e3
        checks[obj + "_above_table"] = bool(h.min() >= 0)
        columns[obj + "_min_height_mm"] = h
    cloth = cloth_health(c, y, t, cfg, columns)
    arm = check_arms(b, c, x, y, t, columns)
    dump(out / "sleeves.json", arm)
    both = np.array(columns["left_fully_out"]) & np.array(columns["right_fully_out"])
    onset = sustained(t, both)
    wrapped = torso(c, y, t, cfg, columns)
    hook = fastener(c, y, t, active, cfg, columns, aux)
    dump(out / "velcro.json", hook)
    wrap_s = first(t, phase == "wrap")
    press_s = first(t, phase == "press")
    activation = hook["first_recomputed_activation_s"]
    wrap_done = wrapped["sustained_majority_s"]
    stage_ids = np.r_[0, np.flatnonzero(phase[1:] != phase[:-1]) + 1]
    checks.update(
        both_sleeves_out_final=bool(both[-1]),
        initially_unthreaded=all(not columns[s + "_spatial_core"][0] for s in arm["sides"]),
        arms_spread_outward=all(s["initial_outward_reach_mm"] > 0 for s in arm["sides"].values()),
        all_paws_crossed_outwards=all(s["sweep_passed"] for s in arm["sides"].values()),
        both_sleeves_before_wrap=onset is not None and wrap_s is not None and onset < wrap_s,
        both_sleeves_before_geometric_wrap=onset is not None
        and wrapped["first_majority_s"] is not None
        and onset < wrapped["first_majority_s"],
        wrapped_before_activation=wrap_done is not None
        and activation is not None
        and wrap_done < activation,
        activation_during_press=activation is not None
        and press_s is not None
        and phase[np.searchsorted(t, activation)] == "press",
        bonds_match_reconstruction=not hook["recomputed_count_mismatch_frames"],
        bonded_through_end=active[-1] > 0
        and hook["first_bonded_state_s"] == hook["sustained_bonded_s"],
    )
    if hook["recomputed_source_mask_mismatch_frames"] is not None:
        checks["bonded_source_nodes_match"] = not hook["recomputed_source_mask_mismatch_frames"]
    if hook["recomputed_target_max_error_m"] is not None:
        checks["bond_targets_and_stiffness_match"] = (
            hook["recomputed_target_max_error_m"] <= 1e-8
            and hook["recomputed_stiffness_max_error_N_per_m"] <= 1e-8
        )
    surface = None
    if not quick:
        surface = geometry(b, c, x, y, t, columns, jobs, info["exactly_fixed"])
        checks["surface_and_gap"] = surface["passed"]
    with (out / "frames.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
    summary = {
        "status": ("passed" if not quick else "partial") if all(checks.values()) else "failed",
        "quick": quick,
        "checks": checks,
        "archive_sha256": sha(archive),
        "source_sha256": sources,
        "frames": len(t),
        "start_s": t[0],
        "end_s": t[-1],
        "phase_starts_s": [(phase[i], float(t[i])) for i in stage_ids],
        "bear": info,
        "pads": pads,
        "cloth": cloth,
        "minimum_clearance_above_table_mm": columns["cloth_min_height_mm"].min(),
        "sleeves": {
            side: {
                k: v
                for k, v in s.items()
                if k not in ("moving_aperture_sweep", "initial_arm_centerline_m", "intervals")
            }
            for side, s in arm["sides"].items()
        },
        "both_sustained_from_s": onset,
        "wrap": wrapped,
        "release": release,
        "velcro": {k: v for k, v in hook.items() if k not in ("grid", "model")},
        "geometry": surface,
    }
    dump(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=ROOT / "runs/rigid")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--quick", action="store_true", help="Skip CGAL and the C++ gap kernel")
    args = ap.parse_args()
    result = audit(args.run, args.output or args.run / "audit", args.jobs, args.quick)
    print(
        result["status"],
        result["frames"],
        "frames",
        "failed checks",
        [name for name, ok in result["checks"].items() if not ok],
    )
    print(
        "Both sleeves sustained from",
        result["both_sustained_from_s"],
        "s. Wrap sustained from",
        result["wrap"]["sustained_majority_s"],
        "s. Final bonds",
        result["velcro"]["final_logged"],
    )
    if result["geometry"]:
        print("Minimum gap", result["geometry"]["minimum_gap_mm"], "mm")
    raise SystemExit(int(result["status"] == "failed"))
