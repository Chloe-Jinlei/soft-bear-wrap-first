#!/usr/bin/env python3
"""Independent inspection of an IPC clothing replay with two Panda grippers.

Use --quick while tuning. The quick path still computes exact box-to-cloth
distances and jaw loads. The full path additionally tests both visual robots,
the gripper-to-bear gaps, self intersections and the cloth-to-bear sweep.
"""

from __future__ import annotations

import argparse
import csv
import ctypes as ct
import itertools
import json
import multiprocessing as mp
import os
import subprocess
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import rigid_audit as base
from fem_ipc.check_pads import fk_pads
from fem_ipc.pads import pad_box

ROOT = Path(__file__).resolve().parent
XML = ROOT / "vendor/genesis-assets/xml/franka_emika_panda/panda.xml"
SIDES = ("left", "right")
CORNERS = np.array(list(itertools.product((-1, 1), repeat=3)))
BOX_FACES = np.array(
    [
        [a, b, c]
        for a, b, c, d in [
            (0, 1, 3, 2),
            (4, 5, 7, 6),
            (0, 4, 5, 1),
            (2, 6, 7, 3),
            (0, 4, 6, 2),
            (1, 5, 7, 3),
        ]
        for a, b, c in [(a, b, c), (a, c, d)]
    ],
    np.int32,
)

# Reuse one upstream triangle tree for all boxes in a frame. The box surfaces
# use actual affine transforms, retaining both strain and translation.
BOX_CPP = r"""
#include "surface_gap.cpp"
extern "C" void box_gaps(
    const double *points, int nv, const int *faces, int nf,
    const double *boxes, int nb, const int *box_faces, int nt, int jobs, double *out
){
#ifdef _OPENMP
    omp_set_num_threads(jobs);
#pragma omp parallel for schedule(dynamic,1)
#endif
    for (int t=0;t<nt;t++){
        int next=min(t+1,nt-1);
        Tree tree;
        tree.faces.reserve(nf);
        tree.nodes.reserve(nf*2);
        for(int i=0;i<nf;i++)
            tree.faces.emplace_back(points+t*nv*3,points+next*nv*3,faces+3*i);
        tree.order.resize(nf);
        std::iota(tree.order.begin(),tree.order.end(),0);
        tree.build(0,nf);
        for (int j=0;j<nb;j++){
            Result r;
            for (int f=0;f<12;f++){
                Face face(boxes+(t*nb+j)*24,boxes+(next*nb+j)*24,box_faces+3*f);
                tree.query(0,face,f,r,16);
            }
            double *row=out+(t*nb+j)*4;
            row[0]=r.nearest; row[1]=r.b; row[2]=r.status; row[3]=r.lower;
        }
    }
}
"""


def build(folder):
    src, lib = folder / "boxes.cpp", folder / "boxes.so"
    src.write_text(BOX_CPP)
    cmd = [
        os.environ.get("CXX", "c++"),
        "-std=c++17",
        "-O3",
        "-shared",
        "-fPIC",
        "-I",
        str(ROOT / "validation"),
        str(src),
        "-o",
        str(lib),
    ]
    if subprocess.run([*cmd, "-fopenmp"], capture_output=True, check=False).returncode:
        subprocess.run(cmd, check=True)
    fn = ct.CDLL(str(lib)).box_gaps
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    index = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    fn.argtypes = [real, ct.c_int, index, ct.c_int, real, ct.c_int, index, ct.c_int, ct.c_int, real]
    fn.restype = None
    return fn


def box_gaps(fn, xyz, faces, corners, jobs):
    rows = np.empty((*corners.shape[:2], 4))
    fn(
        np.ascontiguousarray(xyz, np.float64),
        xyz.shape[1],
        np.ascontiguousarray(faces, np.int32),
        len(faces),
        np.ascontiguousarray(corners, np.float64),
        corners.shape[1],
        BOX_FACES,
        len(xyz),
        jobs,
        rows,
    )
    rows[:-1, :, 2][rows[1:, :, 0] <= 1e-10] = 2
    return rows


def self_test(fn):
    # One grazing plane, one crossing, one strictly positive gap.
    plane = np.array([[-5.0, -5, 0.0], [5.0, -5, 0.0], [0.0, 5.0, 0.0]])
    corners = CORNERS[None, None] + np.array([[0, 0, 1.0], [0, 0, 0.0], [0, 0, 1.25]])[:, None, :]
    answer = box_gaps(fn, plane[None], [[0, 1, 2]], corners, 1)
    np.testing.assert_allclose(answer[0, :, 0], [0.0, 0.0, 0.25], atol=1e-12)
    seq = np.stack([CORNERS + [0, 0, 2], CORNERS - [0, 0, 2]])[:, None]
    assert box_gaps(fn, np.stack([plane] * 2), [[0, 1, 2]], seq, 1)[0, 0, 2] == 2


def robots(motion, b, c, cfg, columns, jobs, quick):
    import mujoco as mj
    from scipy.spatial.transform import Rotation

    from fem_ipc.fingers import adjust
    from validation import check_robot as visual

    model = mj.MjModel.from_xml_path(str(XML))
    t = motion["time"]
    info = {}
    for side in SIDES:
        q = motion[side + "_qpos"]
        lo, hi = model.jnt_range.T
        excess = np.maximum(np.maximum(lo - q, q - hi), 0)
        columns[side + "_jaw_opening_mm"] = q[:, 7:].sum(1) * 1000
        columns[side + "_max_joint_speed_rad_s"] = np.r_[
            0, np.abs(np.diff(q[:, :7], axis=0) / np.diff(t)[:, None]).max(1)
        ]
        info[side] = {
            "maximum_joint_range_violation_rad": float(excess[:, :7].max()),
            "maximum_finger_range_violation_mm": float(excess[:, 7:].max() * 1e3),
            "joint_span_rad": np.ptp(q[:, :7], axis=0).tolist(),
            "max_joint_speed_rad_s": float(columns[side + "_max_joint_speed_rad_s"].max()),
            "jaw_opening_range_mm": [
                float(f(columns[side + "_jaw_opening_mm"])) for f in (np.min, np.max)
            ],
        }
    result = {"joints": info, "visual_shells": None}
    if quick:
        return result
    # validation.check_robot.frame uses these fields in its forked workers.
    visual.model = model
    visual.state = mj.MjData(model)
    visual.adjust = adjust
    visual.parts = list(visual.visual_meshes(model))
    visual.bases = {
        s: (
            np.array(cfg["robots"][s + "_base"]),
            Rotation.from_euler("z", cfg["robots"][s + "_yaw"]).as_matrix(),
        )
        for s in SIDES
    }
    visual.skin = np.asarray
    visual.bfaces = b["surface_point_indices"][b["surface_faces"]].astype(np.int64)
    visual.cloth = c["faces"].astype(np.int64)
    visual.data = {
        "bear_positions": motion["bear"],
        "cloth_positions": motion["cloth"],
        "time_s": t,
        "phase": motion["phase"],
        "left_qpos": motion["left_qpos"],
        "right_qpos": motion["right_qpos"],
    }
    with mp.get_context("fork").Pool(jobs) as pool:
        events = [
            event
            for group in pool.imap(visual.frame, range(len(t)), chunksize=10)
            for event in group
        ]
    for target in ("cloth", "bear"):
        count = np.zeros(len(t), int)
        for event in events:
            if event["target"] == target:
                count[event["frame"]] += len(event["face_pairs"])
        columns["robot_" + target + "_pairs"] = count
    result["visual_shells"] = {
        "method": "validation/check_robot.py, MuJoCo visual group 2 including the fixed adaptation from fem_ipc/fingers.py, against cloth and bear surfaces. Triangle intersections by CGAL at recorded states. Excludes robot self-collision and swept visual meshes.",
        "meshes_per_arm": len(visual.parts),
        "triangles_per_arm": sum(len(v[5]) for v in visual.parts),
        "intersecting_frames": len({e["frame"] for e in events}),
        "events": events,
        "finger_sha256": base.sha(ROOT / "fem_ipc/fingers.py"),
        "xml_sha256": base.sha(XML),
    }
    return result


def boxes(motion, cfg):
    t, pads = motion["time"], motion["pads"]
    root = ET.parse(XML).getroot()
    offset, half = pad_box(root, cfg["ipc"])
    if "pad_half" in motion:
        if motion["pad_half"].shape != (3,) or not np.allclose(
            motion["pad_half"], half, rtol=0, atol=1e-8
        ):
            raise ValueError(
                "Recorded pad dimensions disagree with the configured fingertip geometry"
            )
        half = motion["pad_half"]
    halves = np.tile(half, (4, 1))
    nominal = []
    for s in SIDES:
        for _, center, _ in fk_pads(root, cfg["robots"], s, motion[s + "_qpos"], offset):
            nominal.append(center)
    nominal = np.stack(nominal, axis=1)
    drift = pads[:, :, :3, 3] - nominal
    load = drift * cfg["ipc"]["pad_stiffness"]
    pairs = [("left", 0, 1), ("right", 2, 3)]
    source = "k times (observed pad center minus robot FK target)"
    extra = "none"
    if "link_wrenches" in motion:
        load = motion["link_wrenches"][:, [1, 2, 4, 5], 0, :]
        source = "recorded finger reactions, link_wrenches indices 1, 2, 4, 5"
    if "pad_force" in motion:
        load = motion["pad_force"]
        source = "pad_force from replay"
    if "boxes" in motion and motion["boxes"].shape[1]:
        add = motion["boxes"]
        n = add.shape[1]
        h = motion["box_half"]
        if h.shape != (n, 3) or (h <= 0).any():
            raise ValueError("Invalid fixture half dimensions")
        halves = np.concatenate((halves, h))
        poses = np.concatenate((pads, add), axis=1)
        if "box_force" in motion:
            more = motion["box_force"]
            extra = "box_force from replay"
        elif {"box_target", "box_k"} <= motion.keys():
            K = np.broadcast_to(motion["box_k"], (len(t), n))
            more = K[:, :, None] * (add[:, :, :3, 3] - motion["box_target"][:, :, :3, 3])
            extra = "k times (observed fixture center minus commanded target)"
        else:
            more = np.full((len(t), n, 3), np.nan)
            extra = "unavailable"
        load = np.concatenate((load, more), axis=1)
        if "box_pairs" in motion:
            indices = motion["box_pairs"].astype(int)
            sides = motion["box_sides"].astype(str)
            if len(indices) != len(sides) or indices.min() < 0 or indices.max() >= n:
                raise ValueError("Invalid fixture pair definitions")
            for s, (i, j) in zip(sides, indices, strict=True):
                if s not in SIDES:
                    raise ValueError(f"Unknown fixture side {s}")
                pairs.append((str(s), int(i + 4), int(j + 4)))
    else:
        poses = pads
    if poses.shape[2:] != (4, 4) or np.linalg.det(poses[:, :, :3, :3]).min() <= 0:
        raise ValueError("Nonpositive affine transform determinant")
    vertices = poses[:, :, None, :3, 3] + (halves[:, None, :] * CORNERS) @ poses[
        :, :, :3, :3
    ].swapaxes(-2, -1)
    metadata = {
        "box_order": "0..3 are the two original pads per robot. Fixture indices start at 4.",
        "pad_force_source": source,
        "fixture_force_source": extra,
        "pad_max_center_error_mm": (np.linalg.norm(drift, axis=-1).max(0) * 1e3).tolist(),
        "pad_fk_residual_after_compliance_mm": (
            np.linalg.norm(drift - load[:, :4] / cfg["ipc"]["pad_stiffness"], axis=-1).max(0) * 1e3
        ).tolist(),
        "box_half_mm": (halves * 1e3).tolist(),
        "max_affine_determinant_error": float(np.abs(np.linalg.det(poses[:, :, :3, :3]) - 1).max()),
    }
    return poses, vertices, pairs, load, metadata


def intervals(t, valid):
    edge = np.diff(np.r_[0, valid, 0].astype(int))
    return [
        [float(t[i]), float(t[j - 1])]
        for i, j in zip(np.flatnonzero(edge > 0), np.flatnonzero(edge < 0), strict=True)
    ]


def contacts(motion, b, c, cfg, columns, checks, jobs, quick):
    poses, vertices, pairs, force, details = boxes(motion, cfg)
    t, phase, active = motion["time"], motion["phase"], motion["bonds"]
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(Path(tmp))
        self_test(fn)
        cg = box_gaps(fn, motion["cloth"], c["faces"], vertices, jobs)
        targets = {"cloth": cg}
        if not quick:
            targets["bear"] = box_gaps(
                fn, motion["bear"], b["surface_point_indices"][b["surface_faces"]], vertices, jobs
            )
    details["surfaces"] = {}
    checks["pads_follow_robot_fk"] = max(details["pad_max_center_error_mm"]) < 5.0
    for name, rows in targets.items():
        data = {
            "minimum_mm_by_box": (rows[:, :, 0].min(0) * 1e3).tolist(),
            "intersection_frames_and_boxes": np.argwhere(rows[:, :, 0] <= 1.0e-10).tolist(),
            "interval_contacts_and_boxes": np.argwhere(rows[:-1, :, 2] == 2).tolist(),
            "unresolved_intervals_and_boxes": np.argwhere(rows[:-1, :, 2] == 1).tolist(),
        }
        details["surfaces"][name] = data
        checks["box_" + name + "_separated"] = bool(
            (rows[:, :, 0].min() > 1e-10) and (rows[:-1, :, 2] == 0).all()
        )
        for i in range(rows.shape[1]):
            columns[f"box_{i}_{name}_gap_mm"] = rows[:, i, 0] * 1e3
            columns[f"box_{i}_{name}_face"] = rows[:, i, 1].astype(int)
            columns[f"box_{i}_{name}_sweep"] = np.r_[rows[:-1, i, 2].astype(int), -1]
    gate = cfg["ipc"]["contact_distance"] + 0.5 * cfg["ipc"]["full_thickness"]
    threshold = 0.08
    mu = cfg["ipc"]["mu_finger"]
    details.update(
        method="Triangle distance from the recorded box surfaces to the cloth midsurface and bear boundary. Interval sweeps use linear vertex paths, as in validation/surface_gap.cpp. Sweep codes 0 clear, 1 unresolved, 2 contact, -1 no following interval.",
        grip_method="A loaded pinch requires opposite jaws both within the cloth IPC range and positive outward normal loads of at least 0.08 N, following fem_ipc/friction.py. The grip record separately tests contact, load, elevation and release. Wrenches include the compliant target response and inertia. They are not direct measurements of local friction stress.",
        contact_range_mm=gate * 1e3,
        minimum_outward_load_N=threshold,
        fk_method="Compare pad centers to independent Panda FK using logged base poses, joint positions and pad offset. Report the raw discrepancy and the residual after accounting for the load divided by pad stiffness. The raw discrepancy check uses 5 mm as a gross mismatch diagnostic.",
        mu_finger=mu,
        box_min_height_above_table_mm=float(
            (vertices[:, :, :, 2].min() - cfg["table"]["height"]) * 1e3
        ),
        pairs=[],
        sides={},
    )
    if {"applied_wrenches", "link_wrenches"} <= motion.keys():
        residual = motion["applied_wrenches"][1:] - motion["link_wrenches"][:-1]
        details["lagged_feedback_max_error_N"] = float(
            np.linalg.norm(residual[:, :, 0], axis=2).max()
        )
        details["lagged_feedback_max_error_Nm"] = float(
            np.linalg.norm(residual[:, :, 1], axis=2).max()
        )
        checks["lagged_feedback_consistent"] = bool(
            np.allclose(
                motion["applied_wrenches"][1:], motion["link_wrenches"][:-1], rtol=1e-5, atol=1e-6
            )
        )
    near = cg[:, :, 0] <= gate + 1e-8
    hold = {side: np.zeros(len(t), bool) for side in SIDES}
    for side, i, j in pairs:
        jaw = [i, j]
        centers = poses[:, jaw, :3, 3]
        if j < 4:
            # The finger's +Y axis is outward for both original Panda fingers.
            normal = np.linalg.inv(poses[:, jaw, :3, :3])[:, :, 1, :]
        else:
            normal = centers - centers[:, ::-1]
        normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1.0e-15)
        F = force[:, jaw]
        N = (normal * F).sum(2)
        tangential = np.linalg.norm(F - normal * N[:, :, None], axis=2)
        calibrated = np.isfinite(F).all()
        contact = near[:, jaw].all(1)
        loaded = contact & (N.min(1) >= threshold)
        hold[side] |= loaded
        for k, idx in enumerate(jaw):
            if calibrated:
                columns[f"box_{idx}_outward_N"] = N[:, k]
                columns[f"box_{idx}_tangential_N"] = tangential[:, k]
        material = c["points"][c["faces"][cg[:, jaw, 1].astype(int)]].mean(2)
        separation = np.linalg.norm(material[:, 0] - material[:, 1], axis=-1)
        label = f"{side}_{i}_{j}"
        columns[label + "_contact"] = contact
        columns[label + "_loaded"] = loaded
        columns[label + "_material_separation_mm"] = separation * 1e3
        details["pairs"].append(
            {
                "side": side,
                "boxes": jaw,
                "force_available": bool(calibrated),
                "both_in_contact_intervals_s": intervals(t, contact),
                "loaded_intervals_s": intervals(t, loaded),
                "loaded_states": int(loaded.sum()),
                "min_outward_force_while_loaded_N": float(N[loaded].min())
                if loaded.any()
                else None,
                "median_outward_force_while_loaded_N": float(np.median(N[loaded]))
                if loaded.any()
                else None,
                "max_minimum_outward_force_during_contact_N": float(N[contact].min(1).max())
                if calibrated and contact.any()
                else None,
                "peak_loaded_tangential_force_N": float(tangential[loaded].max())
                if loaded.any()
                else None,
                "median_loaded_closest_material_face_centroid_separation_mm": float(
                    np.median(separation[loaded]) * 1e3
                )
                if loaded.any()
                else None,
            }
        )
    for side, valid in hold.items():
        columns[side + "_loaded_pinch"] = valid
        details["sides"][side] = {
            "loaded_intervals_s": intervals(t, valid),
            "phase_counts": {
                stage: [int((valid & (phase == stage)).sum()), int((phase == stage).sum())]
                for stage in dict.fromkeys(phase)
            },
        }
    both = hold["left"] & hold["right"]
    columns["both_loaded_pinches"] = both
    released = base.sustained(t, ~near.any(1))
    tail = (t >= released) if released is not None else np.zeros(len(t), bool)
    lifted = columns["cloth_min_height_mm"] > columns["cloth_min_height_mm"][0] + 10
    intended = np.isin(phase, ["lift", "align", "thread", "wrap", "press"])
    gaps = intervals(t, intended & ~both)
    # The upstream friction monitor flags a 100 ms loss of load. This check
    # ends with the first recorded bond, since release may start thereafter.
    transport = intended & (np.cumsum(active > 0) == 0)
    loss = intervals(t, transport & ~both)
    longest = max((j - i + np.median(np.diff(t)) for i, j in loss), default=0.0)
    details["longest_unloaded_gap_before_bond_s"] = float(longest)
    checks["sustained_grip_until_first_bond"] = bool(transport.any() and longest < 0.1 - 1e-8)
    details["both_loaded_intervals_s"] = intervals(t, both)
    details["missing_simultaneous_load_during_transport_s"] = gaps
    details["peak_lowest_cloth_height_while_both_loaded_mm"] = (
        float(columns["cloth_min_height_mm"][both].max()) if both.any() else None
    )
    checks["loaded_frictional_lift"] = bool(mu > 0 and (both & lifted & (phase == "lift")).any())
    checks["loaded_while_threading"] = bool((both & (phase == "thread")).any())
    checks["loaded_while_wrapping"] = bool((both & (phase == "wrap")).any())
    checks["held_after_gripper_release"] = bool(
        tail.sum() > 1 and active[tail].min() > 0 and (~tail & near.any(1)).any()
    )
    release = {
        "sustained_no_contact_s": released,
        "free_observation_s": float(t[-1] - released) if released is not None else None,
        "minimum_bonds_after_release": int(active[tail].min()) if tail.any() else None,
        "final_minimum_cloth_to_box_gap_mm": float(cg[-1, :, 0].min() * 1e3),
    }
    return details, release


def audit(run, out, jobs=6, quick=False):
    out.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads((ROOT / "config.toml").read_text())
    cfg.update(tomllib.loads((ROOT / "configs/fem_ipc.toml").read_text()))
    b, c = [base.read_npz(ROOT / f"assets/{name}.npz") for name in ("bear", "cotton")]
    archive = run / "replay-frames.npz"
    keys = (
        "time",
        "phase",
        "cloth",
        "bear",
        "bonds",
        "bond_mask",
        "guide_k",
        "bond_k",
        "bond_target",
        "left_qpos",
        "right_qpos",
        "pads",
        "pad_half",
        "link_wrenches",
        "applied_wrenches",
        "pad_force",
        "boxes",
        "box_half",
        "box_target",
        "box_force",
        "box_k",
        "box_pairs",
        "box_sides",
    )
    with np.load(archive, allow_pickle=False) as file:
        motion = {key: file[key] for key in keys if key in file}
    t, phase, active = motion["time"].astype(float), motion["phase"].astype(str), motion["bonds"]
    x, y = motion["bear"].astype(float, copy=False), motion["cloth"].astype(float, copy=False)
    n = len(t)
    if (
        n < 2
        or phase.shape != t.shape
        or active.shape != t.shape
        or x.shape != (n, len(b["points"]), 3)
        or y.shape != (n, len(c["points"]), 3)
        or motion["pads"].shape != (n, 4, 4, 4)
        or any(motion[s + "_qpos"].shape != (n, 9) for s in SIDES)
        or not all(np.isfinite(v).all() for v in motion.values() if v.dtype.kind in "fiu")
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid frame metadata, geometry, timestamps or numeric values")
    sources = {name: base.sha(ROOT / name) for name in base.UPSTREAM}
    columns = {"frame": np.arange(n), "time_s": t, "phase": phase, "active_bonds": active}
    checks = {
        "upstream_inputs_match": sources == base.UPSTREAM,
        "sampling_100hz": np.allclose(np.diff(t), 0.01, rtol=0, atol=2e-6),
        "no_direct_cloth_guidance": bool("guide_k" in motion and not np.any(motion["guide_k"])),
    }
    report = json.loads((run / "report.json").read_text()) if (run / "report.json").exists() else {}
    logged = report.get("config", {})
    if logged:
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
                "mu_finger",
                "bond_stiffness",
            )
        )
        if "robots" in logged:
            cfg["robots"] = logged["robots"]
    for key in ("pad_inset", "pad_extension", "pad_stiffness"):
        if key in logged.get("ipc", {}):
            cfg["ipc"][key] = logged["ipc"][key]
    if "pad_half" in motion:
        h = motion["pad_half"]
        _, nominal = pad_box(ET.parse(XML), {})
        for key, j in (("pad_inset", 1), ("pad_extension", 2)):
            cfg["ipc"].setdefault(key, max(0.0, float(2 * (h[j] - nominal[j]))))
    body = base.rigid(b, x, columns)
    checks["bear_exactly_fixed"] = body["exactly_fixed"]
    checks["positive_initial_tetrahedra"] = body["initial_inverted_or_collapsed"] == 0
    for obj, pos in (("bear", x), ("cloth", y)):
        z = (pos[:, :, 2].min(1) - cfg["table"]["height"]) * 1e3
        checks[obj + "_above_table"] = bool(z.min() >= 0)
        columns[obj + "_min_height_mm"] = z
    cloth = base.cloth_health(c, y, t, cfg, columns)
    arm = base.check_arms(b, c, x, y, t, columns)
    base.dump(out / "sleeves.json", arm)
    both = np.array(columns["left_fully_out"]) & np.array(columns["right_fully_out"])
    onset = base.sustained(t, both)
    wrapped = base.torso(c, y, t, cfg, columns)
    hook = base.fastener(c, y, t, active, cfg, columns, motion)
    base.dump(out / "velcro.json", hook)
    wrap_s = base.first(t, phase == "wrap")
    activation = hook["first_recomputed_activation_s"]
    wrap_done = wrapped["sustained_majority_s"]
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
    robot = robots(motion, b, c, cfg, columns, jobs, quick)
    base.dump(out / "robots.json", robot)
    tools, release = contacts(motion, b, c, cfg, columns, checks, jobs, quick)
    base.dump(out / "grippers.json", tools)
    geometry = None
    if not quick:
        checks["robot_visual_shells_clear"] = robot["visual_shells"]["intersecting_frames"] == 0
        geometry = base.geometry(b, c, x, y, t, columns, jobs, body["exactly_fixed"])
        checks["surface_and_gap"] = geometry["passed"]
    with (out / "frames.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
    summary = {
        "status": ("passed" if not quick else "partial") if all(checks.values()) else "failed",
        "quick": quick,
        "checks": checks,
        "archive_sha256": base.sha(archive),
        "source_sha256": sources,
        "frames": n,
        "start_s": t[0],
        "end_s": t[-1],
        "phase_starts_s": [
            (phase[i], float(t[i])) for i in np.r_[0, np.flatnonzero(phase[1:] != phase[:-1]) + 1]
        ],
        "bear": body,
        "cloth": cloth,
        "minimum_clearance_above_table_mm": columns["cloth_min_height_mm"].min(),
        "sleeves": {
            s: {
                k: v
                for k, v in info.items()
                if k not in ("moving_aperture_sweep", "initial_arm_centerline_m", "intervals")
            }
            for s, info in arm["sides"].items()
        },
        "both_sustained_from_s": onset,
        "wrap": wrapped,
        "release": release,
        "velcro": {k: v for k, v in hook.items() if k not in ("grid", "model")},
        "geometry": geometry,
        "joints": robot["joints"],
        "robot_intersection_frames": None
        if quick
        else robot["visual_shells"]["intersecting_frames"],
        "both_loaded_intervals_s": tools["both_loaded_intervals_s"],
        "phase_grip_counts": {s: v["phase_counts"] for s, v in tools["sides"].items()},
    }
    base.dump(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=ROOT / "runs/panda")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    result = audit(args.run, args.output or args.run / "audit", args.jobs, args.quick)
    print(
        result["status"],
        result["frames"],
        "frames. Failed checks:",
        [k for k, v in result["checks"].items() if not v],
    )
    print("Both loaded:", result["both_loaded_intervals_s"][:20])
    print(
        "Sleeves:",
        result["both_sustained_from_s"],
        "wrap:",
        result["wrap"]["sustained_majority_s"],
        "bonds:",
        result["velcro"]["final_logged"],
        "release:",
        result["release"]["sustained_no_contact_s"],
    )
    raise SystemExit(int(result["status"] == "failed"))
