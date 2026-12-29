#!/usr/bin/env python3
"""Read-only physical and ordering checks for the soft, wrap-first Panda case.

    python soft_audit.py --run runs/soft --jobs 6
    python soft_audit.py --run runs/soft --quick

Quick mode still checks both pad surfaces, loads, opening geometry and the
contact-based fastener reconstruction. It omits CGAL body, garment and robot
mesh checks and the continuous piecewise-linear garment-to-body gap test.
"""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

import panda_audit as tool
import rigid_audit as geom
from soft_measure import pickup, registration, write_table

ROOT = Path(__file__).resolve().parent
SIDES = ("left", "right")
COUNTS = (
    "bear_fixed_count",
    "bear_aimed_count",
    "cloth_fixed_count",
    "cloth_aimed_count",
    "rim_aimed_count",
    "bindings_count",
)
KEYS = (
    "time",
    "phase",
    "cloth",
    "bear",
    "bonds",
    "bond_mask",
    "bond_k",
    "bond_target",
    "left_qpos",
    "right_qpos",
    "pads",
    "pad_half",
    "link_wrenches",
    "applied_wrenches",
    *COUNTS,
)


def read_motion(path, b, c):
    with np.load(path, allow_pickle=False) as f:
        motion = {k: f[k] for k in KEYS}
    motion["phase"] = motion["phase"].astype(str)
    t = motion["time"]
    n = len(t)
    if n < 2 or (np.diff(t) <= 0).any():
        raise ValueError("Invalid time array")
    shapes = {
        "time": (n,),
        "phase": (n,),
        "bonds": (n,),
        "cloth": (n, *c["points"].shape),
        "bear": (n, *b["points"].shape),
        "pads": (n, 4, 4, 4),
        "pad_half": (3,),
        "bond_k": (n, len(c["points"])),
        "bond_mask": (n, len(c["points"])),
        "bond_target": (n, *c["points"].shape),
        "left_qpos": (n, 9),
        "right_qpos": (n, 9),
        "link_wrenches": (n, 6, 2, 3),
        "applied_wrenches": (n, 6, 2, 3),
        **{key: (n,) for key in COUNTS},
    }
    for key, shape in shapes.items():
        arr = motion[key]
        if arr.shape != shape or (key != "phase" and not np.isfinite(arr).all()):
            raise ValueError(
                f"Invalid replay array {key} (expected {shape}, got {arr.shape})"
            )
    return motion


def six_volumes(x, cells):
    a, b, c = [x[..., cells[:, i], :] - x[..., cells[:, 0], :] for i in (1, 2, 3)]
    return np.einsum("...i,...i->...", np.cross(a, b), c)


def soft_body(b, motion, cfg, columns, checks):
    x, t = motion["bear"], motion["time"]
    p, tet = b["points"], b["tetra"]
    rest = six_volumes(p, tet)
    if (rest <= 0).any():
        raise ValueError("Nonpositive tetrahedron in reference asset")
    center = np.r_[
        cfg["bear"]["position_xy"],
        cfg["table"]["height"] + cfg["bear"]["base_clearance"],
    ]
    start_error = np.linalg.norm(x[0] - p - center, axis=1) * 1e3
    fixed = p[:, 2] <= p[:, 2].min() + 0.018
    drift = np.linalg.norm(x[:, fixed] - x[0, fixed], axis=2).max(1) * 1e3
    columns["bear_base_drift_mm"] = drift
    jmin, jmax, bad, total, ids, free = (np.empty(len(t)) for _ in range(6))
    for i in range(0, len(t), 32):
        batch = slice(i, i + 32)
        v = six_volumes(x[batch], tet)
        j = v / rest
        jmin[batch], jmax[batch], bad[batch] = j.min(1), j.max(1), (j <= 0).sum(1)
        ids[batch] = j.argmin(1)
        total[batch] = v.sum(1) / rest.sum()
        free[batch] = (
            np.linalg.norm(x[batch, ~fixed] - x[0, ~fixed], axis=2).max(1) * 1e3
        )
    columns.update(
        min_J=jmin,
        max_J=jmax,
        nonpositive_tets=bad.astype(int),
        bear_volume_ratio=total,
        bear_max_free_displacement_mm=free,
    )
    k = int(jmin.argmin())
    checks.update(
        original_hanging_pose=start_error.max() < 1e-6,
        fixed_base_18mm=drift.max() == 0
        and np.all(motion["bear_fixed_count"] == fixed.sum()),
        soft_body_deformed=free.max() > 1e-6 and np.max(np.abs(jmin - 1)) > 1e-8,
        no_inverted_or_collapsed_tetrahedra=not bad.any(),
    )
    return {
        "reference": "Original hanging-arm asset in the configured world pose. J is the current signed tetrahedral volume divided by the signed original volume.",
        "nodes": len(p),
        "tetrahedra": len(tet),
        "fixed_band_mm": 18,
        "expected_fixed_nodes": int(fixed.sum()),
        "free_nodes": int((~fixed).sum()),
        "fixed_ids": np.flatnonzero(fixed).tolist(),
        "initial_shape_error_mm": start_error.max(),
        "fixed_node_max_drift_mm": drift.max(),
        "max_free_displacement_mm": free.max(),
        "rest_volume_m3": rest.sum() / 6,
        "min_J": jmin[k],
        "min_J_time_s": t[k],
        "min_J_tet": int(ids[k]),
        "max_J": jmax.max(),
        "volume_ratio_range": [total.min(), total.max()],
        "inverted_or_collapsed_frames": int(np.count_nonzero(bad)),
    }


def constraints(motion, c, cfg, columns, checks):
    for name in COUNTS:
        columns[name] = motion[name]
    (left, right), _ = geom.strip_grid(c["points"], c["faces"], cfg["velcro"])
    other = np.ones(len(c["points"]), bool)
    other[np.r_[left.ravel(), right.ravel()]] = False
    k = motion["bond_k"]
    counts = np.count_nonzero(k, axis=1)
    checks.update(
        no_gripper_bindings=not motion["bindings_count"].any(),
        no_bear_position_drives=not motion["bear_aimed_count"].any(),
        no_cloth_fixed_nodes=not motion["cloth_fixed_count"].any(),
        no_rim_position_drives=not motion["rim_aimed_count"].any(),
        only_fastener_targets=np.array_equal(counts, motion["cloth_aimed_count"])
        and not np.any(k[:, other])
        and not np.any(motion["bond_target"][:, other])
        and not counts[0]
        and not motion["bond_target"][0].any(),
    )
    return {
        "source": "Logged counts of is_fixed and is_constrained in solver callbacks plus the number of gripper bindings. Stiffness, source masks and targets are independently reconstructed from the previous state.",
        "count_ranges": {
            k: [int(motion[k].min()), int(motion[k].max())] for k in COUNTS
        },
        "rim_nodes": sum(len(c[s + "_hole_indices"]) for s in SIDES),
        "max_targeted_nodes_outside_strips": int(
            np.count_nonzero(k[:, other], axis=1).max()
        ),
    }


def same_side_phase(phase, stage, side):
    return np.array(
        [
            s.startswith(stage)
            and (side in s or ("left" not in s and "right" not in s))
            for s in phase
        ]
    )


def paw_contact(motion, b, c, cfg, columns, checks, arm, wrapped):
    """Localize the loaded fingers to paw triangles on the moving FEM surface."""
    x, y, t, phase = map(motion.get, ("bear", "cloth", "time", "phase"))
    surface = b["surface_point_indices"][b["surface_faces"]]
    gate = cfg["ipc"]["contact_distance"] * 1e3
    outcomes = {}
    wrap = wrapped["first_majority_s"]
    held = columns["torso_rows_wrapped"] > wrapped["rows"] / 2
    for j, (side, sign) in enumerate(zip(SIDES, (-1, 1), strict=True)):
        pads = (2 * j, 2 * j + 1)
        paw = b[side + "_paw_indices"]
        palm_center = x[:, paw].mean(1)
        rim_center = y[:, c[side + "_hole_indices"]].mean(1)
        patch = np.isin(surface, paw).any(1)
        loaded = np.ones(len(t), bool)
        pinch = np.ones(len(t), bool)
        pad_zones = []
        for i in pads:
            ids = columns[f"box_{i}_bear_face"]
            if ids.min() < 0 or ids.max() >= len(surface):
                raise ValueError("Bad nearest bear face")
            gap = columns[f"box_{i}_bear_gap_mm"]
            touch = (gap <= gate + 1e-5) & (gap > 1e-7)
            load = columns[f"box_{i}_outward_N"] >= 0.08
            columns[f"box_{i}_paw_contact"] = touch & patch[ids]
            loaded &= touch & load
            pinch &= touch & load & patch[ids]
            pad_zones.append(geom.first(t, touch & patch[ids]))
        columns[side + "_bear_pinch"] = loaded
        columns[side + "_paw_pinch"] = pinch
        columns[side + "_paw_to_rim_center_mm"] = 1e3 * np.linalg.norm(
            palm_center - rim_center, axis=1
        )
        for n, axis in enumerate("xyz"):
            columns[side + "_paw_" + axis + "_mm"] = palm_center[:, n] * 1e3
            columns[side + "_rim_" + axis + "_mm"] = rim_center[:, n] * 1e3
        pull = same_side_phase(phase, "pull", side)
        mask = pull & pinch
        spans = tool.intervals(t, mask)
        runs = []
        for start, stop in spans:
            i, jj = np.searchsorted(t, [start, stop])
            dx = palm_center[i : jj + 1] - palm_center[i]
            runs.append(
                {
                    "start_s": start,
                    "end_s": stop,
                    "states": int(jj - i + 1),
                    "duration_s": stop - start,
                    "peak_outward_x_mm": float((sign * dx[:, 0]).max() * 1e3),
                    "peak_displacement_mm": float(
                        np.linalg.norm(dx, axis=1).max() * 1e3
                    ),
                    "min_jaw_force_N": float(
                        min(
                            columns[f"box_{i}_outward_N"][
                                int(np.searchsorted(t, start)) : jj + 1
                            ].min()
                            for i in pads
                        )
                    ),
                }
            )
        grip = geom.first(t, pinch)
        pull_start = geom.first(t, pull)
        fully = geom.first(t, np.asarray(columns[side + "_fully_out"]))
        history = arm["sides"][side]["moving_aperture_sweep"]
        paw_cross = [
            v["interpolated_s"]
            for v in history["paw_point_last_events"].values()
            if v and v["outward"]
        ]
        # A paw can graze the aperture while the body is being wrapped. Keep
        # point crossings distinct from the first *complete* passage.
        checks[side + "_grip_after_wrap"] = (
            grip is not None
            and wrap is not None
            and grip > wrap
            and bool(held[np.searchsorted(t, grip)])
        )
        checks[side + "_pull_after_wrap"] = (
            pull_start is not None
            and wrap is not None
            and pull_start > wrap
            and bool(held[np.searchsorted(t, pull_start)])
        )
        checks[side + "_complete_passage_after_wrap"] = (
            fully is not None and wrap is not None and fully > wrap
        )
        checks[side + "_loaded_paw_pull"] = any(
            r["duration_s"] >= 0.1 - 1e-8 and r["peak_outward_x_mm"] > 0 for r in runs
        )
        outcomes[side] = {
            "paw_samples": len(paw),
            "paw_patch_faces": int(patch.sum()),
            "first_pad_paw_contact_s": pad_zones,
            "first_loaded_paw_pinch_s": grip,
            "first_pull_command_s": pull_start,
            "first_fully_out_s": fully,
            "last_outward_crossings_after_grip": sum(v >= grip for v in paw_cross)
            if grip is not None
            else None,
            "total_last_outward_crossings": len(paw_cross),
            "loaded_bear_pinch_intervals_s": tool.intervals(t, loaded),
            "loaded_paw_pinch_intervals_s": tool.intervals(t, pinch),
            "loaded_paw_pull_states": int(mask.sum()),
            "pull_states": int(pull.sum()),
            "loaded_pull_segments": runs,
            "final_paw_loaded": bool(pinch[-1]),
            "final_sleeve_out": bool(columns[side + "_fully_out"][-1]),
        }
    return {
        "method": "Both opposite pads must be within the bear IPC distance of the surface with positive gap and outward load >=0.08 N each. For a paw pinch, each nearest triangle must touch a tagged paw node on the matching side. A loaded pull needs a continuous 100 ms span of this pinch with positive outward paw-centroid X travel during the pull command. The measured link reaction includes pad compliance and inertia.",
        "bear_gate_mm": gate,
        "sides": outcomes,
    }


def releases(motion, cfg, cols, paws, both):
    t = motion["time"]
    gate = cfg["ipc"]["contact_distance"] * 1e3
    cloth_gate = gate + cfg["ipc"]["full_thickness"] * 500
    bear_gaps = np.column_stack([cols[f"box_{i}_bear_gap_mm"] for i in range(4)])
    cloth_gaps = np.column_stack([cols[f"box_{i}_cloth_gap_mm"] for i in range(4)])
    clear = (bear_gaps.min(1) > gate + 1e-5) & (cloth_gaps.min(1) > cloth_gate + 1e-5)
    cols["all_pads_clear"] = clear
    start = geom.sustained(t, clear)
    no_contact = bool(start is not None and start > t[0] and start < t[-1])
    after = (t >= start) if no_contact else np.zeros(len(t), bool)
    return {
        "definition": "All four pads remain outside the IPC ranges of both the bear and garment for the final contiguous interval. A single clear endpoint has no measurable free interval.",
        "free_start_s": start if no_contact else None,
        "free_duration_s": float(t[-1] - start) if no_contact else 0.0,
        "free_states": int(after.sum()),
        "final_pads_clear": bool(clear[-1]),
        "final_pad_to_bear_distances_mm": bear_gaps[-1].tolist(),
        "final_pad_to_cloth_distances_mm": cloth_gaps[-1].tolist(),
        "both_out_through_free_interval": bool(no_contact and both[after].all()),
        "minimum_bonds_in_free_interval": int(motion["bonds"][after].min())
        if no_contact
        else None,
    }


def audit(run, out, jobs=6, quick=False):
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((run / "report.json").read_text())
    cfg = report["config"]
    ref = tomllib.loads((ROOT / "config.toml").read_text())
    ref.update(tomllib.loads((ROOT / "configs/fem_ipc.toml").read_text()))
    b, c = [geom.read_npz(ROOT / f"assets/{asset}.npz") for asset in ("bear", "cotton")]
    archive = run / "replay-frames.npz"
    m = read_motion(archive, b, c)
    x, y, t, phase, bonds = map(m.get, ("bear", "cloth", "time", "phase", "bonds"))
    start = np.r_[0, np.flatnonzero(phase[1:] != phase[:-1]) + 1]
    sources = {k: geom.sha(ROOT / k) for k in geom.UPSTREAM}
    extra = {
        k: geom.sha(ROOT / k)
        for k in (
            "fem_ipc/components.py",
            "fem_ipc/pads.py",
            "fem_ipc/fingers.py",
            "assets/metadata.json",
        )
    }
    columns = {
        "frame": np.arange(len(t)),
        "time_s": t,
        "phase": phase,
        "active_bonds": bonds,
    }
    checks = {
        "reference_inputs_unchanged": sources == geom.UPSTREAM,
        "sampling_100hz": t[0] == 0
        and np.allclose(np.diff(t), 0.01, rtol=0, atol=2e-6),
        "original_soft_bear_properties": cfg["bear"] == ref["bear"]
        and all(cfg["ipc"][k] == ref["ipc"][k] for k in ("bear_E", "bear_nu")),
        "original_garment_and_contact": all(
            cfg[k] == ref[k] for k in ("cloth", "velcro")
        )
        and all(
            cfg["ipc"][k] == ref["ipc"][k]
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
        ),
        "friction_grips_configured": all(
            cfg["ipc"][k] == "friction" for k in ("cloth_grip", "paw_grip")
        ),
    }
    for name, a in (("bear", x), ("cloth", y)):
        height = (a[:, :, 2].min(1) - cfg["table"]["height"]) * 1e3
        columns[name + "_min_height_mm"] = height
        checks[name + "_above_table"] = height.min() >= 0
    body = soft_body(b, m, cfg, columns, checks)
    health = geom.cloth_health(c, y, t, cfg, columns)
    limits = constraints(m, c, cfg, columns, checks)
    arm = geom.check_arms(b, c, x, y, t, columns)
    geom.dump(out / "sleeves.json", arm)
    both = np.array(columns["left_fully_out"]) & np.array(columns["right_fully_out"])
    columns["both_fully_out"] = both
    wrapped = geom.torso(c, y, t, cfg, columns)
    hook = geom.fastener(c, y, t, bonds, cfg, columns, m)
    geom.dump(out / "velcro.json", hook)
    wrapped_start = wrapped["first_majority_s"]
    adhesive_start = hook["first_recomputed_activation_s"]
    checks.update(
        initially_unthreaded=all(not columns[s + "_spatial_core"][0] for s in SIDES),
        geometric_wrap=wrapped_start is not None,
        geometric_wrap_final=wrapped["sustained_majority_s"] is not None,
        both_sleeves_out_during_replay=both.any(),
        all_paws_crossed_outwards=all(arm["sides"][s]["sweep_passed"] for s in SIDES),
        wrap_before_first_bond=wrapped_start is not None
        and adhesive_start is not None
        and wrapped_start < adhesive_start,
        bond_masks_and_counts_match=not hook["recomputed_count_mismatch_frames"]
        and not hook["recomputed_source_mask_mismatch_frames"],
        bond_targets_and_stiffness_match=hook["recomputed_target_max_error_m"] <= 1e-8
        and hook["recomputed_stiffness_max_error_N_per_m"] <= 1e-8,
        bonded_through_end=bonds[-1] > 0
        and hook["first_bonded_state_s"] == hook["sustained_bonded_s"],
    )
    robot = tool.robots(m, b, c, cfg, columns, jobs, quick)
    geom.dump(out / "robots.json", robot)
    # Both the quick and full paths compute all pad-to-cloth and pad-to-bear
    # distances. The parent project's thread phase referred to a fabric pinch.
    # Here the grippers have switched targets, so evaluate paw triangles below.
    jaw_checks = {}
    details, cloth_release = tool.contacts(
        m, b, c, cfg, columns, jaw_checks, jobs, False
    )
    for k in (
        "pads_follow_robot_fk",
        "lagged_feedback_consistent",
        "box_cloth_separated",
        "box_bear_separated",
        "loaded_frictional_lift",
        "loaded_while_wrapping",
        "sustained_grip_until_first_bond",
    ):
        checks[k] = jaw_checks[k]
    pickup_stats = pickup(m, columns, c["points"], cfg)
    checks.update(pickup_stats["checks"])
    lifted = pickup_stats["first_bimanual_lift_over_10mm_s"]
    checks["lift_before_wrap"] = (
        lifted is not None and wrapped_start is not None and lifted < wrapped_start
    )
    paws = paw_contact(m, b, c, cfg, columns, checks, arm, wrapped)
    release = releases(m, cfg, columns, paws, both)
    details.update(paws=paws, cloth_release=cloth_release, release=release)
    geom.dump(out / "grippers.json", details)
    geom.dump(out / "pickup.json", pickup_stats)
    align = registration(m, c, cfg, hook, start, out, release["free_start_s"])
    geom.dump(out / "registration.json", align)
    free = align["free_observation"]
    strict = {
        "both_sleeves_out_final": both[-1],
        "final_pads_clear_with_observation": release["free_states"] > 1,
        "both_out_through_free_interval": release["both_out_through_free_interval"],
        "final_68_bonds": align["final_68_source_nodes_all_bonded"],
        "final_68_pairs_in_tolerance": align[
            "final_68_corresponding_pairs_meet_geometry"
        ],
        "all_68_bonded_through_free_interval": free is not None
        and free["minimum_active_sites"] == 68,
        "all_68_pairs_in_tolerance_through_free_interval": free is not None
        and free["minimum_corresponding_pairs_in_tolerance"] == 68,
        "left_opening_fan_consistent": np.all(columns["left_fan_consistent"]),
        "right_opening_fan_consistent": np.all(columns["right_fan_consistent"]),
    }
    geometry = None
    if not quick:
        checks["robot_visual_shells_clear"] = (
            robot["visual_shells"]["intersecting_frames"] == 0
        )
        geometry = geom.geometry(b, c, x, y, t, columns, jobs, False)
        checks["surface_and_gap"] = geometry["passed"]
    write_table(out / "frames.csv", columns)
    failures = [k for k, v in checks.items() if not v]
    strict_fail = [k for k, v in strict.items() if not v]

    def status(failed):
        return "failed" if failed else ("partial" if quick else "passed")

    summary = {
        "status": status(failures + strict_fail),
        "quick": quick,
        "physical_status": status(failures),
        "checks": checks,
        "failed_checks": failures,
        "strict_checks": strict,
        "failed_strict_checks": strict_fail,
        "omitted_checks": ["robot_visual_shells_clear", "surface_and_gap"]
        if quick
        else [],
        "archive_sha256": geom.sha(archive),
        "source_sha256": {**sources, **extra},
        "frames": len(t),
        "start_s": t[0],
        "end_s": t[-1],
        "phase_starts_s": [[str(phase[i]), float(t[i])] for i in start],
        "bear": body,
        "cloth": health,
        "constraints": limits,
        "pickup": pickup_stats,
        "minimum_cloth_clearance_mm": columns["cloth_min_height_mm"].min(),
        "wrap": wrapped,
        "first_both_out_s": geom.first(t, both),
        "both_sustained_from_s": geom.sustained(t, both),
        "both_out_intervals_s": tool.intervals(t, both),
        "sleeves": {
            s: {
                k: v
                for k, v in info.items()
                if k
                not in (
                    "moving_aperture_sweep",
                    "initial_arm_centerline_m",
                    "intervals",
                )
            }
            for s, info in arm["sides"].items()
        },
        "inconsistent_rim_fan_frames": {
            s: int(np.count_nonzero(~np.asarray(columns[s + "_fan_consistent"])))
            for s in SIDES
        },
        "paw_grasps": paws,
        "release": release,
        "velcro": {k: v for k, v in hook.items() if k not in ("grid", "model")},
        "registration_final": align["final"],
        "registration_free": free,
        "geometry": geometry,
        "joints": robot["joints"],
        "robot_intersection_frames": None
        if quick
        else robot["visual_shells"]["intersecting_frames"],
        "pad_geometry": details["surfaces"],
        "both_loaded_intervals_s": details["both_loaded_intervals_s"],
    }
    geom.dump(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    out = args.output or args.run / ("audit-quick" if args.quick else "audit")
    s = audit(args.run, out, args.jobs, args.quick)
    print("Output", out, "states", s["frames"], "status", s["status"])
    print("Failed physical checks", s["failed_checks"])
    print("Failed strict checks", s["failed_strict_checks"])
    print(
        "Wrap",
        s["wrap"]["first_majority_s"],
        "both sleeves first",
        s["first_both_out_s"],
        "sustained",
        s["both_sustained_from_s"],
    )
    print(
        "First/final bonds",
        s["velcro"]["first_bonded_state_s"],
        s["velcro"]["final_logged"],
        "final aligned",
        s["registration_final"]["pair_geometry_count"],
    )
    for side, k in s["paw_grasps"]["sides"].items():
        print(
            side,
            "loaded paw intervals",
            k["loaded_paw_pinch_intervals_s"][:10],
            "loaded pull samples",
            k["loaded_paw_pull_states"],
            "/",
            k["pull_states"],
        )
    raise SystemExit(int(s["status"] == "failed"))
