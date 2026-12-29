#!/usr/bin/env python3
"""Inspect measured Genesis joint states using independent MuJoCo FK.

python panda_actual.py --run runs/panda

The ik.json design tolerances are included for comparison, even when the
measured controller trajectory fails to meet them. Only sampled states are
checked. Speeds are finite differences, not 1 ms peaks or hardware ratings.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

import robot_geometry as rg
from panda_ik import SIDES, PandaIK, rotvec


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def intervals(mask):
    """Zero-based inclusive intervals of samples meeting a condition."""
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return np.column_stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)]).tolist()


def check(run):
    src = run / "replay-frames.npz"
    meta = json.loads((run / "report.json").read_text())
    plan = json.loads((run / "ik.json").read_text())
    for key in ("left_base", "left_yaw", "right_base", "right_yaw"):
        if not np.allclose(meta["config"]["robots"][key], rg.CONFIG["robots"][key]):
            raise ValueError(f"Base parameter differs from the loaded FK model: {key}")
    table = meta["config"]["table"]
    if table["height"] != 0.74 or not np.allclose(table["size"], [1.55, 1.05, 0.07]):
        raise ValueError("Table differs from robot_geometry.make_model()")
    with np.load(src, allow_pickle=False) as d:
        t, phase = d["time"], d["phase"].astype(str)
        q = np.stack([d[f"{s}_qpos"] for s in SIDES], axis=1).astype(float)
        ik_q, goal = d["ik_q"], d["goal_tcp"]
        pads, logged_error = d["pads"], d["tcp_err"]
    n = len(t)
    if n < 2 or not (np.diff(t) > 0).all():
        raise ValueError("Expected a strictly increasing sequence of timestamps")
    for x, shape in (
        (q, (n, 2, 9)),
        (goal, (n, 2, 3)),
        (ik_q, (n, 2, 7)),
        (pads, (n, 4, 4, 4)),
        (logged_error, (n, 2, 3)),
    ):
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid trajectory channel, expected finite {shape}")
    ik = PandaIK()
    qarm, fingers = q[:, :, :7], q[:, :, 7:]
    # Pass actual positions directly so even out-of-range finger samples can
    # be audited. There is deliberately no clipping, re-solve or interpolation.
    hand, planned = ik.fk(qarm), ik.fk(ik_q)
    tcp = hand[:, :, :3, 3] + hand[:, :, :3, :3] @ rg.TCP
    pad_midpoint = pads[:, :, :3, 3].reshape(n, 2, 2, 3).mean(2)
    angle = np.linalg.norm(
        rotvec(
            (hand[:, :, :3, :3] @ planned[:, :, :3, :3].transpose(0, 1, 3, 2)).reshape(-1, 3, 3)
        ),
        axis=1,
    ).reshape(n, 2)
    tcp_error = np.linalg.norm(tcp - goal, axis=2)
    pad_error = np.linalg.norm(pad_midpoint - goal, axis=2)
    step = np.abs(np.diff(q, axis=0))
    speed = step / np.diff(t)[:, None, None]
    ranges = np.array(
        [
            [
                ik.m.joint(f"{s}_{j}").range
                for j in [*(f"joint{k}" for k in range(1, 8)), "finger_joint1", "finger_joint2"]
            ]
            for s in SIDES
        ]
    )
    margin = np.minimum(q - ranges[:, :, 0], ranges[:, :, 1] - q)
    limits = {
        k: float(plan[k])
        for k in ("allowed_step_rad", "required_gap_m", "position_tol_m", "rotation_tol_rad")
    }

    def where(i):
        return {"frame": int(i), "time_s": float(t[i]), "phase": str(phase[i])}

    def stats(z, tol=None):
        a = {
            "peak": float(z.max()),
            "peak_at": where(z.argmax()),
            "rms": float(np.sqrt(np.mean(z * z))),
            "p95": float(np.quantile(z, 0.95)),
            "final": float(z[-1]),
        }
        if tol is not None:
            a.update(reference_limit=tol, frames_above=int((z > tol).sum()))
        return a

    # Same selection as the IK checker. The table is tested against all
    # moving links. In addition, inspect the two fingers of each gripper.
    cap = 2.0
    gap, hits = ik._distances(qarm, fingers, cap)
    bad_clearance = (gap < limits["required_gap_m"]).any(1)
    contact = (gap <= 0).any(1)
    separation = {}

    def gap_stats(g):
        return {
            "min_m": float(g.min()),
            "at": where(g.argmin()),
            "frames_at_or_below_zero": int((g <= 0).sum()),
            "frames_below_ik_gap": int((g < limits["required_gap_m"]).sum()),
        }

    for col, name in enumerate(ik.group_names):
        g = gap[:, col]
        closest = hits[g.argmin(), col]
        ids = list(ik.pairs[closest]) if closest >= 0 else []
        separation[name] = {**gap_stats(g), "geom_ids": ids, "bodies": [ik._names[k] for k in ids]}
    jaw_pairs = {}
    for s in SIDES:
        jaw_pairs[s] = list(
            itertools.product(
                *[
                    [g for g in ik.planner.geoms[s] if ik._names[g] == f"{s}_{finger}_finger"]
                    for finger in SIDES
                ]
            )
        )
    jaw_gap = np.empty((n, 2))
    for i in range(n):
        ik.d.qpos[ik.qidx] = qarm[i]
        ik.d.qpos[ik.findex] = fingers[i]
        mujoco.mj_fwdPosition(ik.m, ik.d)
        for j, s in enumerate(SIDES):
            jaw_gap[i, j] = min(
                mujoco.mj_geomDistance(ik.m, ik.d, a, b, cap, None) for a, b in jaw_pairs[s]
            )
    contact |= (jaw_gap <= 0).any(1)
    out_of_range = (margin < 0).any((1, 2))
    excessive_step = np.r_[False, (step[:, :, :7] > limits["allowed_step_rad"]).any((1, 2))]
    bad_tcp = (tcp_error > limits["position_tol_m"]).any(1)
    bad_pad = (pad_error > limits["position_tol_m"]).any(1)
    bad_angle = (angle > limits["rotation_tol_rad"]).any(1)
    sides = {}
    for j, s in enumerate(SIDES):
        joint_rows = []
        for a in range(9):
            v = speed[:, j, a]
            unit = "rad" if a < 7 else "m"
            joint_rows.append(
                {
                    "joint": f"joint{a + 1}" if a < 7 else f"finger_joint{a - 6}",
                    "unit": unit,
                    "mjcf_limits": ranges[j, a].tolist(),
                    "observed": [float(q[:, j, a].min()), float(q[:, j, a].max())],
                    "min_margin": float(margin[:, j, a].min()),
                    "out_of_range_frames": int((margin[:, j, a] < 0).sum()),
                    "max_step": float(step[:, j, a].max()),
                    "peak_speed_per_s": float(v.max()),
                    "peak_speed_interval_end": where(v.argmax() + 1),
                }
            )
        sides[s] = {
            "joints": joint_rows,
            "fk_tcp_error_m": stats(tcp_error[:, j], limits["position_tol_m"]),
            "pad_midpoint_error_m": stats(pad_error[:, j], limits["position_tol_m"]),
            "pad_midpoint_to_fk_tcp_m": stats(
                np.linalg.norm(pad_midpoint[:, j] - tcp[:, j], axis=1)
            ),
            "rotation_error_to_ik_rad": stats(angle[:, j], limits["rotation_tol_rad"]),
            "tcp_peak_speed_m_s": float(
                (np.linalg.norm(np.diff(tcp[:, j], axis=0), axis=1) / np.diff(t)).max()
            ),
            "max_arm_joint_error_to_ik_rad": float(np.abs(qarm[:, j] - ik_q[:, j]).max()),
            "opposing_fingers": gap_stats(jaw_gap[:, j]),
            "phase_tracking": {},
        }
        for stage in dict.fromkeys(phase.tolist()):
            ids = phase == stage
            sides[s]["phase_tracking"][stage] = {
                "frames": int(ids.sum()),
                "max_fk_tcp_error_m": float(tcp_error[ids, j].max()),
                "max_pad_midpoint_error_m": float(pad_error[ids, j].max()),
                "max_rotation_error_to_ik_rad": float(angle[ids, j].max()),
            }
    checks = {
        "contact_or_overlap": contact,
        "joint_range": out_of_range,
        "joint_step": excessive_step,
        "ik_collision_margin": bad_clearance,
        "fk_tcp_vs_ik_position_tolerance": bad_tcp,
        "pad_midpoint_vs_ik_position_tolerance": bad_pad,
        "hand_orientation_vs_ik_rotation_tolerance": bad_angle,
    }
    return {
        "source_sha256": {
            p.name: sha(p)
            for p in (src, run / "ik.json", run / "report.json", rg.ASSET / "panda.xml")
        },
        "mujoco_version": mujoco.__version__,
        "frames": n,
        "time_s": [float(t[0]), float(t[-1])],
        "dt_s": [float(np.diff(t).min()), float(np.diff(t).max())],
        "scope": [
            "Measured left_qpos and right_qpos, including four measured finger positions.",
            "MuJoCo collision geoms at saved frames. Same-weld and adjacent links are excluded.",
            "Arm pair groups match the IK audit. Opposing fingers are tested separately for contact.",
            "No cloth, bear, support boxes, continuous sweeps or hardware safety certification.",
            "Speeds are absolute between-frame slopes. The MJCF has no joint speed limits.",
            "IK tolerances are planning references, not calibrated tracking acceptance limits.",
            "FK TCP uses the hand offset in robot_geometry. Pads use actual ABD midpoint.",
            "Position reference is goal_tcp. Orientation reference is FK of stored ik_q.",
            "Frame numbers are zero-based and intervals are inclusive.",
        ],
        "tcp_local_m": rg.TCP.tolist(),
        "distance_query_cap_m": cap,
        "ik_reference_limits": limits,
        "geometry_and_range_ok": bool(not (contact | out_of_range).any()),
        "meets_all_reported_references": bool(
            not np.logical_or.reduce(list(checks.values())).any()
        ),
        "violations": {
            k: {"frames": int(mask.sum()), "intervals": intervals(mask)}
            for k, mask in checks.items()
        },
        "min_gap_in_ik_groups_m": float(gap.min()),
        "min_opposing_fingers_m": float(jaw_gap.min()),
        "min_arm_joint_margin_rad": float(margin[:, :, :7].min()),
        "min_finger_margin_m": float(margin[:, :, 7:].min()),
        "max_joint_step_rad": float(step[:, :, :7].max()),
        "max_joint_speed_rad_s": float(speed[:, :, :7].max()),
        "max_finger_speed_m_s": float(speed[:, :, 7:].max()),
        "max_fk_tcp_error_m": float(tcp_error.max()),
        "max_pad_midpoint_error_m": float(pad_error.max()),
        "max_pad_error_reconstruction_difference_m": float(
            np.linalg.norm(pad_midpoint - goal - logged_error, axis=2).max()
        ),
        "max_rotation_error_to_ik_rad": float(angle.max()),
        "closest": separation,
        "sides": sides,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    data = check(args.run)
    path = args.run / "actual.json"
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(path)
    print(json.dumps({k: v for k, v in data.items() if not isinstance(v, (list, dict))}, indent=2))
    print("Threshold exceedances:", {k: a["frames"] for k, a in data["violations"].items()})


if __name__ == "__main__":
    main()
