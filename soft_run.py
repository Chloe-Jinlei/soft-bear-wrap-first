"""Close two Panda grippers on the cotton, then use only friction to dress the soft bear."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from fem_ipc.rigid import create
from flat_path import generate, opening
from flat_solve import World, cfg, opt, scene_input
from panda_ik import PandaIK


def start(args):
    con = cfg()
    t, ph, T, _xyz = generate()
    run = args.output
    run.mkdir(parents=True)
    b, c, pose = scene_input()
    initial = c["points"].copy()
    initial[:, 1] += opt("CY", -205) * 0.001 + 0.32
    initial[:, 2] = 0.74148
    gap = opening(t, True)
    ik = PandaIK()
    # Reserve space for servo tracking around joint limits.
    ik.lo += opt("MARGIN", 0.012)
    ik.hi -= opt("MARGIN", 0.012)
    q, rep = ik.solve_path(T, opening=gap[:, None, None], clearance=0.0002, avoid=True)
    if args.seam_plan:
        from seam_path import refine

        settings = json.loads(args.seam_plan.read_text())
        T, q, rep = refine(ik, T, q, t, gap, settings)
        (run / "seam-plan.json").write_text(json.dumps(settings, indent=2))
    from flat_press import extend, openings

    gcmd = opening(t)
    actual_cmd = openings(gcmd, len(t))
    right_open = opt("RIGHT_OPEN", opt("OG", 4.3))
    if right_open != opt("OG", 4.3):
        from scipy.interpolate import PchipInterpolator

        # Adjust the right jaw release only. Robot IK and left gripping remain unchanged.
        ticks = np.arange(1119, 1251)
        values = PchipInterpolator(
            [11.18, 11.38, 11.92, 12.5],
            [gcmd[1118], right_open * 0.001, right_open * 0.001, 0.0012],
        )(ticks * 0.01)
        actual_cmd[ticks, 1] = values[:, None]
    if args.release_profile:
        from select_release import set_opening

        profile = json.loads(args.release_profile.read_text())
        set_opening(actual_cmd, profile)
        (run / "release-profile.json").write_text(json.dumps(profile, indent=2))
    config = os.environ.get("POST", "")
    if config:
        pts = json.loads(config)
        mt, mT, mg = extend(
            t,
            T,
            gcmd,
            points=pts,
            close_mm=opt("CLOSE", 1.0),
            open_mm=opt("SEAMOPEN", 23.0),
        )
        O = np.concatenate([openings(gap, len(t)), mg])
        tail, _extra = ik.solve_path(
            np.concatenate([T[-1:], mT]),
            q0=q[-1],
            opening=O[len(t) - 1 :],
            pin_start=True,
            clearance=0.0002,
            strict=True,
        )
        t = np.r_[t, mt]
        T = np.concatenate([T, mT])
        q = np.concatenate([q, tail[1:]])
        ph = np.r_[ph, np.where(mt < mt[-1] - 2.4, "finish", "withdraw")]
        actual_cmd = np.concatenate([actual_cmd, mg])
        rep = ik.check(T, q, O, clearance=0.0002)
    (run / "ik.json").write_text(json.dumps(rep, indent=2))
    print("ik", rep["ok"], rep["min_gap_m"], rep["bad_frames"])
    if not rep["ok"]:
        raise RuntimeError("IK planning clearance or residual check failed")
    rigid, robots, _table = create(con)
    kp = opt("KP", 3600)
    kv = opt("KV", 55)
    for j, r in enumerate(robots.values()):
        q0 = np.r_[q[0, j], gap[0], gap[0]]
        r.set_dofs_position(q0)
        r.control_dofs_position(q0)
        r.set_dofs_kp([kp, kp], dofs_idx_local=[7, 8])
        r.set_dofs_kv([kv, kv], dofs_idx_local=[7, 8])
    w = World(run, con, b, c, initial, rigid, robots)
    rings = np.stack([c[key + "_hole_indices"] for key in ("left", "right")])
    e = w.cloth.edges
    L = np.linalg.norm(c["points"][e[:, 1]] - c["points"][e[:, 0]], axis=1)
    rec = []
    start = time.monotonic()
    qd = np.gradient(q, 0.01, axis=0)
    cmd = q + qd * np.array([0.09, 0.09, 0.09, 0.09, 0.10, 0.10, 0.10]) * opt("FF", 1.0)
    cmd[:3] = q[:3]

    def run_segment(first, stop=50000):
        for i in range(first, min(len(t), args.limit + 1, stop)):
            if i:
                for j, r in enumerate(robots.values()):
                    r.control_dofs_position(np.r_[cmd[i, j], actual_cmd[i, j]])
                w.step()
            x = w.cloth.x
            p = np.stack(
                [pad.slot.geometry().transforms().view()[0].copy() for pad in w.pads]
            )
            load = (w.reaction[[1, 2, 4, 5], 0, :] * p[:, :3, 1]).sum(1)
            ext = (np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1) / L - 1).max()
            a = np.stack([r.get_qpos().cpu().numpy().copy() for r in robots.values()])
            qvel = np.stack(
                [r.get_dofs_velocity().cpu().numpy().copy() for r in robots.values()]
            )
            motor = np.stack(
                [
                    r.get_dofs_control_force().cpu().numpy().copy()
                    for r in robots.values()
                ]
            )
            internal = np.stack(
                [r.get_dofs_force().cpu().numpy().copy() for r in robots.values()]
            )
            ref = T[i, :, :3, 3] + 0.1029 * T[i, :, :3, 2]
            delta = p[:, :3, 3].reshape(2, 2, 3).mean(1) - ref
            if args.snapshots and i % 50 == 0:
                np.savez(
                    run / f"state-{i:04d}.npz", bear=w.bear.x, cloth=x, pads=p, q=a
                )
            if i % 25 == 0 or i == len(t) - 1:
                print(
                    i,
                    ph[i],
                    "rim",
                    ((x[rings].mean(1) - [0, 0.08, 0.743]) * 1000).round(1).ravel(),
                    "paw",
                    (
                        (
                            np.stack(
                                [
                                    w.bear.x[b[s + "_paw_indices"]].mean(0)
                                    for s in ["left", "right"]
                                ]
                            )
                            - [0, 0.08, 0.743]
                        )
                        * 1000
                    )
                    .round(1)
                    .ravel(),
                    "g",
                    (a[:, 7] * 1000).round(3),
                    "load",
                    load.round(2),
                    "tcpErr",
                    (delta * 1000).round(1).flatten(),
                    "ext",
                    round(ext, 3),
                    "bond",
                    w.velcro.active_bonds,
                    "wall",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
            if 90 <= i <= 250 and i % 10 == 0:
                print(
                    "jaw",
                    i,
                    "Fz",
                    w.reaction[[1, 2, 4, 5], 0, 2].round(2),
                    "h",
                    ((p[:, 2, 3] - 0.7485) * 1000).round(1),
                    "cloth",
                    ((x[:, 2].max() - 0.74) * 1000).round(1),
                )
            if w.cloth.bindings or w.bear.bindings:
                raise RuntimeError("No bindings allowed")
            if not np.array_equal(w.bear.x[w.fixed], b["points"][w.fixed]):
                raise RuntimeError("A fixed base node moved")
            mask = np.zeros(len(x), bool)
            mask[[r["source_node"] for r in w.velcro._active]] = True
            bk = np.zeros(len(x))
            target = np.zeros_like(x)
            if w.cloth.drives:
                assert len(w.cloth.drives) == 1 and mask.any()
                nodes, goals, k = w.cloth.drives[0]
                bk[nodes] = k
                target[nodes] = goals
            rec.append(
                dict(
                    qvel=qvel,
                    motor=motor,
                    internal=internal,
                    time=t[i],
                    phase=ph[i],
                    cloth=x.copy(),
                    bear=w.bear.x.copy(),
                    bonds=w.velcro.active_bonds,
                    load=load,
                    pads=p,
                    left_qpos=a[0].copy(),
                    right_qpos=a[1].copy(),
                    applied_wrenches=w.applied.copy(),
                    link_wrenches=w.reaction.copy(),
                    **w.flags,
                    bindings_count=len(w.bear.bindings) + len(w.cloth.bindings),
                    bond_mask=mask,
                    bond_k=bk,
                    bond_target=target,
                    velocity=w.cloth.v.copy(),
                    goal_tcp=ref,
                    tcp_err=delta,
                    ik_q=q[i],
                    control=np.c_[cmd[i], actual_cmd[i]],
                    max_extension=ext,
                )
            )
            if ext > 0.65 or (i > 365 and i < 990 and x[:, 2].min() < 0.742):
                raise RuntimeError(f"Stopped at step {i} on strain or pickup failure")

    def export():
        (run / "report.json").write_text(
            json.dumps(
                {
                    "config": con,
                    "pose": pose,
                    "ik_margin_rad": opt("MARGIN", 0.012),
                    "environment": {
                        k: os.environ[k]
                        for k in (
                            "MARGIN",
                            "FF",
                            "PAD",
                            "INSET",
                            "KP",
                            "KV",
                            "PINCH",
                            "GAP",
                            "OPEN",
                            "LOWER",
                            "TILT",
                            "REAR",
                            "LEAVEX",
                            "LEAVEY",
                            "LEAVEZ",
                            "LEAVEA",
                            "RIGHT_OPEN",
                            "RY",
                            "RZ",
                            "RX",
                            "UZ",
                            "UX",
                            "UY",
                            "SLACK",
                            "OUT",
                            "TRIM",
                            "BX",
                            "BY",
                            "BZ",
                            "HOLD",
                            "REL",
                            "ROLL",
                            "IN",
                            "ROT",
                            "EPS",
                            "TOL",
                            "WLOW",
                            "OG",
                            "DEPTH",
                            "POST",
                            "CLOSE",
                            "SEAMOPEN",
                            "WX",
                            "WZ",
                            "SHORT",
                            "TIP",
                            "D",
                            "CY",
                            "X",
                            "Y",
                            "Z",
                            "PX",
                            "PY",
                            "PZ",
                            "YAW",
                            "DY",
                            "DZ",
                            "P",
                            "G",
                        )
                        if k in os.environ
                    },
                    "material": w.shell_properties,
                    "velcro": w.velcro.metrics(w.cloth.x),
                    "finger_kp": kp,
                    "finger_kv": kv,
                    "commits": w.commits,
                },
                indent=2,
            )
        )
        (run / "velcro.json").write_text(
            json.dumps(w.velcro.metrics(w.cloth.x), indent=2)
        )
        np.savez_compressed(
            run / "replay-frames.npz",
            pad_half=w.pads[0].half,
            **{k: np.array([r[k] for r in rec]) for k in rec[0]},
        )

    if args.select_release and args.limit >= 1250:
        from select_release import screen

        run_segment(0, 1119)
        screen(w, rec, actual_cmd, run, c, run_segment)
        run_segment(len(rec))
    else:
        run_segment(0)
    prefix = (q, T, t, ph, cmd, actual_cmd)

    def append(plan):
        nonlocal q, T, t, ph, cmd, actual_cmd
        from paw_path import make

        q0, T0, _t0, h0, c0, a0 = prefix
        Q, X, H, A, checks = make(ik, q0[-1], a0[-1], plan)
        (run / "paw-plan.json").write_text(json.dumps(plan, indent=2))
        (run / "paw-ik.json").write_text(json.dumps(checks, indent=2))
        if not checks["ok"]:
            raise RuntimeError(checks)
        q = np.concatenate([q0, Q])
        T = np.concatenate([T0, X])
        ph = np.concatenate([h0, H])
        t = np.arange(len(q)) * 0.01
        v = np.gradient(Q, 0.01, axis=0)
        ca = Q + v * np.array([0.09, 0.09, 0.09, 0.09, 0.1, 0.1, 0.1]) * opt("FF", 1.0)
        cmd = np.concatenate([c0, ca])
        actual_cmd = np.concatenate([a0, A])
        if len(rec) != len(q0):
            return
        run_segment(len(q0))

    if args.checkpoint and len(rec) == len(q):
        from select_release import Checkpoint

        Checkpoint(w, rec).rewind()
    if args.paw_plan:
        append(json.loads(args.paw_plan.read_text()))
    export()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int, default=20000)
    release = p.add_mutually_exclusive_group()
    release.add_argument(
        "--select-release",
        action="store_true",
        help="Screen alternative jaw trajectories in simulation",
    )
    release.add_argument(
        "--release-profile",
        type=Path,
        help="Use a fixed jaw profile from a previous screening",
    )
    p.add_argument(
        "--checkpoint",
        action="store_true",
        help="Verify checkpoint recovery before the approach to the paws",
    )
    p.add_argument(
        "--seam-plan", type=Path, help="Offsets on the gripper TCP approach to the back"
    )
    p.add_argument("--snapshots", action="store_true")
    p.add_argument(
        "--paw-plan", type=Path, default=Path(__file__).with_name("paw-plan.json")
    )
    start(p.parse_args())
