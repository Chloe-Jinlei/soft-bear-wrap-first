import copy

import numpy as np
import torch

from fem_ipc.predict import RigidPredictor


class Checkpoint:
    def __init__(self, w, rec):
        self.w = w
        self.rec = rec
        self.start = w.commits
        if not w.world.dump():
            raise RuntimeError("No valid IPC checkpoint")
        self.cp = RigidPredictor(w.rigid)
        self.step = self.cp.sim._steps.clone()
        self.substep = self.cp.sim._cur_substep_global
        solver = self.cp.solver
        if self.cp.views:
            self.flags = solver._is_forward_pos_updated, solver._is_forward_vel_updated
            torch._foreach_copy_(self.cp.backup, self.cp.views)
        else:
            self.snap = solver.__getstate__()
        names = [
            "transforms",
            "reaction",
            "applied",
            "velcro",
            "min_J",
            "min_pad_det",
            "max_pad_error",
            "max_force",
            "inverted_steps",
        ]
        self.fields = copy.deepcopy({k: getattr(w, k) for k in names})
        if self.start != len(rec) - 1 or w.world.frame() != self.start:
            raise RuntimeError("Unexpected checkpoint step")

    def rewind(self):
        w, cp = self.w, self.cp
        cp.sim._cur_substep_global = self.substep
        cp.sim._steps.copy_(self.step)
        solver = cp.solver
        if cp.views:
            torch._foreach_copy_(cp.views, cp.backup)
            solver._is_forward_pos_updated, solver._is_forward_vel_updated = self.flags
            solver._restart()
        else:
            solver.__setstate__(copy.deepcopy(self.snap))
        if not w.world.recover(self.start):
            raise RuntimeError("IPC restore failed")
        w.world.retrieve()
        w.commits = self.start
        del self.rec[self.start + 1 :]
        checkpoint = self.rec[-1]
        for k, v in copy.deepcopy(self.fields).items():
            setattr(w, k, v)
        for key, body in (("bear", w.bear), ("cloth", w.cloth)):
            body.x[:] = body.slot.geometry().positions().view().reshape(-1, 3)
            np.testing.assert_array_equal(body.x, checkpoint[key])
        w.cloth.v[:] = checkpoint["velocity"]
        for j, r in enumerate(w.robots.values()):
            np.testing.assert_allclose(
                r.get_qpos().cpu().numpy(),
                checkpoint[("left", "right")[j] + "_qpos"],
                atol=1.0e-8,
                rtol=0,
            )
        np.testing.assert_allclose(
            np.stack([p.slot.geometry().transforms().view()[0] for p in w.pads]),
            checkpoint["pads"],
            atol=1.0e-12,
            rtol=0,
        )
        if w.world.frame() != self.start:
            raise RuntimeError("Clock drift")


def set_opening(commands, profile):
    """Specify finger commands only. Do not change the planned arm joints."""
    from scipy.interpolate import PchipInterpolator

    kind = profile["interpolation"]
    if kind not in ("clamped", "one-sided", "delayed", "early", "slow", "quick"):
        raise ValueError("Unsupported release profile")
    for j, key in enumerate(("left_mm", "right_mm")):
        a = commands[1118, j, 0]
        og = profile[key] / 1000
        if not 0.0 < og <= 0.04:
            raise ValueError("Out of range")
        ticks = [1118, 1138, 1192, 1250]
        positions = [a, og, og, 0.0012]
        if j == 0 and kind in ("delayed", "early", "slow", "quick"):
            delay, end = {
                "delayed": (4, 1140),
                "early": (0, 1132),
                "slow": (0, 1146),
                "quick": (7, 1134),
            }[kind]
            ticks[0], ticks[1] = 1118 + delay, end
            if delay:
                ticks.insert(0, 1118)
                positions.insert(0, a)
        if kind == "clamped":
            ticks = [172, *ticks, 1900]
            positions = [a, *positions, 0.0012]
        commands[1119:1251, j, :] = PchipInterpolator(ticks, positions)(
            np.arange(1119, 1251)
        )[:, None]


def screen(w, rec, commands, run, c, advance):
    """Try only finger-opening commands from the same pre-release coupled state.
    Discard every rejected suffix and its records. Keep the first continuous
    simulation that clears the measured pad-versus-fabric interval test.
    """
    import json
    import tempfile
    from pathlib import Path

    from panda_audit import CORNERS, box_gaps, build

    cp = Checkpoint(w, rec)
    choices = [
        (l, r, "one-sided")
        for r in (4.3, 4.45, 4.6, 4.15, 4.5, 4.7, 3.95, 3.7, 4.8)
        for l in (5.9, 5.5, 4.7, 2.8, 8.5, 6.1, 4.3)
    ]
    # Use staggered finger openings before scanning the full grid. The
    # two fingertips can release folds at different heights on either side.
    front = [
        (4.3, 4.15),
        (5.5, 4.45),
        (4.1, 3.85),
        (3.8, 4.05),
        (4.0, 4.1),
        (4.4, 3.9),
        (4.35, 4.5),
        (3.8, 3.8),
        (3.9, 4.4),
        (5.8, 4.1),
        (4.1, 4.25),
        (4.35, 4.1),
        (6.0, 5.7),
        (6.4, 6.1),
        (3.3, 5.65),
        (3.6, 4.95),
        (3.6, 5.75),
        (4.1, 5.5),
    ]
    prefix = [
        (5.9, 4.3, "one-sided"),
        (5.5, 4.45, "one-sided"),
        (5.5, 4.6, "one-sided"),
        (4.3, 4.15, "one-sided"),
        (5.5, 5.6, "clamped"),
        (5.5, 5.1, "one-sided"),
        (5.5, 5.5, "one-sided"),
        (5.9, 6.5, "one-sided"),
        (5.5, 3.8, "one-sided"),
        (5.5, 4.75, "one-sided"),
        (6.1, 4.1, "one-sided"),
        (5.5, 5.6, "early"),
        (5.5, 6.2, "one-sided"),
        (6.4, 5.2, "one-sided"),
    ]
    sweep = [
        (l, r, mode)
        for l, r in [
            (5.5, 4.6),
            (7, 4.3),
            (4.5, 4.15),
            (9, 4.5),
            (3.8, 4.7),
            (5.9, 4.1),
        ]
        for mode in ("early", "delayed", "quick", "slow")
    ]
    choices = list(
        dict.fromkeys(
            prefix + sweep + [(l, r, "one-sided") for l, r in front] + choices
        )
    )
    choices.extend(
        (l, r, "clamped")
        for l, r in [
            (5.5, 5.6),
            (8.5, 7.5),
            (12, 9),
            (2.5, 6),
            (9, 5.45),
            (4, 3.75),
            (3.7, 5.65),
        ]
    )
    import tomllib

    from fem_ipc.fingers import adjust
    from panda_audit import XML
    from validation import check_robot as vis

    ref = tomllib.loads((Path(__file__).parent / "config.toml").read_text())["robots"]
    vis.model = vis.mj.MjModel.from_xml_path(str(XML))
    vis.state = vis.mj.MjData(vis.model)
    vis.adjust = adjust
    vis.parts = [part for part in vis.visual_meshes(vis.model) if "finger" in part[3]]
    vis.bases = {
        a: (
            np.array(ref[a + "_base"]),
            vis.Rotation.from_euler("z", ref[a + "_yaw"]).as_matrix(),
        )
        for a in ("left", "right")
    }
    vis.skin = np.asarray
    b = np.load(Path(__file__).parent / "assets/bear.npz")
    vis.bfaces = b["surface_point_indices"][b["surface_faces"]].astype(np.int64)
    vis.cloth = c["faces"].astype(np.int64)
    if len(vis.parts) < 2:
        raise RuntimeError("Missing finger collision geometry")
    stats = []
    assert cp.start == 1118
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(Path(tmp))
        for idx, (l, r, mode) in enumerate(choices):
            if idx:
                cp.rewind()
            profile = {"left_mm": l, "right_mm": r, "interpolation": mode}
            set_opening(commands, profile)
            advance(1119, 1167)
            poses = np.array([row["pads"] for row in rec[1118:]])
            cloth = np.array([row["cloth"] for row in rec[1118:]])
            corners = poses[:, :, None, :3, 3] + (w.pads[0].half * CORNERS) @ poses[
                :, :, :3, :3
            ].swapaxes(-1, -2)
            dist = box_gaps(fn, cloth, c["faces"], corners, 3)
            ix = np.argwhere(dist[:-1, :, 2] > 0)
            ix[:, 0] += 1118
            ok = not len(ix) and w.velcro.active_bonds > 0
            visual = None
            if ok:
                vis.data = {
                    k: np.stack([row[v] for row in rec[1118:]])
                    for k, v in [
                        ("cloth_positions", "cloth"),
                        ("bear_positions", "bear"),
                        ("left_qpos", "left_qpos"),
                        ("right_qpos", "right_qpos"),
                        ("time_s", "time"),
                        ("phase", "phase"),
                    ]
                }
                visual = [1118 + i for i in range(len(cloth)) if vis.frame(i)]
                ok = not visual
            item = {
                "interpolation": mode,
                "shell_events": visual,
                "left_mm": l,
                "right_mm": r,
                "active_bonds": w.velcro.active_bonds,
                "interval_hits": ix.tolist(),
                "accepted": ok,
            }
            stats.append(item)
            print("Tested", item, flush=True)
            (run / "screen.json").write_text(json.dumps(stats, indent=2))
            if ok:
                (run / "release-profile.json").write_text(json.dumps(profile, indent=2))
                return
    raise RuntimeError("No contact-safe opening in this batch")
