"""Genesis RBD with four compliant IPC pads, deformable toy and a freely falling sheet."""

from pathlib import Path
import tomllib
import numpy as np
import uipc as u
from fem_ipc.solver import CoupledScene, contact_scene, shell, solid
from fem_ipc.velcro import Velcro
from fem_ipc.components import Pad

import os


def opt(name, d):
    return float(os.environ.get(name, d))


ROOT = Path(__file__).resolve().parent


def cfg():
    c = tomllib.loads((ROOT / "config.toml").read_text())
    c.update(tomllib.loads((ROOT / "configs/fem_ipc.toml").read_text()))
    c["ipc"].update(
        eps_velocity=opt("EPS", 0.001),
        velocity_tol=opt("TOL", 0.001),
        pad_stiffness=opt("PAD", 2400),
        pad_inset=opt("INSET", 0.0014),
        cloth_grip="friction",
        paw_grip="friction",
    )
    return c


def scene_input():
    b, c = (dict(np.load(ROOT / f"assets/{name}.npz")) for name in ("bear", "cotton"))
    pose = {"initial": "original hanging arms", "fixed_band_height_m": 0.018}
    b["points"] += [0, 0.08, 0.743]
    c["points"] += [0, -0.32, 0.746]
    return b, c, pose


class World(CoupledScene):
    def __init__(self, run, config, b, c, initial, rigid, robots):
        self.dt = config["simulation"]["substep_dt"] * config["simulation"]["substeps"]
        self.n = config["ipc"]["substeps"]
        if self.n != 1 or self.dt != 0.01 or not config["ipc"]["feedback"]:
            raise ValueError("Expected a coupled 100 Hz simulation")
        self.h = self.dt
        self.cfg = config["ipc"]
        self.rigid = rigid
        self.robots = robots
        self.rigid_solver = rigid.rigid_solver
        self.links = [
            robot.get_link(n)
            for robot in robots.values()
            for n in ("hand", "left_finger", "right_finger")
        ]
        self.ids = np.asarray([v.idx for v in self.links], np.int32)
        self.transforms = self._poses()
        (run / "ipc").mkdir(parents=True)
        u.Logger.set_level(u.Logger.Level.Warn)
        self.engine = u.Engine("cuda", str((run / "ipc").resolve()))
        self.world = u.World(self.engine)
        self.scene, m = contact_scene(self.cfg, self.h, config["table"]["height"])
        u.view(self.scene.config().find("contact/eps_velocity")).reshape(-1)[0] = (
            self.cfg["eps_velocity"]
        )
        self.bear, self.tets, self.rest = solid(self, b, config["bear"], m["bear"])
        self.cloth = shell(self, c, config["cloth"], m["cloth"])
        u.view(self.cloth.slot.geometry().positions()).reshape(-1, 3)[:] = initial
        self.cloth.x[:] = initial
        self.velcro = Velcro(c["points"], c["faces"], config["velcro"])
        self.pads = [
            Pad(self, link, m["pads"])
            for link in self.links
            if link.name.endswith("finger")
        ]
        self.sleeve_indices = np.concatenate(
            [c[side + "_hole_indices"] for side in ("left", "right")]
        )
        self.seam = np.union1d(*self.velcro.geometry.strips.values())
        self.flags = dict(
            bear_fixed_count=len(self.fixed),
            bear_aimed_count=0,
            cloth_fixed_count=0,
            cloth_aimed_count=0,
            rim_aimed_count=0,
        )
        self.world.init(self.scene)
        if not self.world.is_valid():
            raise RuntimeError("init")
        self.applied = np.zeros((6, 2, 3))
        self.reaction = np.zeros_like(self.applied)
        self.min_J = self.min_pad_det = 1.0
        self.inverted_steps = self.commits = 0
        self.max_force = self.max_pad_error = self.pad_error = 0.0
        self.predictor = None
