"""Method B. Genesis owns robot joints. One CUDA IPC world owns soft bodies and pads.

The staggered coupling exchanges impulses only across the robot boundary.
No FEM vertex is overwritten after initialization. All kinematic requests are
compliant potentials, including the moving gripper targets and the fastener.
"""

from __future__ import annotations

import numpy as np
import uipc as u
from uipc.geometry import ground, label_surface, label_triangle_orient, tetmesh, trimesh
from uipc.constitution import (
    DiscreteShellBending,
    ElasticModuli,
    ElasticModuli2D,
    StableNeoHookean,
    StrainLimitingBaraffWitkinShell,
)
from .components import Pad, SoftMesh, fabric_faces, interpolate, pose, volumes
from .velcro import Velcro


def solid(world, data, body, contact):
    x, cells = data["points"], data["tetra"]
    V0 = volumes(x, cells)
    if not np.isfinite(V0).all() or V0.min() <= 0:
        raise ValueError("Nonpositive tetrahedral rest volume")
    rho = body["mass"] / V0.sum()
    obj = tetmesh(x, cells)
    label_surface(obj)
    label_triangle_orient(obj)
    E, nu = world.cfg["bear_E"], world.cfg["bear_nu"]
    if E <= 0 or not -1 < nu < 0.5:
        raise ValueError("Invalid solid moduli")
    StableNeoHookean().apply_to(obj, ElasticModuli.youngs_poisson(E, nu), mass_density=rho)
    world.bear_material = dict(
        model="StableNeoHookean",
        youngs_Pa=E,
        poisson=nu,
        mass_density_kg_m3=float(rho),
        tetrahedra=len(cells),
    )
    world.fixed = np.flatnonzero(x[:, 2] <= x[:, 2].min() + body["fixed_band_height"])
    u.view(obj.vertices().find(u.builtin.is_fixed)).reshape(-1)[world.fixed] = 1
    mesh = SoftMesh(world, "bear", x, obj, rho, contact, world.cfg["paw_grip_stiffness"])
    if not np.isclose(mesh.mass.sum(), body["mass"], rtol=1e-7):
        raise ValueError("Tet mass does not match bear")
    return mesh, cells, V0


def shell(world, data, fabric, contact):
    x, f = data["points"], data["faces"]
    tri = fabric_faces(x, f)
    e = x[tri[:, 1]] - x[tri[:, 0]]
    a = np.cross(e, x[tri[:, 2]] - x[tri[:, 0]])
    if (a[:, 2] <= 0).any():
        raise ValueError("Check rest winding or degenerate triangles")
    g = trimesh(x, tri)
    label_surface(g)
    np.testing.assert_array_equal(g.triangles().topo().view().reshape(-1, 3), tri)
    cfg = world.cfg
    # IPC shell thickness parameter is measured from the midsurface.
    r = cfg["full_thickness"] / 2.0
    rho = fabric["areal_density"] / (2 * r)
    moduli = ElasticModuli2D.youngs_poisson
    StrainLimitingBaraffWitkinShell().apply_to(
        g,
        stretch_a_moduli=moduli(cfg["warp_E"], 0.0),
        stretch_b_moduli=moduli(cfg["weft_E"], 0.0),
        shear_moduli=moduli(2 * cfg["shear_coefficient"], 0.0),
        mass_density=rho,
        thickness=r,
    )
    DiscreteShellBending().apply_to(g, bending_stiffness=fabric["bending_rigidity_nm"] / 2.0)
    mesh = SoftMesh(world, "cloth", x, g, rho, contact, cfg["cloth_grip_stiffness"])
    mesh.edges = g.edges().topo().view().reshape(-1, 2).copy()
    area = np.linalg.norm(a, axis=1).sum() / 2
    expected = area * fabric["areal_density"]
    if not np.isclose(mesh.mass.sum(), expected, rtol=1e-7):
        raise ValueError("Shell thickness or areal density mismatch")
    theta = np.rad2deg(np.arctan2(np.abs(e[:, 1]), np.abs(e[:, 0])))
    world.shell_properties = dict(
        model="StrainLimitingBaraffWitkinShell",
        bending="DiscreteShellBending",
        area_m2=float(area),
        triangles=len(f),
        max_warp_deviation_deg=float(theta.max()),
        off_axis_faces=int((theta > 1e-8).sum()),
        full_thickness_m=2 * r,
        mass_density_kg_m3=rho,
    )
    return mesh


def contact_scene(cfg, h, tabletop):
    options = u.Scene.default_config()
    options.update(dt=h, gravity=[[0.0], [0.0], [-9.81]])
    options["contact"]["d_hat"] = cfg["contact_distance"]
    options["newton"]["velocity_tol"] = cfg["velocity_tol"]
    options["newton"]["max_iter"] = 100
    options["newton"]["semi_implicit"]["enable"] = False
    scene = u.Scene(options)
    pairs = scene.contact_tabular()
    models = {k: pairs.create(k) for k in ("bear", "cloth", "pads", "table")}
    k = cfg["resistance"]
    pairs.default_model(cfg["mu_self"], k)
    for a, b, law in (
        ("bear", "cloth", "mu_bear_cloth"),
        ("pads", "cloth", "mu_finger"),
        ("pads", "bear", "mu_finger"),
        ("table", "bear", "mu_table"),
        ("table", "cloth", "mu_table"),
        ("cloth", "cloth", "mu_self"),
    ):
        pairs.insert(models[a], models[b], cfg[law], k)
    for key in ("pads", "table"):
        pairs.insert(models["pads"], models[key], 0.0, k, False)  # rigid solver handles these
    plane = ground(tabletop, np.array([0.0, 0.0, 1.0]))
    models["table"].apply_to(plane)
    scene.objects().create("table").geometries().create(plane)
    return scene, models


class CoupledScene:
    """RBD ↔ ABD interaction with a shared incremental potential for shell and solid."""

    def __init__(self, rigid, robots, config, data, run):
        self.rigid, self.robots = rigid, robots
        self.rigid_solver = rigid.rigid_solver
        sim = config["simulation"]
        self.cfg = cfg = config["ipc"]
        self.n = int(cfg["substeps"])
        if self.n < 1 or self.n != cfg["substeps"] or not cfg["feedback"]:
            raise ValueError("Method B requires integer substeps and reaction feedback")
        self.dt = sim["substep_dt"] * sim["substeps"]
        self.h = self.dt / self.n
        self.links = [
            robot.get_link(name)
            for robot in robots.values()
            for name in ("hand", "left_finger", "right_finger")
        ]
        self.ids = np.asarray([link.idx for link in self.links], np.int32)
        self.transforms = self._poses()
        self.workspace = run / "ipc"
        self.workspace.mkdir()
        u.Logger.set_level(u.Logger.Level.Warn)
        self.engine = u.Engine("cuda", str(self.workspace.resolve()))
        self.world = u.World(self.engine)
        self.scene, materials = contact_scene(cfg, self.h, config["table"]["height"])
        self.bear, self.tets, self.rest = solid(self, data["bear"], config["bear"], materials["bear"])
        cotton = data["cotton"]
        self.cloth = shell(self, cotton, config["cloth"], materials["cloth"])
        self.velcro = Velcro(cotton["points"], cotton["faces"], config["velcro"])
        self.pads = [
            Pad(self, link, materials["pads"]) for link in self.links if link.name.endswith("finger")
        ]
        if len(self.pads) != 4 or len(set(self.ids)) != 6:
            raise ValueError("Incomplete left/right hands and pads")
        self.world.init(self.scene)
        if not self.world.is_valid():
            raise RuntimeError("libuipc initialization failed")
        self.applied = np.zeros((len(self.links), 2, 3))
        self.reaction = np.zeros_like(self.applied)
        self.min_J = self.min_pad_det = 1.0
        self.inverted_steps = self.commits = 0
        self.max_force = self.max_pad_error = self.pad_error = 0.0
        self.prediction_error = self.max_prediction_error = 0.0
        self.predictor = None
        if cfg.get("coupling", "lagged") == "predict_correct":
            from .predict import RigidPredictor

            self.predictor = RigidPredictor(rigid)

    def _poses(self):
        return {link.idx: pose(link) for link in self.links}

    def _load(self, force):
        if not np.isfinite(force).all():
            raise FloatingPointError("Invalid link reaction")
        self.rigid_solver.apply_links_external_wrench(
            np.ascontiguousarray(force[:, 0], dtype=np.float32),
            np.ascontiguousarray(force[:, 1], dtype=np.float32),
            links_idx=self.ids,
        )

    def _ipc_step(self, targets, frame):
        for pad in self.pads:
            pad.target(targets)
        self.velcro.update(self.cloth.x, frame * self.h, self.h)
        for body in (self.cloth, self.bear):
            body.update(targets)
        if self.velcro.active_bonds:
            ids, aim = self.velcro.targets(self.cloth.x, locked=self.cloth.locked())
            if len(ids):
                self.cloth.drives.append((ids, aim, self.cfg["bond_stiffness"]))
        self.world.advance()
        self.world.retrieve()
        if not self.world.is_valid() or self.world.frame() != frame + 1:
            raise RuntimeError(f"IPC frame {frame + 1} failed to commit")

        wrench = np.zeros_like(self.reaction)
        loads = dict(zip(self.ids, wrench))
        self.cloth.retrieve(targets, loads)
        self.bear.retrieve(targets, loads)
        self.pad_error = max(pad.retrieve(targets, loads) for pad in self.pads)
        self.max_pad_error = max(self.max_pad_error, self.pad_error)
        det_pads = np.linalg.det(np.array([pad.actual[:3, :3] for pad in self.pads]))
        ratio = volumes(self.bear.x, self.tets) / self.rest
        self.current_J = float(ratio.min())
        self.min_J = min(self.min_J, self.current_J)
        self.inverted_steps += int(self.current_J <= 0)
        self.min_pad_det = min(self.min_pad_det, float(det_pads.min()))
        if not np.isfinite(wrench).all() or not self.min_pad_det > 0 or not self.current_J > 0:
            raise FloatingPointError(f"Unusable deformation or wrench at IPC frame {frame + 1}")
        return wrench

    def step(self):
        if self.world.frame() != self.n * self.commits:
            raise RuntimeError("Split solver clocks disagree")
        if self.predictor is None:
            self.applied[:] = self.reaction
            if self.commits:
                self._load(self.applied)
            self.rigid.step()
            end = self._poses()
        else:
            end = self.predictor.predict(lambda: self._load(self.reaction), self._poses)
        total = np.zeros_like(self.reaction)
        for j in range(self.n):
            poses = {
                i: interpolate(start, end[i], (j + 1) / self.n) for i, start in self.transforms.items()
            }
            forces = self._ipc_step(poses, self.n * self.commits + j)
            # Transport the torque to the common end-of-interval link origin.
            if j + 1 < self.n:
                lever = np.stack([poses[i][:3, 3] - end[i][:3, 3] for i in self.ids])
                forces[:, 1] += np.cross(lever, forces[:, 0])
            total += forces
        self.reaction = total / self.n
        self.max_force = max(self.max_force, float(np.linalg.norm(self.reaction[:, 0], axis=1).max()))
        if self.predictor is not None:
            self.applied[:] = self.reaction
            self._load(self.applied)
            self.rigid.step(update_visualizer=False)
            committed = self._poses()
            self.prediction_error = max(
                float(np.linalg.norm((committed[p.idx] - end[p.idx])[:3] @ np.r_[p.offset, 1.0]))
                for p in self.pads
            )
            self.max_prediction_error = max(self.max_prediction_error, self.prediction_error)
            end = committed
        self.transforms = end
        self.commits += 1
