"""FEM grips and ABD pads adapted from the local Bear Arms FEM experiment."""

import itertools
import xml.etree.ElementTree as ET
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import uipc as u
from uipc.geometry import label_surface, label_triangle_orient, tetmesh
from uipc.constitution import (
    AffineBodyConstitution,
    SoftPositionConstraint,
    SoftTransformConstraint,
)
from .rigid import PANDA
from .pads import pad_box


def volumes(x, t):
    a, b, c = (x[t[:, i]] - x[t[:, 0]] for i in (1, 2, 3))
    return np.einsum("ij,ij->i", np.cross(a, b), c) / 6


def fabric_faces(x, f):
    # This constitution's first material axis follows the first rest edge.
    if not np.isfinite(x).all() or len(f) == 0:
        raise ValueError("Invalid cotton mesh")
    d = x[np.roll(f, -1, axis=1)] - x[f]
    if np.ptp(x[:, 2]) > 1e-12:
        raise ValueError("Expected planar cotton")
    slope = np.abs(d[:, :, 1]) / np.linalg.norm(d, axis=-1)
    if not np.isfinite(slope).all() or slope.min(axis=1).max() > 0.02:
        raise ValueError("Triangle is missing a warp-aligned rest edge")
    return np.ascontiguousarray(
        f[np.arange(len(f))[:, None], (slope.argmin(1)[:, None] + np.arange(3)) % 3],
        dtype=np.int32,
    )


def pose(link):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(
        link.get_quat().cpu().numpy()[[1, 2, 3, 0]]
    ).as_matrix()
    T[:3, 3] = link.get_pos().cpu().numpy()
    return T


def interpolate(a, b, r):
    if r == 1.0:
        return b
    T = np.eye(4)
    T[:3, 3] = a[:3, 3] * (1 - r) + b[:3, 3] * r
    diff = Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).as_rotvec()
    T[:3, :3] = Rotation.from_rotvec(r * diff).as_matrix() @ a[:3, :3]
    return T


class SoftMesh:
    def __init__(self, owner, name, x, geom, rho, mat, grip_k):
        self.owner, self.name, self.x, self.geom = owner, name, x.copy(), geom
        self.v = np.zeros_like(x)
        self.grip_k = grip_k
        self.bindings = {}
        self.drives = []
        self.mass = (
            geom.vertices().find(u.builtin.volume).view().reshape(-1).copy() * rho
        )
        if np.any(self.mass <= 0):
            raise ValueError("Non-positive lumped mass")
        SoftPositionConstraint().apply_to(geom, 1.0)
        mat.apply_to(geom)
        obj = owner.scene.objects().create(name)
        self.slot, _ = obj.geometries().create(geom)
        owner.scene.animator().insert(obj, self.animate)

    def animate(self, info):
        verts = info.geo_slots()[0].geometry().vertices()
        flags = u.view(verts.find(u.builtin.is_constrained)).reshape(-1)
        flags.fill(0)
        for ids, aim, k in self.drives:
            flags[ids] = 1
            u.view(verts.find(u.builtin.aim_position)).reshape(-1, 3)[ids] = aim
            u.view(verts.find("strength_ratio")).reshape(-1)[ids] = (
                k * self.owner.h**2 / self.mass[ids]
            )

        fixed = verts.find(u.builtin.is_fixed).view().reshape(-1)
        self.owner.flags[self.name + "_fixed_count"] = int(np.count_nonzero(fixed))
        self.owner.flags[self.name + "_aimed_count"] = int(np.count_nonzero(flags))
        if self.bindings:
            raise RuntimeError("a grip binding is prohibited")
        if self.name == "cloth":
            self.owner.flags["rim_aimed_count"] = int(
                np.count_nonzero(flags[self.owner.sleeve_indices])
            )
            if (
                np.any(fixed)
                or self.owner.flags["rim_aimed_count"]
                or np.setdiff1d(np.flatnonzero(flags), self.owner.seam).size
            ):
                raise RuntimeError("direct guidance of the fabric is prohibited")
        elif np.any(flags) or not np.array_equal(
            np.flatnonzero(fixed), self.owner.fixed
        ):
            raise RuntimeError("a paw drive or additional pin is prohibited")

    def get_particles_pos(self):
        return torch.from_numpy(self.x)

    def get_particles_vel(self):
        return torch.from_numpy(self.v)

    def locked(self):
        return set()

    def update(self, transforms):
        self.drives = []
        if self.bindings:
            raise RuntimeError("Particle attachments are disabled")

    def retrieve(self, transforms, wrenches):
        geo = self.slot.geometry()
        new = geo.positions().view().reshape(-1, 3)
        self.v[:] = (new - self.x) / self.owner.h
        self.x[:] = new
        if not np.isfinite(new).all():
            raise FloatingPointError(self.name)
        for link, (ids, aim, k) in zip(self.bindings, self.drives):
            force = k * (new[ids] - aim)
            wrenches[link][0] += force.sum(axis=0)
            wrenches[link][1] += np.cross(aim - transforms[link][:3, 3], force).sum(
                axis=0
            )


class Pad:
    def __init__(self, owner, link, mat):
        self.idx = link.idx
        xml = ET.parse(PANDA / "panda.xml")
        self.offset, half = pad_box(xml, owner.cfg)
        self.half = half
        p = np.array(list(itertools.product([-1.0, 1.0], repeat=3))) * half
        cycle = [1, 3, 2, 6, 4, 5]
        t = np.array(
            [[0, i, j, 7] for i, j in zip(cycle, cycle[1:] + cycle[:1])], dtype=np.int32
        )
        neg = volumes(p, t) < 0
        t[neg] = t[neg][:, [0, 2, 1, 3]]
        geo = tetmesh(p, t)
        label_surface(geo)
        label_triangle_orient(geo)
        self.target(owner.transforms)
        u.view(geo.transforms())[0] = self.aim
        rho = 1000.0
        self.k = owner.cfg["pad_stiffness"]
        self.cov = np.diag(half**2 / 3)
        AffineBodyConstitution().apply_to(geo, kappa=1.0e9, mass_density=rho)
        ratio = self.k * owner.h**2 / (rho * np.prod(2 * half))
        SoftTransformConstraint().apply_to(geo, np.array([ratio, ratio]))
        u.view(geo.instances().find(u.builtin.external_kinetic))[:] = 1
        mat.apply_to(geo)
        obj = owner.scene.objects().create("pad_" + str(link.idx))
        self.slot, _ = obj.geometries().create(geo)
        owner.scene.animator().insert(obj, self.animate)

    def target(self, T):
        self.aim = T[self.idx].copy()
        self.aim[:3, 3] += self.aim[:3, :3] @ self.offset

    def animate(self, info):
        inst = info.geo_slots()[0].geometry().instances()
        u.view(inst.find(u.builtin.is_constrained))[:] = 1
        u.view(inst.find(u.builtin.aim_transform))[0] = self.aim

    def retrieve(self, transforms, wrenches):
        self.actual = self.slot.geometry().transforms().view()[0].copy()
        delta = self.actual - self.aim
        F = self.k * delta[:3, 3]
        # Torque from the translation lever and the local second moments.
        tau = np.cross(self.aim[:3, 3] - transforms[self.idx][:3, 3], F)
        tau += self.k * np.cross(self.aim[:3, :3].T, (delta[:3, :3] @ self.cov).T).sum(
            0
        )
        wrenches[self.idx][0] += F
        wrenches[self.idx][1] += tau
        return np.linalg.norm(delta[:3, 3])
