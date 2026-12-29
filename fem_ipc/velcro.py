"""Contact-gated, moving two-sided Velcro targets for a pyuipc cloth.

The PBD implementation supplies the geometric eligibility tests. In pyuipc
1.0.1 stitches are assembled at world initialization. Here a *new* bond is
instead a moving local vertex-triangle pair. Its target positions are split
over both strips using inverse lumped FEM masses and passed to the IPC solve
as SoftPositionConstraint aims. This is a lagged penalty approximation:
the implicit solve is free to deviate from the targets. It does not implement
an implicit stitch Hessian or calibrated peel forces.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from velcro_contact import VelcroGeometry, face_frames


class Velcro:
    def __init__(self, points, faces, cfg):
        self.geometry = g = VelcroGeometry(points, faces, cfg)
        self.config = g.config
        self.enabled = True  # disables only new bonds when set to False
        self.bonds = []
        self.pending = {}
        self.time_s = None
        self._x = g.rest.copy()
        self._dx = np.zeros_like(self._x)
        self._minimum = None
        self._candidates = 0
        self._active = []
        self._error = np.empty(0)
        # Constant density and thickness cancel from every ratio below.
        tr = g.rest[g.faces]
        area = np.linalg.norm(np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]), axis=1) / 2
        self._mass = np.bincount(g.faces.ravel(), weights=np.repeat(area / 3, 3), minlength=len(g.rest))
        if np.any(self._mass <= 0):
            raise ValueError("Velcro requires positive vertex areas")
        self.description = {
            "model": "contact-gated two-sided lagged soft position targets on FEM cloth",
            "activation_distance_m": self.config["activation_distance_m"],
            "dwell_time_s": self.config["dwell_time_s"],
            "break_error_m": self.config["break_error_m"],
            "local_activation_gap_preserved": True,
            "force_or_peel_strength_calibrated": False,
        }

    @property
    def active_bonds(self):
        return len(self._active)

    def _activate(self, x, now):
        g, cfg = self.geometry, self.config
        self._candidates = 0
        self._minimum = None
        if not self.enabled or len(self.bonds) == len(g.source_nodes):
            self.pending.clear()
            return
        # Conservative strip broad phase; no dwell credit across separated frames.
        a, b = x[g.source_nodes], x[g.strips["right"]]
        r = cfg["activation_distance_m"]
        if np.any((a.max(0) + r < b.min(0)) | (b.max(0) + r < a.min(0))):
            self.pending.clear()
            return
        c = g.candidates(x)
        self._minimum = float(c["distance_m"].min())
        accepted = np.flatnonzero(c["accepted"])
        self._candidates = len(accepted)
        used = {bond["source_node"] for bond in self.bonds}
        pending = {}
        for k in accepted:
            src = int(c["source_nodes"][k])
            if src in used:
                continue
            start = self.pending.get(src, now)
            if now - start < cfg["dwell_time_s"] - 1.0e-9:
                pending[src] = start
                continue
            self.bonds.append(
                dict(
                    id=len(self.bonds),
                    active=True,
                    activation_time_s=now,
                    continuous_contact_start_s=start,
                    dwell_s=now - start,
                    activation_distance_m=float(c["distance_m"][k]),
                    activation_normal_dot=float(c["normal_dot"][k]),
                    source_node=src,
                    target_nodes=c["target_nodes"][k].tolist(),
                    target_face_id=int(c["target_face_ids"][k]),
                    source_active_face_id=int(c["source_face_ids"][k]),
                    source_active_normal=c["source_active_normals"][k].tolist(),
                    target_active_normal=c["target_active_normals"][k].tolist(),
                    barycentric=c["barycentric"][k].tolist(),
                    local_offset_m=c["local_offsets"][k].tolist(),
                    source_facing_gap_m=float(c["source_facing_gap_m"][k]),
                    target_facing_gap_m=float(c["target_facing_gap_m"][k]),
                )
            )
        self.pending = pending

    def update(self, x, time_s, dt):
        """Observe each committed cloth state once, before advancing by dt."""
        x = np.asarray(x, dtype=float)
        now = float(time_s)
        if x.shape != self._x.shape or dt <= 0 or not np.isfinite(now):
            raise ValueError("Invalid cloth state or time")
        elapsed = dt if self.time_s is None else now - self.time_s
        if elapsed < -1.0e-9:
            raise ValueError("Velcro time ran backwards")
        gap = elapsed > dt * 1.5 + 1.0e-9
        if gap:
            self.pending.clear()
            for bond in self._active:
                bond.pop("over_error_since_s", None)
        if self.time_s is None or gap:
            self._dx.fill(0.0)
        elif elapsed > 1.0e-9:
            self._dx[:] = (x - self._x) * (dt / elapsed)
        self._x[:] = x
        self.time_s = now
        self._activate(x, now)
        self._active = [b for b in self.bonds if b["active"]]
        self._error = self.geometry.errors(x, self._active)
        for b, error in zip(self._active, self._error):
            if error <= self.config["break_error_m"]:
                b.pop("over_error_since_s", None)
            elif (
                now - b.setdefault("over_error_since_s", now)
                >= self.config["break_dwell_time_s"] - 1.0e-9
            ):
                b.update(
                    active=False,
                    detected_broken_at_time_s=now,
                    break_reason="sustained local separation in committed states",
                )
        if any(not b["active"] for b in self._active):
            self._active = [b for b in self._active if b["active"]]
            self._error = self.geometry.errors(x, self._active)
        return {
            "active_bonds": self.active_bonds,
            "max_bond_error_m": float(self._error.max(initial=0.0)),
        }

    def targets(self, x, locked=None):
        """Return (ids, positions) for the next IPC substep, excluding gripped ids."""
        if not self._active:
            return np.empty(0, dtype=np.int32), np.empty((0, 3))
        x = np.asarray(x, dtype=float)
        ids = np.array([[b["source_node"], *b["target_nodes"]] for b in self._active])
        bary = np.array([b["barycentric"] for b in self._active])
        offset = np.array([b["local_offset_m"] for b in self._active])
        # Predict free translation so the seam can travel with the cloth.
        pred = x + self._dx
        tri = pred[ids[:, 1:]]
        aim = (tri * bary[..., None]).sum(1) + np.einsum("nij,nj->ni", face_frames(tri), offset)
        error = pred[ids[:, 0]] - aim
        weights = np.column_stack((np.ones(len(ids)), -bary))
        inv = 1.0 / self._mass
        if locked is not None and len(locked):
            inv[np.asarray(list(locked), dtype=int)] = 0.0
        w = inv[ids] * weights
        denom = (w * weights).sum(1)
        coeff = w / np.maximum(denom[:, None], 1.0e-20)
        use = np.abs(w) > 1.0e-12
        count = np.bincount(ids[use], minlength=len(x))
        # A shared factor per bond keeps the two free sides' mass-weighted
        # target corrections balanced even when limiting corrections.
        bound = (np.abs(coeff) * count[ids]).max(1) * np.linalg.norm(error, axis=1)
        scale = np.minimum(
            self.config["relaxation"],
            self.config["max_correction_per_pass_m"] / np.maximum(bound, 1.0e-20),
        )
        scale /= np.maximum(np.where(use, count[ids], 0).max(1), 1)
        corr = -coeff[..., None] * (scale[:, None] * error)[:, None, :]
        np.add.at(pred, ids.ravel(), corr.reshape(-1, 3))
        selected = np.flatnonzero(count).astype(np.int32)
        return selected, pred[selected]

    def metrics(self, positions=None):
        errors = self._error if positions is None else self.geometry.errors(positions, self._active)
        src = [b["source_node"] for b in self._active]
        return {
            **self.description,
            "active_bonds": len(src),
            "total_activated": len(self.bonds),
            "broken_bonds": len(self.bonds) - len(src),
            "activation_events": deepcopy(self.bonds),
            "max_bond_error_m": float(errors.max(initial=0.0)),
            "mean_bond_error_m": float(errors.mean()) if len(errors) else 0.0,
            "latest_contact_candidates": self._candidates,
            "minimum_strip_vertex_to_face_distance_m": self._minimum,
            "bonded_hook_vertex_area_m2": float(self.geometry.area_weight[src].sum()),
            "bonded_width_span_m": float(np.ptp(self.geometry.rest[src, 1])) if src else 0.0,
        }

    def dump(self):
        return {
            "time_s": self.time_s,
            "enabled": self.enabled,
            "bonds": deepcopy(self.bonds),
            "pending": dict(self.pending),
            "topology_sha256": self.geometry.topology_sha256,
            "config": self.config,
        }
