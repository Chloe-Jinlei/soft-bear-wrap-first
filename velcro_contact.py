"""Read-only mesh queries and contact gates from Bear Arms Scene."""

import hashlib

import numpy as np
import trimesh


DEFAULTS = {
    "strip_width_m": 0.04,
    "strip_inset_m": 0.0,
    "surface_signs": {"left": 1, "right": -1},
    "activation_distance_m": 0.005,
    "normal_angle_tolerance_deg": 35.0,
    "facing_tolerance_m": 0.001,
    "dwell_time_s": 0.08,
    "break_error_m": 0.015,
    "iterations_per_substep": 3,
    "max_correction_per_pass_m": 0.0003,
    "relaxation": 0.8,
    "break_dwell_time_s": 0.08,
}


def face_frames(triangles):
    tangent = triangles[:, 1] - triangles[:, 0]
    normal = np.cross(tangent, triangles[:, 2] - triangles[:, 0])
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    return np.stack([tangent, np.cross(normal, tangent), normal], axis=2)


class VelcroGeometry:
    """Pure geometry shared by the contact gate and independent inspection."""

    def __init__(self, points, faces, config=None):
        supplied = config or {}
        supplied = supplied.get("velcro", supplied)
        self.config = {**DEFAULTS, **supplied}
        self.config["surface_signs"] = {**DEFAULTS["surface_signs"], **supplied.get("surface_signs", {})}
        if any(value not in (-1, 1) for value in self.config["surface_signs"].values()):
            raise ValueError("Velcro surface signs must each be +1 or -1")
        if not (
            0 < self.config["activation_distance_m"] < self.config["break_error_m"]
            and self.config["dwell_time_s"] > 0
            and 0 < self.config["relaxation"] <= 1
        ):
            raise ValueError("Invalid velcro distance, dwell, detachment, or relaxation parameters")
        self.rest = np.asarray(points, dtype=float).copy()
        self.faces = np.asarray(faces, dtype=np.int32).copy()
        width = float(self.config["strip_width_m"])
        inset = float(self.config["strip_inset_m"])
        if not (
            np.isfinite(inset)
            and inset >= 0
            and np.isfinite(width)
            and width > 0
            and inset + width < np.ptp(self.rest[:, 0]) / 2
        ):
            raise ValueError(
                "Velcro inset must be nonnegative and inset plus width less than half the cloth length"
            )
        left_depth = self.rest[:, 0] - self.rest[:, 0].min()
        right_depth = self.rest[:, 0].max() - self.rest[:, 0]
        self.strips = {
            "left": np.flatnonzero((left_depth >= inset - 1e-9) & (left_depth <= inset + width + 1e-9)),
            "right": np.flatnonzero(
                (right_depth >= inset - 1e-9) & (right_depth <= inset + width + 1e-9)
            ),
        }
        self.strip_faces = {
            side: np.flatnonzero(np.isin(self.faces, nodes).all(1))
            for side, nodes in self.strips.items()
        }
        if any(not len(f) for f in self.strip_faces.values()):
            raise ValueError("Velcro strip contains no complete triangles at this mesh resolution")
        self.source_nodes = self.strips["left"]
        self.target_face_ids = self.strip_faces["right"]
        self.target_faces = self.faces[self.target_face_ids]
        incident = [
            self.strip_faces["left"][np.any(self.faces[self.strip_faces["left"]] == v, axis=1)]
            for v in self.source_nodes
        ]
        width = max(map(len, incident))
        self.incident_faces = np.zeros((len(incident), width), dtype=int)
        self.incident_valid = np.zeros((len(incident), width), bool)
        for k, ids in enumerate(incident):
            self.incident_faces[k, : len(ids)] = ids
            self.incident_valid[k, : len(ids)] = True
        self.area_weight = np.zeros(len(points))
        patch_tri = self.rest[self.faces[self.strip_faces["left"]]]
        patch_area = (
            np.linalg.norm(
                np.cross(patch_tri[:, 1] - patch_tri[:, 0], patch_tri[:, 2] - patch_tri[:, 0]), axis=1
            )
            / 2
        )
        np.add.at(
            self.area_weight, self.faces[self.strip_faces["left"]].ravel(), np.repeat(patch_area / 3, 3)
        )
        self.topology_sha256 = hashlib.sha256(self.rest.tobytes() + self.faces.tobytes()).hexdigest()

    def candidates(self, points):
        """Measure distance, facing and alignment without moving any particle."""
        points = np.asarray(points, dtype=float)
        # A folded strip can place several triangles near one hook vertex.
        # The nearest triangle may face away while another is in valid contact.
        # Enumerate this small strip patch instead of discarding such contacts.
        source = points[self.source_nodes]
        target_triangles = points[self.target_faces]
        incident_normals = (
            face_frames(points[self.faces])[:, :, 2][self.incident_faces]
            * self.config["surface_signs"]["left"]
        )
        nb = face_frames(target_triangles)[:, :, 2] * self.config["surface_signs"]["right"]
        count_a, count_b = len(source), len(target_triangles)
        all_closest = trimesh.triangles.closest_point(
            np.tile(target_triangles, (count_a, 1, 1)), np.repeat(source, count_b, axis=0)
        ).reshape(count_a, count_b, 3)
        diff = source[:, None] - all_closest
        all_distance = np.linalg.norm(diff, axis=2)
        dots = np.einsum("aki,bi->abk", incident_normals, nb)
        gaps = np.einsum("aki,abi->abk", incident_normals, -diff)
        gb = np.einsum("bi,abi->ab", nb, diff)
        source_valid = self.incident_valid[:, None, :]
        source_facing = (
            source_valid
            & (dots <= -np.cos(np.deg2rad(self.config["normal_angle_tolerance_deg"])))
            & (gaps >= -self.config["facing_tolerance_m"])
        )
        choices = np.argmin(
            np.where(
                np.where(source_facing.any(2)[..., None], source_facing, source_valid), dots, np.inf
            ),
            axis=2,
        )
        all_dot = np.take_along_axis(dots, choices[..., None], axis=2)[..., 0]
        ga = np.take_along_axis(gaps, choices[..., None], axis=2)[..., 0]
        facing = all_dot <= -np.cos(np.deg2rad(self.config["normal_angle_tolerance_deg"]))
        facing &= np.minimum(ga, gb) >= -self.config["facing_tolerance_m"]
        valid = facing & (all_distance <= self.config["activation_distance_m"])
        feedback = (
            (all_dot < 0)
            & (np.minimum(ga, gb) >= -self.config["facing_tolerance_m"])
            & (all_distance < 0.08)
        )
        preferred = np.where(
            valid.any(1)[:, None],
            valid,
            np.where(feedback.any(1)[:, None], feedback, np.ones_like(valid)),
        )
        angle_error = np.maximum(
            0,
            np.arccos(np.clip(-all_dot, -1, 1)) - np.deg2rad(self.config["normal_angle_tolerance_deg"]),
        )
        cost = all_distance + np.where(valid.any(1)[:, None], 0, 0.03 * angle_error)
        local_face = np.argmin(np.where(preferred, cost, np.inf), axis=1)
        closest = all_closest[np.arange(count_a), local_face]
        distance = all_distance[np.arange(count_a), local_face]
        tri = points[self.target_faces[local_face]]
        bary = trimesh.triangles.points_to_barycentric(tri, closest)
        bary = np.clip(bary, 0.0, 1.0)
        bary /= bary.sum(1, keepdims=True)
        frames = face_frames(tri)
        incident_choice = choices[np.arange(count_a), local_face]
        normal_a = incident_normals[np.arange(count_a), incident_choice]
        source_face_ids = self.incident_faces[np.arange(count_a), incident_choice]
        normal_b = frames[:, :, 2] * self.config["surface_signs"]["right"]
        difference = points[self.source_nodes] - closest
        alignment = np.einsum("ij,ij->i", normal_a, normal_b)
        facing_a = np.einsum("ij,ij->i", normal_a, -difference)
        facing_b = np.einsum("ij,ij->i", normal_b, difference)
        accepted = distance <= self.config["activation_distance_m"]
        accepted &= alignment <= -np.cos(np.deg2rad(self.config["normal_angle_tolerance_deg"]))
        accepted &= np.minimum(facing_a, facing_b) >= -self.config["facing_tolerance_m"]
        return {
            "source_nodes": self.source_nodes,
            "source_face_ids": source_face_ids,
            "target_nodes": self.target_faces[local_face],
            "target_face_ids": self.target_face_ids[local_face],
            "barycentric": bary,
            "local_offsets": np.einsum("nji,nj->ni", frames, difference),
            "distance_m": distance,
            "normal_dot": alignment,
            "source_active_normals": normal_a,
            "target_active_normals": normal_b,
            "source_facing_gap_m": facing_a,
            "target_facing_gap_m": facing_b,
            "accepted": accepted,
        }

    def errors(self, positions, bonds):
        if not bonds:
            return np.empty(0)
        sources = np.array([b["source_node"] for b in bonds])
        targets = np.array([b["target_nodes"] for b in bonds])
        bary = np.array([b["barycentric"] for b in bonds])
        offsets = np.array([b["local_offset_m"] for b in bonds])
        tri = np.asarray(positions)[targets]
        target_points = (tri * bary[..., None]).sum(1)
        target_points += np.einsum("nij,nj->ni", face_frames(tri), offsets)
        return np.linalg.norm(np.asarray(positions)[sources] - target_points, axis=1)
