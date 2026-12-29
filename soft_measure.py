"""Pickup and mirrored strip metrics from the strict Panda audit in the parent project.

Accept frame columns in memory. Grasp and alignment thresholds are unchanged.
"""

import csv

import numpy as np

from validation.check_velcro_alignment import strip_grid
from velcro_contact import VelcroGeometry, face_frames

SIDES = ("left", "right")


def write_table(path, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def index_of(valid):
    ids = np.flatnonzero(valid)
    return int(ids[0]) if len(ids) else None


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if (n < 1e-14).any():
        raise ValueError("Degenerate local tangent or normal")
    return v / n


def dot(a, b):
    return np.sum(a * b, axis=-1)


def pickup(data, rows, rest, config):
    t, cloth, pads = data["time"], data["cloth"], data["pads"]
    bottom = config["table"]["height"]
    half = np.broadcast_to(data["pad_half"], (4, 3))
    height = (cloth[:, :, 2] - bottom) * 1e3
    radius = config["ipc"]["full_thickness"] * 500
    gate = config["ipc"]["contact_distance"] * 1e3 + radius
    hmin = height.min(1)
    hmax = height.max(1)
    initial_xy = cloth[0, :, :2]
    initial_center = initial_xy.mean(0)
    local = rest[:, :2] - rest[:, :2].mean(0)
    u, _, vt = np.linalg.svd(local.T @ (initial_xy - initial_center))
    rot = u @ vt
    flat_error = np.linalg.norm(local @ rot + initial_center - initial_xy, axis=1) * 1e3
    footprint = np.array(config["table"]["size"][:2]) / 2 - np.abs(initial_xy)
    support = ((height >= 0) & (height <= gate + 1.0e-5)).mean(1)
    onset = index_of(support >= 0.9)
    above = hmin > gate + 1.0e-5
    pad_height = (pads[:, :, 2, 3] - bottom) * 1e3
    pad_low = pad_height - (np.abs(pads[:, :, 2, :3]) * half[None]).sum(2) * 1e3
    tip_z = pad_height.reshape(len(t), 2, 2).mean(2)

    def column(name):
        return np.asarray(rows[name], dtype=float)

    def state(name):
        return np.asarray(rows[name], dtype=bool)

    def time(i):
        return float(t[i]) if i is not None else None

    np.testing.assert_allclose(hmin, column("cloth_min_height_mm"), atol=1.0e-5)
    load = [state(side + "_loaded_pinch") for side in SIDES]
    both = load[0] & load[1]
    first_both = index_of(both)
    first_lift = index_of(data["phase"] == "lift")
    closed = first_lift - 1 if first_lift is not None and first_lift > 0 else None
    off = index_of(above & both & (t >= t[onset])) if onset is not None else None
    raised = index_of(both & (hmin > hmin[0] + 10))
    checks = {
        "initial_horizontal_and_undistorted": bool(
            np.ptp(height[0]) <= 0.001 and flat_error.max() <= 0.001
        ),
        "initial_above_table_footprint": bool(
            footprint.min() >= -1.0e-6 and hmin[0] >= 0
        ),
        "initially_ungrasped": bool(not load[0][0] and not load[1][0]),
    }
    hand = {}
    contacts = []
    for j, side in enumerate(SIDES):
        ids = [2 * j, 2 * j + 1]
        gaps = np.column_stack([column(f"box_{i}_cloth_gap_mm") for i in ids])
        touch = index_of(gaps.min(1) <= gate + 1.0e-5)
        loaded = index_of(load[j])
        start_clearance = pad_low[0, ids].min() - hmax[0]
        down = tip_z[0, j] - tip_z[touch, j] if touch is not None else None
        opening = column(side + "_jaw_opening_mm")
        # Table drag can produce opposing forces before the two fingers
        # have gathered the pleat. Keep this separate from the lifting pose.
        widest = opening[: closed + 1].max() if closed is not None else None
        closure = widest - opening[closed] if closed is not None else None
        centers = pads[:, :, :3, 3][:, ids]
        axis = unit(centers[:, 1] - centers[:, 0])
        projected = np.abs(np.einsum("tijk,tj->tik", pads[:, ids, :3, :3], axis))
        clearance = (
            dot(centers[:, 1] - centers[:, 0], axis)
            - (projected * half[ids]).sum((1, 2))
        ) * 1e3
        loads = np.column_stack([column(f"box_{k}_outward_N") for k in ids])

        def at(index, opening=opening, clearance=clearance, loads=loads, j=j):
            if index is None:
                return None
            return {
                "time_s": time(index),
                "joint_opening_mm": opening[index],
                "projected_pad_gap_mm": clearance[index],
                "outward_loads_N": loads[index].tolist(),
                "loaded": bool(load[j][index]),
            }

        if touch is not None:
            contacts.append(touch)
        checks[side + "_descends_from_above"] = bool(
            start_clearance > 0
            and touch is not None
            and touch > 0
            and down > 0
            and loaded is not None
            and touch <= loaded
        )
        checks[side + "_closes_to_loaded_pinch"] = bool(
            closure is not None and closure > 0 and load[j][closed] and loaded <= closed
        )
        hand[side] = {
            "initial_lowest_pad_above_highest_cloth_mm": start_clearance,
            "initial_mean_pad_height_mm": tip_z[0, j],
            "first_pad_contact_s": time(touch),
            "first_opposed_load_s": time(loaded),
            "descent_to_contact_mm": down,
            "minimum_pad_height_before_lift_mm": pad_low[: closed + 1, ids].min()
            if closed is not None
            else None,
            "maximum_opening_before_lift_mm": widest,
            "closing_travel_mm": closure,
            "last_grasp_state": at(closed),
            "first_clearance_state": at(off),
            "raised_state": at(raised),
        }
    checks["table_support_before_grasp"] = bool(
        contacts and onset is not None and onset <= min(contacts)
    )
    continuous = int(np.flatnonzero(~above)[-1]) + 1 if not above.all() else 0
    fully_off = continuous if continuous < len(t) else None
    checks["lifted_clear_in_both_grippers"] = bool(
        off is not None
        and raised is not None
        and first_lift is not None
        and first_both < first_lift <= off <= raised
    )
    checks["stays_clear_after_lift"] = bool(
        fully_off is not None and raised is not None and fully_off <= raised
    )
    return {
        "method": "Measured from the cloth midsurface, actual pad corners, logged finger joint widths and panda_audit force/contact tests. Horizontal and in-plane shape tolerances are 0.001 mm. Support means at least 90% of nodes lie within the table contact band before the first pad contact. Lift requires both sides loaded with all nodes outside the band and a rise of the lowest point by more than 10 mm.",
        "checks": checks,
        "passed": all(checks.values()),
        "initial_min_height_mm": hmin[0],
        "initial_max_height_mm": hmax[0],
        "initial_height_span_mm": np.ptp(height[0]),
        "initial_max_planar_fit_error_mm": flat_error.max(),
        "initial_min_inset_from_table_boundary_mm": float(footprint.min() * 1e3),
        "table_contact_band_mm": gate,
        "initial_supported_fraction": support[0],
        "first_table_support_s": time(onset),
        "maximum_supported_fraction_through_first_contact": support[
            : min(contacts) + 1
        ].max()
        if contacts
        else support.max(),
        "hands": hand,
        "first_simultaneous_opposed_load_s": time(first_both),
        "first_lift_command_s": time(first_lift),
        "first_bimanual_clearance_s": time(off),
        "first_bimanual_lift_over_10mm_s": time(raised),
        "sustained_off_table_from_s": time(fully_off),
        "max_lowest_cloth_height_while_both_gripping_mm": hmin[both].max()
        if both.any()
        else None,
        "min_cloth_height_after_sustained_liftoff_mm": hmin[fully_off:].min()
        if fully_off is not None
        else None,
    }


def normals(points, mesh, grid, sign):
    """Area-weighted oriented strip normals, restricted to complete strip triangles."""
    local = np.full(points.shape[1], -1, dtype=int)
    local[grid.ravel()] = np.arange(grid.size)
    f = local[mesh]
    f = f[(f >= 0).all(1)]
    strip = points[:, grid.ravel()]
    triangles = strip[:, f]
    area = np.cross(
        triangles[:, :, 1] - triangles[:, :, 0], triangles[:, :, 2] - triangles[:, :, 0]
    )
    normal = np.zeros_like(strip)
    for corners, vector in zip(f, area.transpose(1, 0, 2), strict=True):
        normal[:, corners] += vector[:, None]
    return unit(normal.reshape(len(points), *grid.shape, 3)) * sign


def registration(
    data, geometry, config, audit_velcro, start_indices, out, release_s=None
):
    p, f = geometry["points"], geometry["faces"]
    params = config["velcro"]
    (left, right), grid = strip_grid(p, f, params)
    if left.shape != (17, 4):
        raise ValueError("Unexpected strip discretization")
    q = data["cloth"]
    t, phase, active = data["time"], data["phase"], data["bonds"]
    xl, xr = q[:, left], q[:, right]
    # Compare mirrored material coordinates in the local tangent plane
    # of the right strip, retaining its separation normal to that plane.
    signs = params["surface_signs"]
    nl = normals(q, f, left, signs["left"])
    nr = normals(q, f, right, signs["right"])
    along = np.gradient(xr, axis=1)
    along = unit(along - dot(along, nr)[..., None] * nr)
    across = unit(np.cross(nr, along)) * signs["right"]
    delta = (xl - xr) * 1e3
    normal = dot(delta, nr)
    lateral = dot(delta, across)
    longitudinal = dot(delta, along)
    tangential = np.hypot(lateral, longitudinal)
    total = np.linalg.norm(delta, axis=-1)
    np.testing.assert_allclose(total, np.hypot(tangential, normal), atol=1e-8)
    angle = np.rad2deg(np.arccos(np.clip(-dot(nl, nr), -1, 1)))
    z = delta[..., 2]
    dz = z.mean(2)
    distance_limit = params["activation_distance_m"] * 1e3
    facing_limit = params["facing_tolerance_m"] * 1e3
    pair_geometry = (
        (total <= distance_limit)
        & (angle <= params["normal_angle_tolerance_deg"])
        & (normal >= -facing_limit)
        & (dot(-delta, nl) >= -facing_limit)
    )
    mask = data["bond_mask"][:, left].astype(bool)
    bonds_per_row = mask.sum(2)
    np.testing.assert_array_equal(bonds_per_row.sum(1), active)
    tags = {
        "frame": np.arange(len(t)),
        "time_s": t,
        "phase": phase,
        "active_bonds": active,
        "active_rows": (bonds_per_row > 0).sum(1),
        "fully_bonded_rows": (bonds_per_row == 4).sum(1),
        "pair_geometry_count": pair_geometry.sum((1, 2)),
        "mean_abs_row_dz_mm": np.abs(dz).mean(1),
        "max_abs_row_dz_mm": np.abs(dz).max(1),
        "max_abs_node_dz_mm": np.abs(z).max((1, 2)),
        "mean_tangential_mm": tangential.mean((1, 2)),
        "max_tangential_mm": tangential.max((1, 2)),
        "mean_abs_normal_mm": np.abs(normal).mean((1, 2)),
        "max_abs_normal_mm": np.abs(normal).max((1, 2)),
        "mean_3d_distance_mm": total.mean((1, 2)),
        "max_3d_distance_mm": total.max((1, 2)),
        "max_pair_angle_deg": angle.max((1, 2)),
    }
    write_table(out / "alignment-history.csv", tags)
    np.savez_compressed(
        out / "alignment-100hz.npz",
        time_s=t,
        left_nodes=left,
        right_nodes=right,
        active=mask,
        geometry_ok=pair_geometry,
        left_minus_right_mm=delta,
        normal_mm=normal,
        along_mm=longitudinal,
        across_mm=lateral,
        angle_deg=angle,
    )
    off = int(np.argmin(np.abs(t - release_s))) if release_s is not None else None
    after = None
    if off is not None:
        rr, cc = np.indices(left.shape)
        write_table(
            out / "alignment-release.csv",
            {
                "time_s": np.repeat(t[off], left.size),
                "row": rr.ravel() + 1,
                "column": cc.ravel() + 1,
                "left_node": left.ravel(),
                "right_node": right.ravel(),
                "active": mask[off].ravel(),
                "geometry_ok": pair_geometry[off].ravel(),
                "pair_distance_3d_mm": total[off].ravel(),
                "dz_mm": z[off].ravel(),
                "tangential_mm": tangential[off].ravel(),
                "angle_deg": angle[off].ravel(),
            },
        )
        after = {
            "release": {k: v[off] for k, v in tags.items()},
            "frames": len(t) - off,
            "duration_s": t[-1] - t[off],
            "minimum_active_sites": int(active[off:].min()),
            "minimum_corresponding_pairs_in_tolerance": int(
                tags["pair_geometry_count"][off:].min()
            ),
            "all_pairs_in_tolerance_frames": int(
                pair_geometry[off:].all(axis=(1, 2)).sum()
            ),
            "largest_mirrored_node_distance_mm": float(total[off:].max()),
        }
    gate = VelcroGeometry(p, f, params)
    current = gate.candidates(q[-1])
    eligible = np.zeros(len(p), bool)
    eligible[current["source_nodes"]] = current["accepted"]
    record = {
        b["source_node"]: b
        for b in audit_velcro["model"]["activation_events"]
        if b["active"]
    }
    if set(record) != set(left[mask[-1]].tolist()):
        raise ValueError("Logged bonds and recomputed attachment IDs disagree")
    actual = []
    for i in left.ravel():
        if i not in record:
            actual.append([""] * 9)
            continue
        b = record[i]
        ids = np.array(b["target_nodes"])
        weights = np.array(b["barycentric"])
        rest_hit = weights @ p[ids]
        tri = q[-1, ids]
        frame = face_frames(tri[None])[0]
        diff = frame.T @ (q[-1, i] - weights @ tri)
        error = (diff - np.array(b["local_offset_m"])) * 1e3
        actual.append(
            [
                b["target_face_id"],
                b["activation_time_s"],
                (p[i, 1] - rest_hit[1]) * 1e3,
                ((p[i, 0] - p[:, 0].min()) - (p[:, 0].max() - rest_hit[0])) * 1e3,
                np.linalg.norm(diff) * 1e3,
                diff[2] * 1e3,
                np.linalg.norm(error[:2]),
                error[2],
                np.linalg.norm(error),
            ]
        )
    rr, cc = np.indices(left.shape)
    point = {
        "row": rr.ravel() + 1,
        "column": cc.ravel() + 1,
        "left_node": left.ravel(),
        "right_node": right.ravel(),
        "material_y_mm": p[left.ravel(), 1] * 1e3,
        "material_depth_mm": (p[left.ravel(), 0] - p[:, 0].min()) * 1e3,
        "pair_dx_mm": delta[-1, ..., 0].ravel(),
        "pair_dy_mm": delta[-1, ..., 1].ravel(),
        "pair_dz_mm": z[-1].ravel(),
        "pair_distance_3d_mm": total[-1].ravel(),
        "pair_normal_mm": normal[-1].ravel(),
        "pair_tangent_along_mm": longitudinal[-1].ravel(),
        "pair_tangent_across_mm": lateral[-1].ravel(),
        "pair_tangent_mm": tangential[-1].ravel(),
        "pair_opposing_angle_deg": angle[-1].ravel(),
        "pair_geometry_ok": pair_geometry[-1].ravel(),
        "any_triangle_eligible_now": eligible[left.ravel()],
        "actually_bonded": mask[-1].ravel(),
    }
    fields = [
        "bond_face",
        "bond_start_s",
        "bond_material_dy_mm",
        "bond_material_depth_error_mm",
        "bond_distance_mm",
        "bond_signed_normal_mm",
        "bond_target_tangent_error_mm",
        "bond_target_normal_error_mm",
        "bond_target_error_mm",
    ]
    point.update(zip(fields, zip(*actual, strict=True), strict=True))
    write_table(out / "alignment-points.csv", point)
    row = {
        "row": np.arange(1, len(left) + 1),
        "material_y_mm": p[left[:, 0], 1] * 1e3,
        "active_bonds": bonds_per_row[-1],
        "pair_geometry_count": pair_geometry[-1].sum(1),
        "left_mean_height_mm": xl[-1, :, :, 2].mean(1) * 1e3,
        "right_mean_height_mm": xr[-1, :, :, 2].mean(1) * 1e3,
        "mean_dz_mm": dz[-1],
        "max_abs_dz_mm": np.abs(z[-1]).max(1),
        "mean_tangential_mm": tangential[-1].mean(1),
        "max_tangential_mm": tangential[-1].max(1),
        "mean_signed_normal_mm": normal[-1].mean(1),
        "max_abs_normal_mm": np.abs(normal[-1]).max(1),
        "mean_3d_distance_mm": total[-1].mean(1),
        "max_3d_distance_mm": total[-1].max(1),
    }
    write_table(out / "alignment-rows.csv", row)

    def sample(i):
        return {k: v[i] for k, v in tags.items()}

    survey = {}
    for tol in (0.001, 0.1, 0.5, 1.0, 2.0, 5.0):
        ok = tangential[-1] <= tol
        survey[f"{tol:g}"] = {
            "rows_with_mean_height_error_within_tolerance": int(
                (np.abs(dz[-1]) <= tol).sum()
            ),
            "nodes_with_height_error_within_tolerance": int(
                (np.abs(z[-1]) <= tol).sum()
            ),
            "nodes_with_tangential_error_within_tolerance": int(ok.sum()),
            "pairs_also_meeting_geometry": int((ok & pair_geometry[-1]).sum()),
        }
    checkpoints = {
        f"{phase[j]}_end_{j}": sample(j)
        for j in np.r_[start_indices[1:] - 1, len(t) - 1]
    }
    return {
        "method": "Pair left and right nodes by identical material Y and mirrored depth from the cut edges. Use left minus right, in millimetres. Decompose against the area-weighted active normal at the right node, the projected tangent towards increasing material Y, and its perpendicular towards increasing strip depth. Signed normal separation includes the physical gap.",
        "scope": "pair_geometry_ok compares corresponding node distances and nodal facing to the original limits, without dwell. Actual bonding instead uses eligible left-node to right-triangle contact, dwell and break rules. The persistent attachment can be to a different material coordinate. Bond target errors are relative to the stored local activation offset.",
        "indexing": "Rows 1 through 17 follow material Y. Columns 1 through 4 start at the free edge. Mesh element and frame indices are zero based. Empty bond values denote unbonded source sites.",
        "geometry": grid,
        "original_limits": params,
        "final": sample(-1),
        "free_observation": after,
        "rows_without_any_bond": (np.flatnonzero(bonds_per_row[-1] == 0) + 1).tolist(),
        "final_17_rows_each_with_at_least_one_bond": bool(
            (bonds_per_row[-1] > 0).all()
        ),
        "final_68_source_nodes_all_bonded": bool(mask[-1].all()),
        "final_68_corresponding_pairs_meet_geometry": bool(pair_geometry[-1].all()),
        "final_source_nodes_eligible_for_some_triangle": int(eligible.sum()),
        "final_min_signed_normal_mm": normal[-1].min(),
        "final_max_signed_normal_mm": normal[-1].max(),
        "final_max_abs_tangent_along_mm": np.abs(longitudinal[-1]).max(),
        "final_max_abs_tangent_across_mm": np.abs(lateral[-1]).max(),
        "final_diagnostic_tolerances_mm": survey,
        "phase_end_states": checkpoints,
    }
