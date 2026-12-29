"""Check Panda visual meshes against the recorded bear surface and cloth midsurface.

Use the repository Python dependencies, including libigl with CGAL bindings, on Linux.
python validation/check_robot.py --root . --output build/robot.json --workers 6
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from igl.copyleft.cgal import intersect_other


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def triangle_bounds(vertices, faces):
    triangles = vertices[faces]
    lo = np.minimum(np.minimum(triangles[:, 0], triangles[:, 1]), triangles[:, 2])
    hi = np.maximum(np.maximum(triangles[:, 0], triangles[:, 1]), triangles[:, 2])
    return lo, hi, lo.min(0), hi.max(0)


def overlapping_boxes(mn, mx, lo, hi):
    return np.flatnonzero(
        (mn[:, 0] <= hi[0])
        & (mx[:, 0] >= lo[0])
        & (mn[:, 1] <= hi[1])
        & (mx[:, 1] >= lo[1])
        & (mn[:, 2] <= hi[2])
        & (mx[:, 2] >= lo[2])
    )


def visual_meshes(m):
    # Same vertex stream as Renderer.__init__, indexed so each triangle occurs once.
    for g in np.flatnonzero(m.geom_group == 2):
        j = m.geom_dataid[g]
        if j < 0 or m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"Visual geom {g} is not a mesh")
        fv, vv = m.mesh_faceadr[j], m.mesh_vertadr[j]
        f = m.mesh_face[fv : fv + m.mesh_facenum[j]].astype(np.int64)
        v = m.mesh_vert[vv : vv + m.mesh_vertnum[j]].astype(float)
        r = Rotation.from_quat(m.geom_quat[g, [1, 2, 3, 0]]).as_matrix()
        offset = m.geom_pos[g]
        mesh_name = m.mesh(j).name
        if mesh_name in ("finger_0", "finger_1"):
            v = (adjust(mesh_name, v @ r.T + offset) - offset) @ r
        v = v.astype(np.float32)
        if not np.isfinite(v).all() or not len(f):
            raise ValueError(f"Invalid visual mesh {mesh_name}")
        lo, hi = v.astype(float).min(0), v.astype(float).max(0)
        yield m.geom_bodyid[g], (lo + hi) / 2, (hi - lo) / 2, mesh_name, v, f, r, offset


def frame(i):
    targets = []
    b = data["bear_positions"][i]
    bear = skin(b)
    if not np.array_equal(bear, b):
        raise ValueError(
            "Expected the render surface to match the tetrahedral boundary"
        )
    for name, pts, fac in (
        ("cloth", data["cloth_positions"][i].astype(float), cloth),
        ("bear", bear.astype(float), bfaces),
    ):
        targets.append((name, pts, fac, *triangle_bounds(pts, fac)))
    rows = []
    for side, (base, r) in bases.items():
        state.qpos[:] = data[side + "_qpos"][i]
        mj.mj_kinematics(model, state)
        for body, mid, half, mesh_id, v, f, local_R, offset in parts:
            body_R = state.xmat[body].reshape(3, 3)
            rot = (r @ body_R @ local_R).astype(np.float32)
            shift = (base + r @ (state.xpos[body] + body_R @ offset)).astype(np.float32)
            center = rot @ mid + shift
            ext = np.abs(rot) @ half
            # Pad only the broad phase to retain candidates under float32 rounding.
            lo, hi = center - ext - 1e-5, center + ext + 1e-5
            world = None
            for target, pts, fac, mn, mx, bl, bh in targets:
                if np.any(hi < bl) or np.any(lo > bh):
                    continue
                ids = overlapping_boxes(mn, mx, lo, hi)
                if not len(ids):
                    continue
                if world is None:
                    world = (v @ rot.T + shift).astype(float)
                pairs = intersect_other(world, f, pts, fac[ids], True)[0]
                if len(pairs):
                    rows.append(
                        dict(
                            frame=i,
                            time_s=float(data["time_s"][i]),
                            phase=str(data["phase"][i]),
                            side=side,
                            link=model.body(body).name,
                            mesh=mesh_id,
                            target=target,
                            face_pairs=np.column_stack(
                                [pairs[:, 0], ids[pairs[:, 1]]]
                            ).tolist(),
                        )
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--run", type=Path, help="Defaults to ROOT/runs/dressing")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    from fem_ipc.render import Skin, load_frames, PANDA_XML
    from fem_ipc.fingers import adjust

    data, config, fps, meta = load_frames(args.run or root / "runs/dressing")
    n = len(data["time_s"])
    with np.load(root / "assets/bear.npz") as a:
        skin = Skin(a, False)
        bfaces = np.asarray(a["surface_point_indices"][a["surface_faces"]], np.int64)
        if not np.array_equal(skin.faces, bfaces):
            raise ValueError(
                "Expected the visual bear to use the physical boundary triangles"
            )
    with np.load(root / "assets/cotton.npz") as a:
        cloth = np.asarray(a["faces"], np.int64)
    model = mj.MjModel.from_xml_path(str(PANDA_XML))
    state = mj.MjData(model)
    bases = {
        side: (
            np.array(config["robots"][side + "_base"]),
            Rotation.from_euler("z", config["robots"][side + "_yaw"]).as_matrix(),
        )
        for side in ("left", "right")
    }
    parts = list(visual_meshes(model))
    if not parts:
        raise ValueError("No group 2 visual meshes")
    events = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for rows in pool.imap(frame, range(n), chunksize=5):
            events.extend(rows)
    meta["finger_geometry_sha256"] = sha(root / "fem_ipc/fingers.py")
    info = dict(
        status="failed" if events else "passed",
        frames=n,
        time_range_s=[float(data["time_s"][0]), float(data["time_s"][-1])],
        visual_meshes_per_robot=len(parts),
        triangles_per_robot=sum(len(p[5]) for p in parts),
        visual_links_per_robot=sorted({model.body(p[0]).name for p in parts}),
        intersecting_frames=len({r["frame"] for r in events}),
        surfaces={
            target: dict(
                triangles=len(faces),
                intersecting_frames=len(
                    {r["frame"] for r in events if r["target"] == target}
                ),
                intersecting_face_pairs=sum(
                    len(r["face_pairs"]) for r in events if r["target"] == target
                ),
            )
            for target, faces in (("cloth", cloth), ("bear", bfaces))
        },
        scope=[
            "Both Panda visual meshes (MuJoCo group 2), including the static finger adaptation. Affine pads are checked separately.",
            "Recorded frames only. Float32 vertex and link transforms on CPU, then CGAL triangle intersection including touching faces. GPU rounding may differ.",
            "Tests the cloth midsurface and rendered bear tetrahedral boundary. No swept-volume, containment, self-collision or thickness test.",
            "Events list zero-based [robot mesh face, target face] pairs for each intersecting mesh and frame.",
        ],
        inputs=meta,
        events=events,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
    print(info["status"], n, "frames", info["surfaces"])
    sys.exit(int(bool(events)))
