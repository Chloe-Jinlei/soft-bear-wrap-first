"""Audit the four IPC pads using a recorded FEM run and NumPy only.

python -m fem_ipc.check_pads --run RUN --output pads.json
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

if __package__:
    from .pads import pad_box
else:
    from pads import pad_box


ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "vendor/genesis-assets/xml/franka_emika_panda/panda.xml"
XML_HASH = "e502e07fcef6219024be02dfb9cd65d5c194b4767adf381ca51f10172ff8a32d"
SIDES = ("left", "right")


def vec(node, attr="pos", default="0 0 0"):
    return np.fromstring(node.get(attr, default), sep=" ")


def rotation(node):
    q = vec(node, "quat", "1 0 0 0")
    w, x, y, z = q / np.linalg.norm(q)
    a = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * a + a @ a)


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    r = np.broadcast_to(np.eye(3), np.shape(angle) + (3, 3)).copy()
    r[..., 0, 0] = r[..., 1, 1] = c
    r[..., 0, 1], r[..., 1, 0] = -s, s
    return r


def fk_pads(root, cfg, side, q, offset):
    # The bundled MJCF has seven local Z hinges and two local slide joints.
    p, r = np.array(cfg[side + "_base"]), rz(cfg[side + "_yaw"])
    node = root.find("./worldbody/body[@name='link0']")
    for i in range(8):
        name = f"link{i + 1}" if i < 7 else "hand"
        node = node.find(f"./body[@name='{name}']")
        p = p + r @ vec(node)
        r = r @ rotation(node)
        if i < 7:
            r = r @ rz(q[:, i])
    axis = vec(root.find(".//default[@class='finger']/joint"), "axis")
    for i, finger in enumerate(SIDES):
        body = node.find(f"./body[@name='{finger}_finger']")
        R = r @ rotation(body)
        center = p + r @ vec(body) + R @ offset + q[:, 7 + i, None] * (R @ axis)
        yield f"{side}/{finger}_finger", center, R


def overlap(tri, half):
    """Strict triangle vs open box test in pad coordinates, all 13 SAT axes."""
    inside = ((tri.max(axis=1) > -half) & (tri.min(axis=1) < half)).all(axis=1)
    edges = np.roll(tri, -1, axis=1) - tri
    normal = np.cross(edges[:, 0], edges[:, 1])
    axes = np.concatenate(
        (normal[:, None, :], np.cross(edges[:, :, None, :], np.eye(3)).reshape(-1, 9, 3)), axis=1
    )
    dist = np.einsum("fvi,fai->fav", tri, axes)
    radius = np.abs(axes) @ half
    hit = ((dist.max(axis=2) > -radius) & (dist.min(axis=2) < radius)) | (radius == 0)
    return inside & hit.all(axis=1)


def count_hits(points, faces, centers, linear, half):
    # ABD transforms may contain strain. Use the full inverse, not a rotation.
    inv = np.linalg.inv(linear)
    extent = np.abs(linear) @ half
    lower, upper = centers - extent, centers + extent
    counts = np.zeros(centers.shape[:2], dtype=int)
    for i, vertices in enumerate(points):
        a, b, c = vertices[faces.T]
        lo = np.minimum(np.minimum(a, b), c).T
        hi = np.maximum(np.maximum(a, b), c).T
        candidates = (lo[0] < upper[i, :, 0, None]) & (hi[0] > lower[i, :, 0, None])
        for j in (1, 2):
            candidates &= (lo[j] < upper[i, :, j, None]) & (hi[j] > lower[i, :, j, None])
        pad, face = np.nonzero(candidates)
        if pad.size:
            tri = vertices[faces[face]] - centers[i, pad, None, :]
            local = tri @ inv[i, pad].swapaxes(1, 2)
            counts[i] = np.bincount(pad[overlap(local, half)], minlength=4)
    return counts


def audit(run):
    report = json.loads((run / "report.json").read_text())
    if hashlib.sha256(XML.read_bytes()).hexdigest() != XML_HASH:
        raise ValueError("Unexpected Panda MJCF. Check joint axes and pad geometry.")
    root = ET.parse(XML).getroot()
    offset, half = pad_box(root, report["config"]["ipc"])
    corners = np.array(list(itertools.product((-1, 1), repeat=3))) * half
    with np.load(run / "replay-frames.npz", allow_pickle=False) as f:
        t, pads = f["time_s"], f["pad_transforms"]
        if not len(t) or pads.shape != (len(t), 4, 4, 4) or not np.isfinite(pads).all():
            raise ValueError("Expected four finite pad transforms per frame")
        centers, linear = pads[:, :, :3, 3], pads[:, :, :3, :3]
        out = dict(
            frames=len(t),
            pads={},
            surfaces={},
            effective_half_size_m=half.tolist(),
            effective_offset_m=offset.tolist(),
            scope=(
                "Saved frames only. Count triangle-pad-frame pairs overlapping the pad interior. "
                "Cloth midsurface and bear tetrahedral boundary only. No thickness, swept test "
                "or auxiliary pads. Tracking compares recorded ABD and MJCF FK at the same time."
            ),
        )
        for i, side in enumerate(SIDES):
            q = f[side + "_qpos"].astype(float)
            for j, (name, p, R) in enumerate(fk_pads(root, report["config"]["robots"], side, q, offset)):
                k = 2 * i + j
                delta = centers[:, k] - p
                err = delta[:, None, :] + corners @ (linear[:, k] - R).swapaxes(1, 2)
                out["pads"][name] = dict(
                    max_center_error_m=float(np.linalg.norm(delta, axis=-1).max()),
                    max_corner_error_m=float(np.linalg.norm(err, axis=-1).max()),
                )
        any_hit = np.zeros(len(t), dtype=bool)
        for body, asset in (("cloth", "cotton.npz"), ("bear", "bear.npz")):
            path = run / "source-at-run" / "assets" / asset
            if not path.exists():
                path = ROOT / "assets" / asset
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != report.get("source_sha256", {}).get(asset, digest):
                raise ValueError(f"{asset} differs from recorded mesh")
            points = f[body + "_positions"]
            with np.load(path, allow_pickle=False) as mesh:
                faces = (
                    mesh["faces"]
                    if body == "cloth"
                    else mesh["surface_point_indices"][mesh["surface_faces"]]
                )
                if points.shape != (len(t), len(mesh["points"]), 3) or not np.isfinite(points).all():
                    raise ValueError(f"Invalid {body} positions")
            counts = count_hits(points, faces, centers, linear, half)
            for pad, column in zip(out["pads"].values(), counts.T):
                pad[body] = dict(overlap_frames=int(np.count_nonzero(column)), hits=int(column.sum()))
            hit = counts.any(axis=1)
            any_hit |= hit
            out["surfaces"][body] = dict(
                triangles=len(faces),
                hits=int(counts.sum()),
                overlap_frames=int(hit.sum()),
                frame_indices=np.flatnonzero(hit).tolist(),
            )
        out["overlap_frames_any_pad"] = int(any_hit.sum())
        for metric in ("max_center_error_m", "max_corner_error_m"):
            out[metric] = max(pad[metric] for pad in out["pads"].values())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.run), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n")
    else:
        print(result)
