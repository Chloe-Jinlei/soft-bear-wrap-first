"""Plan a free-space joint approach and a bilateral pull, without moving any FEM node.
Coordinates in the human-readable plan are TCP millimetres relative to the bear base.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator

BASE = np.array([0, 0.08, 0.743])


def pair(x):
    return np.broadcast_to(np.asarray(x, float), (2,))


def pose(row):
    T = np.stack([np.eye(4)] * 2)
    gap = pair(row[3])
    for j, s in enumerate([-1, 1]):
        x, y, z, _, yaw, pitch, roll = [pair(v)[j] for v in row]
        a, b = np.deg2rad([yaw, pitch])
        tool = np.array([-s * np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b), np.sin(b)])
        jaw = np.array([-s * np.sin(a), np.cos(a), 0.0])
        R = (
            np.column_stack([np.cross(jaw, tool), jaw, tool])
            @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
        )
        T[j, :3, :3] = R
        T[j, :3, 3] = BASE + np.array([s * x, y, z]) * 0.001 - tool * 0.1029
    return T, gap * 0.001


def make(ik, q0, g0, plan):
    rows = plan["waypoints"]
    t = np.cumsum([round(r[1] * 100) for r in rows])
    stamps = np.arange(t[0], t[-1] + 1)
    block = np.stack([np.array([pair(v) for v in r[2:]]) for r in rows])
    vals = PchipInterpolator(t, block)(stamps)
    items = [pose(row) for row in vals]
    T = np.array([r[0] for r in items])
    G = np.repeat(np.array([r[1] for r in items])[:, :, None], 2, axis=2)
    H = np.array([rows[k][0] for k in np.searchsorted(t, stamps)])
    seed = np.array(
        plan.get(
            "seed",
            [
                [0.37, 0.42, -0.01, -2.79, 2.74, 1.25, 0.76],
                [-0.37, 0.42, 0.01, -2.79, -2.74, 1.25, -2.33],
            ],
        )
    )
    q, info = ik.solve_path(
        T, q0=seed, opening=G, trials=plan.get("trials", 1), clearance=0.00020, knots=51
    )
    if not info["ok"]:
        print("arm path error", info["sides"], info["min_gap_m"], flush=True)
    blocks = [(0, q0, g0)]
    for tmid, mid in plan.get("transit", []):
        blocks.append((round(tmid * 100), np.array(mid), g0))
    blocks.append((t[0], q[0], G[0]))
    pre = []
    for (start, qa, ga), (end, qb, gb) in zip(blocks, blocks[1:]):
        u = np.arange(1, end - start + 1)[:, None, None] / (end - start)
        u = (3 - 2 * u) * u * u
        pre.append((qa + u * (qb - qa), ga + u * (gb - ga)))
    Q = np.concatenate([k[0] for k in pre])[:-1]
    startG = np.concatenate([k[1] for k in pre])[:-1]
    F = ik.fk(Q)
    Q = np.concatenate([Q, q])
    F = np.concatenate([F, T])
    G = np.concatenate([startG, G])
    H = np.r_[np.full(len(startG), "approach_paws"), H]
    report = ik.check(F, Q, opening=G, clearance=0.0002)
    return Q, F, H, G, report
