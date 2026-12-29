"""Nominal TCP paths, mm relative to the stationary bear. All joints are in radians."""

import os
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator

# phase time X Y Z yaw (left/right mirror)
WAY = [
    ("grasp", 0, 391, -260, 190, 0),
    ("grasp", 0.22, 391, -260, 190, 0),
    ("lift", 1.35, 391, -220, 333, 0),
    ("align", 2.0, 391, -140, 337, 0),
    ("align", 2.45, 389, -98, 345, 11),
    ("thread", 3.1, 369, -31, 351, 22),
    ("thread", 3.9, 325, 44, 351, 33),
    ("thread", 4.65, 274, 105, 349, 48),
    ("thread", 5.5, 205, 156, 343, 66),
    ("thread", 6.5, 144, float(os.environ.get("DEPTH", 179)), 326, 100),
    ("thread", 7.15, 105, 180, 317, 119),
    ("wrap", 7.7, 75, 170, 305, 139),
    ("wrap", 8.25, 44, 149, 289, 154),
    ("press", 8.91, 18, 119, 277, 158),
    ("press", 9.18, 18, 119, 277, 158),
    ("release", 9.45, 18, 119, 277, 158),
    ("release", 10.15, 76, 200, 350, 158),
    ("reposition", 10.78, 91, 213, 225, 141),
    ("reposition", 11.49, 54, 161, 130, 141),
    ("reseal", 11.96, 18, 142, 120, 141),
    ("reseal", 12.18, 14.75, 142, 116, 141),
    ("reseal", 12.48, 14.75, 142, 116, 141),
    ("retreat", 13.08, 73, 192, 145, 141),
    ("retreat", 14.60, 132, 232, 365, 151),
    ("settle", 15.5, 132, 232, 365, 151),
]


def generate(way=WAY, rolls=(180, 180)):
    rows = np.array([x[1:] for x in way])
    t = np.arange(round(rows[-1, 0] * 100) + 1) / 100.0
    phase = np.array([way[k][0] for k in np.searchsorted(rows[:, 0], t)])
    xyz = PchipInterpolator(rows[:, 0], rows[:, 1:])(t)
    return t, phase, hands(xyz, rolls), xyz


def hands(xyz, rolls=(180, 180)):
    T = np.broadcast_to(np.eye(4), (len(xyz), 2, 4, 4)).copy()
    for j, s in enumerate((-1, 1)):
        R = Rotation.from_euler(
            "z", s * xyz[:, 3:4] + rolls[j], degrees=True
        ).as_matrix() @ np.diag([1, -1, -1])
        T[:, j, :3, :3] = R
        T[:, j, :3, 3] = (
            xyz[:, :3] * np.array([s, 1, 1]) * 0.001 + [0, 0.08, 0.743] - R[:, :, 2] * 0.1029
        )
    from panda_tilt import tilt

    return tilt(T, np.arange(len(T)) * 0.01, degrees=float(os.environ.get("TILT", 42)))
