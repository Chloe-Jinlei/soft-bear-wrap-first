"""Spread wrists along world X while preserving both Panda TCP positions."""

import os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation


def tilt(T, t, degrees=40.0, knots=(5.8, 7.5, 8.65, 9.65, 10.75, 12.6, 13.2, 14.6)):
    """Apply to hand transforms generated with rolls=(180, 180)."""
    out = np.asarray(T, dtype=float).copy()
    tcp = out[:, :, :3, 3] + 0.1029 * out[:, :, :3, 2]
    phase = np.clip(np.asarray(t), knots[0], knots[-1])
    theta = PchipInterpolator(knots, np.array([0, 0.45, 1, 1, 1.21, 1.21, 0.97, 0]) * degrees)(
        phase
    )
    phi = PchipInterpolator(
        [5.7, 7.2, 8.15, 9.65, 10.75, 12.6, 13.2, 14.6],
        np.array([0, 0.6, 1, 1, 1, 1, 0.8, 0]) * float(os.environ.get("REAR", 45)),
    )(np.clip(np.asarray(t), 5.7, 14.6))
    B = Rotation.from_euler("x", -phi[:, None], degrees=True).as_matrix()
    for j, s in enumerate((-1.0, 1.0)):
        R = Rotation.from_euler("y", s * theta[:, None], degrees=True).as_matrix()
        out[:, j, :3, :3] = R @ B @ out[:, j, :3, :3]
    out[:, :, :3, 3] = tcp - 0.1029 * out[:, :, :3, 2]
    return out
