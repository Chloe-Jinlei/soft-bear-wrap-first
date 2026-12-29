"""Tabletop dual arm pick and dressing trajectory, coordinates in mm from bear base."""

import numpy as np
import os
from scipy.interpolate import PchipInterpolator
from panda_path import WAY
from scipy.spatial.transform import Rotation
from panda_tilt import tilt


def opt(key, d):
    return float(os.environ.get(key, d))


def generate():
    x = opt("X", 375)
    y = opt("Y", -71) + opt("CY", -205) - 80
    z = opt("Z", 9.85) - 3
    delta = opt("D", -15)
    shift = 2.0
    rows = [
        ("approach", 0, x, y, 119, 0),
        ("approach", 0.6, x, y, 26, 0),
        ("approach", 0.96, x, y, z, 0),
        ("grasp", 1.11, x, y, z, 0),
        ("grasp", 1.72, x, y, z, 0),
        ("grasp", 1.84, x, y, z, 0),
        ("lift", 2.43, x, y + 19, 110, 0),
        ("lift", 2.96, x, -292, 245, 0),
    ]
    for stage, t, xx, yy, zz, yaw in WAY[2:]:
        xx += np.interp(
            t,
            [1.35, 2, 5.5, 6.5, 8.25, 8.91],
            [x - 391, x - 391, (x - 391) * 0.52, (x - 391) * 0.4, -4, 0],
        )
        xx += opt("WX", 0) * np.interp(
            t, [1.35, 2.5, 3.9, 4.65, 5.5, 6.5], [0, 0.45, 1, 1, 0.65, 0]
        )
        zz += opt("WZ", 0) * np.interp(
            t, [2.45, 3.9, 4.65, 5.5, 6.5, 7.15, 8.25], [0, 0, 0.5, 1, 1, 0.55, 0]
        )
        yy += np.interp(
            t, [2.0, 4.65, 5.5, 6.5, 7.15, 7.7, 8.25], [0, -3, -8, -10, -8, -4, 0]
        ) * opt("SHORT", 1)
        zz += delta * np.interp(t, [1.35, 5.5, 6.5, 7.15, 8.25], [1, 1, 0.7, 0.5, 0])
        zz += opt("WLOW", 0) * np.interp(
            t, [5.5, 6.5, 7.15, 7.7, 8.25, 8.91], [0, 0.8, 1, 0.95, 0.68, 0]
        )
        yy += opt("SLACK", 0) * np.interp(
            t, [4.65, 5.5, 6.5, 7.15, 7.7, 8.25, 8.91], [0, 0.25, 0.9, 1, 0.87, 0.44, 0]
        )
        xx += opt("OUT", 0) * np.interp(
            t, [4.65, 5.5, 6.5, 7.15, 7.7, 8.25], [0, 0.23, 0.7, 1, 0.7, 0]
        )
        if 8.26 <= t <= 9.45:
            xx = opt("PX", 18)
            yy = opt("PY", 119)
            zz = opt("PZ", 277)
            yaw = opt("YAW", 158)
        if 9.18 <= t <= 9.45:
            w = np.interp(t, [9.18, 9.45], [0.04, 1.0])
            xx += w * opt("LEAVEX", 0)
            yy += w * opt("LEAVEY", 0)
            zz += w * opt("LEAVEZ", 0)
            yaw += w * opt("LEAVEA", 0)
        if 11.49 <= t <= 13.08:
            w = np.interp(t, [11.49, 11.96, 12.48, 13.08], [0.6, 1, 1, 0])
            yy += opt("RY", 0) * w
            zz += opt("RZ", 0) * w
            xx += opt("RX", 0) * w
        if t == 10.15:
            zz += opt("UZ", 0)
            xx += opt("UX", 0)
            yy += opt("UY", 0)
        zz += opt("LOWER", -28) * np.interp(
            t, [0.96, 1.7, 8.25, 9.45, 10.15], [0, 1, 1, 1, 0]
        )
        rows.append(
            ("wrap" if stage == "thread" else stage, t + shift, xx, yy, zz, yaw)
        )
    a = np.array([r[1:] for r in rows])
    t = np.arange(int(100 * a[-1, 0]) + 1) * 0.01
    ph = np.array([rows[k][0] for k in np.searchsorted(a[:, 0].round(6), t.round(6))])
    xyz = PchipInterpolator(a[:, 0], a[:, 1:])(t)
    xyz[:, 3] += opt("ROT", 0) * PchipInterpolator(
        [0, 2.95, 5.1, 7.5, 9.7, 10.91, 18], [1, 1, 0.72, 0.51, 0.15, 0, 0]
    )(t)
    xyz[:, 0] += opt("IN", 0) * PchipInterpolator(
        [0, 1.84, 2.97, 4.0, 6.65, 9.7, 18], [0, 0, 1, 1, 1, 0, 0]
    )(t)
    T = np.broadcast_to(np.eye(4), (len(t), 2, 4, 4)).copy()
    for j, s in enumerate((-1, 1)):
        angle = s * xyz[:, 3:4] + 180
        angle += (
            opt("TRIM", 0)
            * PchipInterpolator([0, 1.84, 3.7, 18], [1, 1, 0, 0])(t)[:, None]
        )
        R = Rotation.from_euler("z", angle, degrees=True).as_matrix() @ np.diag(
            [1, -1, -1]
        )
        T[:, j, :3, :3] = R
        T[:, j, :3, 3] = (
            xyz[:, :3] * np.array([s, 1, 1]) * 0.001
            + [0, 0.08, 0.743]
            - R[:, :, 2] * 0.1029
        )
        T[:, j, :3, 3] += (
            np.array([s * opt("BX", 0), opt("BY", 0), opt("BZ", 0)])
            * 0.001
            * PchipInterpolator(
                [0, 3.7, 4.85, 5.75, 6.9, 8, 18], [0, 0, 1, 1, 0.4, 0, 0]
            )(t)[:, None]
            * (1 - j)
        )
        fac = PchipInterpolator([0, 6.67, 8.3, 9.67, 10.63, 16], [0, 0, 1, 1, 0, 0])(
            np.clip(t - shift, 0, 16)
        )
        T[:, j, :3, 3] += (
            s * fac[:, None] * np.array([0, opt("DY", 0), opt("DZ", 0)]) * 0.001
        )
    if opt("TIP", 0):
        tip = PchipInterpolator([0, 1.86, 3.2, 5.7, 7.55, 18], [0, 0, 1, 1, 0, 0])(
            t
        ) * opt("TIP", 0)
        W = Rotation.from_euler("x", tip[:, None], degrees=True).as_matrix()
        pos = T[:, :, :3, 3] + 0.1029 * T[:, :, :3, 2]
        T[:, :, :3, :3] = W[:, None] @ T[:, :, :3, :3]
        T[:, :, :3, 3] = pos - 0.1029 * T[:, :, :3, 2]
    T = tilt(T, t - shift, degrees=opt("TILT", 42))
    if opt("ROLL", 0):
        angle = PchipInterpolator(
            [0, 5.85, 7.55, opt("HOLD", 8.3), opt("REL", 9.3), 18], [0, 0, 1, 1, 0, 0]
        )(t) * opt("ROLL", 0)
        pos = T[:, :, :3, 3] + 0.1029 * T[:, :, :3, 2]
        T[:, :, :3, :3] = (
            T[:, :, :3, :3]
            @ Rotation.from_euler("x", angle[:, None], degrees=True).as_matrix()[
                :, None
            ]
        )
        T[:, :, :3, 3] = pos - 0.1029 * T[:, :, :3, 2]
    return t, ph, T, xyz


def opening(t, pred=False):
    g = opt("G", 20) * 0.001
    pinch = 0.00145 if pred else opt("P", 0.11) * 0.001
    return PchipInterpolator(
        [0, 1.11, 1.72, 11.18, 11.38, 11.92, 12.5, 19],
        [
            g,
            g,
            pinch,
            pinch,
            opt("OG", 7) * 0.001,
            opt("OG", 7) * 0.001,
            0.0012,
            0.0012,
        ],
    )(t)
