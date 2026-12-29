"""Optional rear seam pressing sequence, appended to the flat-pick trajectory.

    mt, mT, mg = extend(t, T, g)
    # t is in seconds, T contains world hand transforms and g is in metres.
    # Append mg to the prior commands after broadcasting g to (N, 2, 2).

The left hand is horizontal and approaches from behind. It opens before
each repositioning step. The right hand keeps its end-of-run pose. This file
only generates robot commands and never writes cloth state or fastener data.
"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

BASE = np.array([0.0, 0.08, 0.743])
TCP = 0.1029
# x, y, z in mm from the base of the bear. Increase Y to move away from the bear.
DEFAULT_POINTS = (
    (5, 125, 128),
    (5, 122, 168),
    (5, 120, 210),
    (5, 116, 250),
    (5, 115, 292),
)
# Columns are the local axes of the left Panda hand in the world frame.
# Jaw axis is world +X, tool axis points toward the bear along world -Y.
REAR = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])


def openings(g, n):
    """Return a writable (N,2,2) array of commanded finger joint positions."""
    a = np.asarray(g, dtype=float)
    if a.shape == (n,):
        a = a[:, None, None]
    elif a.shape == (n, 2):
        a = a[:, :, None]
    out = np.broadcast_to(a, (n, 2, 2)).copy()
    if not np.isfinite(out).all() or out.min() < 0 or out.max() > 0.04000001:
        raise ValueError("Finger coordinate outside [0,0.040] m")
    return out


def extend(
    t,
    T,
    g,
    points=DEFAULT_POINTS,
    *,
    open_mm=24.0,
    close_mm=1.15,
    dwell=0.20,
    setback_mm=57.0,
    hold=0.55,
):
    """Generate (time, hand, opening) for extra samples only, excluding t[-1].

    Each point is (x_mm, y_mm, z_mm) relative to the bear base. Optionally
    supply a fourth value, the angle from +Y toward +X of the fold extending
    away from the bear in degrees. The jaw closes about this line. open_mm and
    close_mm are commands per finger, not full widths. All times are seconds.
    """
    t = np.asarray(t, float)
    T = np.asarray(T, float)
    points = list(points)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.allclose(np.diff(t), 0.01, atol=1e-9)
        or T.shape != (len(t), 2, 4, 4)
    ):
        raise ValueError("Expected a 100 Hz (N,2,4,4) hand trajectory")
    if not points or not (
        0 <= close_mm < open_mm <= 40 and dwell >= 0 and hold >= 0 and setback_mm > 0
    ):
        raise ValueError("Check points, per-finger openings, dwell and setback")
    g0 = openings(g, len(t))[-1]
    initial = T[-1, 0]
    R0 = initial[:3, :3]
    p0 = initial[:3, 3] + TCP * R0[:, 2]
    p, rot, gap = p0, R0, g0[0].copy()
    blocks = []

    def segment(duration, dest=None, orient=None, opening_mm=None):
        nonlocal p, rot, gap
        ticks = round(100 * duration)
        if ticks < 1:
            return
        d = p if dest is None else np.asarray(dest, float)
        r = rot if orient is None else orient
        gf = gap if opening_mm is None else np.full(2, opening_mm * 0.001)
        u = np.arange(1, ticks + 1) / ticks
        u = u * u * (3.0 - 2.0 * u)
        tip = p + u[:, None] * (d - p)
        RR = Slerp([0.0, 1.0], Rotation.from_matrix([rot, r]))(u).as_matrix()
        A = np.broadcast_to(T[-1], (ticks, 2, 4, 4)).copy()
        A[:, 0, :3, :3] = RR
        A[:, 0, :3, 3] = tip - TCP * RR[:, :, 2]
        G = np.broadcast_to(g0, (ticks, 2, 2)).copy()
        G[:, 0] = gap + u[:, None] * (gf - gap)
        blocks.append((A, G))
        p, rot, gap = d, r, gf

    standby = BASE + np.array([-0.075, 0.245, 0.264])
    segment(1.85, standby, REAR, open_mm)
    for point in points:
        if len(point) not in (3, 4) or not np.isfinite(point).all():
            raise ValueError("Expected (x,y,z) or (x,y,z,angle) for each point")
        target = BASE + 0.001 * np.asarray(point[:3])
        angle = point[3] if len(point) == 4 else 0.0
        R = Rotation.from_euler("z", -angle, degrees=True).as_matrix() @ REAR
        pre = target - 0.001 * setback_mm * R[:, 2]
        segment(max(0.30, np.linalg.norm(pre - p) / 0.15), pre, R, open_mm)
        segment(max(0.32, setback_mm / 155.0), target)
        segment(max(0.23, (open_mm - close_mm) / 68.0), opening_mm=close_mm)
        segment(dwell)
        segment(max(0.23, (open_mm - close_mm) / 68.0), opening_mm=open_mm)
        segment(max(0.32, setback_mm / 155.0), pre)
    segment(max(0.50, np.linalg.norm(standby - p) / 0.15), standby, REAR)
    segment(1.85, p0, R0, g0[0] * 1000.0)
    segment(hold)
    more_T = np.concatenate([v[0] for v in blocks])
    more_g = np.concatenate([v[1] for v in blocks])
    more_t = (round(t[-1] * 100) + np.arange(1, len(more_T) + 1)) / 100.0
    return more_t, more_T, more_g
