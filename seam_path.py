"""Back closure refinement in TCP space (mm). Only changes the commanded joints."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

START = 823


def refine(ik, T, q, t, gap, params):
    x = T.copy()
    base = q.copy()
    # Smooth the transition before and after the seam. At both ends
    # the offsets and their time derivatives vanish.
    ticks = [0, 835, 1007, 1118, 1140, 1215, 1750]
    ramp = PchipInterpolator(ticks, [0, 0, 1, 1, 0.8, 0, 0])(np.arange(len(t)))
    if "knots" in params:
        key = np.array(params["knots"])
        values = PchipInterpolator(key[:, 0], key[:, 1:])(np.arange(len(t)))
        if np.any(values[: START + 2] != 0):
            raise ValueError("Closure starts too early")
    else:
        values = (
            ramp[:, None]
            * np.array(
                [params.get(k, 0.0) for k in ("x", "y", "z", "dy", "dz", "rx", "rz")]
            )[None, :]
        )
    for j, s in enumerate((-1, 1)):
        a = x[:, j]
        tcp = a[:, :3, 3] + 0.1029 * a[:, :3, 2]
        tcp += (
            np.column_stack(
                [
                    s * values[:, 0],
                    values[:, 1] + s * values[:, 3],
                    values[:, 2] + s * values[:, 4],
                ]
            )
            * 0.001
        )
        R = Rotation.from_euler(
            "xz", np.column_stack([values[:, 5], s * values[:, 6]]), degrees=True
        ).as_matrix()
        # Turn the back of the right hand away from the head while
        # maintaining its TCP position. Phase in before pressing.
        if j == 1 and params.get("right_clearance_deg"):
            correction = (
                PchipInterpolator(
                    [0, 1030, 1074, 1127, 1165, 1750], [0, 0, 1, 1, 0, 0]
                )(np.arange(len(t)))
                * params["right_clearance_deg"]
            )
            R = (
                Rotation.from_euler("x", correction[:, None], degrees=True).as_matrix()
                @ R
            )
        a[:, :3, :3] = R @ a[:, :3, :3]
        a[:, :3, 3] = tcp - 0.1029 * a[:, :3, 2]
    n = START + 3
    stop = 1230
    qq, rep = ik.solve_path(
        x[n:stop],
        q0=q[n:stop],
        opening=gap[n:stop, None, None],
        pin_start=True,
        clearance=0.0002,
    )
    base[n:stop] = qq
    x[:n] = T[:n]
    rep = ik.check(
        x, base, np.broadcast_to(gap[:, None, None], (len(t), 2, 2)), clearance=0.0002
    )
    return x, base, rep
