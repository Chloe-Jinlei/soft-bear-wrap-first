"""Static visual shells for the Panda jaws. Body-local coordinates in metres."""

import numpy as np


def adjust(name, vertices):
    """Fit the visual fingertip to the main pad, preserving the jaw mounting."""
    v = np.array(vertices, dtype=float, copy=True)
    if name == 'finger_1':
        # Rubber insert backed by the jaw, inside the real affine pad envelope.
        v = (v - [0.0, .0054, .045]) * [.85, .59, .86] + [0.0, .0055, .0445]
    elif name == 'finger_0':
        # Keep the flange and screw holes unchanged, taper only the distal shell.
        x, y, z = v.T
        taper = np.clip((z - .0195) / .016, 0.0, 1.0)
        x *= 1.0 - .15 * taper
        y += .69 * (.0085 - y) * taper
        z -= .19 * np.maximum(0.0, z - .036)
    return v
