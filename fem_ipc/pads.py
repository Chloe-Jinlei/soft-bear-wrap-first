"""Effective fingertip geometry, shared by the IPC model and geometric audits."""

import numpy as np


def pad_box(xml, cfg):
    box = xml.find(".//default[@class='fingertip_pad_collision_1']/geom")
    offset = np.fromstring(box.get("pos"), sep=" ")
    half = np.fromstring(box.get("size"), sep=" ")
    inset = cfg.get("pad_inset", 0.0)
    extension = cfg.get("pad_extension", 0.0)
    if not (0 <= inset <= offset[1] - half[1] + 1e-12 and 0 <= extension <= 0.005):
        raise ValueError("Invalid rubber liner thickness or extension")
    offset += [0.0, -inset / 2, extension / 2]
    half += [0.0, inset / 2, extension / 2]
    return offset, half
