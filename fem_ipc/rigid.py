"""The original two joint-controlled Genesis robots, isolated from any PBD state."""

from pathlib import Path
import logging
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANDA = ROOT / "vendor/genesis-assets/xml/franka_emika_panda"


def create(config):
    import genesis as gs
    import robot_geometry

    robot_geometry.ASSET = PANDA
    gs.init(backend=gs.cpu, seed=config["seed"], precision="32", logging_level=logging.WARNING)
    sim = config["simulation"]
    world = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=sim["substep_dt"] * sim["substeps"], substeps=sim["substeps"]
        ),
        rigid_options=gs.options.RigidOptions(enable_self_collision=True),
        show_viewer=False,
        show_FPS=False,
    )
    rc, tc = config["robots"], config["table"]

    def box(name, center, size):
        return world.add_entity(name=name, morph=gs.morphs.Box(pos=center, size=size, fixed=True))

    table = box("tabletop", (0.0, 0.0, tc["height"] - tc["size"][2] / 2), tuple(tc["size"]))
    robots = {}
    for side in ("left", "right"):
        bp = rc[side + "_base"]
        box(
            side + "_mount",
            (bp[0], bp[1], (bp[2] + tc["height"]) / 2),
            (0.20, 0.20, bp[2] - tc["height"]),
        )
        yaw = rc[side + "_yaw"]
        robots[side] = world.add_entity(
            name=side + "_franka",
            morph=gs.morphs.MJCF(
                file=str(PANDA / "panda.xml"),
                pos=tuple(bp),
                quat=(np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)),
            ),
            material=gs.materials.Rigid(gravity_compensation=1.0),
        )
    world.build()
    home = np.array([*rc["home"], rc["finger_opening"], rc["finger_opening"]], np.float32)
    for r in robots.values():
        dofs = [
            r.get_joint(name).dofs_idx_local[0]
            for name in [f"joint{i}" for i in range(1, 8)] + ["finger_joint1", "finger_joint2"]
        ]
        if list(dofs) != list(range(9)):
            raise RuntimeError("Unexpected Panda joint order")
        r.set_dofs_position(home)
        r.set_dofs_kp([4500, 4500, 3500, 3500, 2000, 2000, 2000, 500, 500])
        r.set_dofs_kv([450, 450, 350, 350, 200, 200, 200, 20, 20])
        limit = np.array([87, 87, 87, 87, 12, 12, 12, 100, 100])
        r.set_dofs_force_range(-limit, limit)
        r.control_dofs_position(home)
    return world, robots, table
