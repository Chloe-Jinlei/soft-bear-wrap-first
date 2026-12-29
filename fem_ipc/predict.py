"""Reversible rigid-only prediction for this demo's Genesis 1.4.3 CPU scene."""

import torch


class RigidPredictor:
    """Run a trial control interval without advancing the scene clock or recorders.

    Construct after building the rigid scene. Tensor views point at this build's
    solver arrays. Recreate the predictor if the scene is rebuilt.
    """

    def __init__(self, rigid):
        import genesis as gs
        from genesis.utils.array_class import DataKind
        from genesis.utils.misc import qd_to_torch

        self.sim = rigid.sim
        self.solver = rigid.rigid_solver
        if not self.sim._rigid_only or self.sim._requires_grad or gs.backend != gs.cpu:
            raise ValueError("Rigid prediction requires the rigid-only, non-gradient CPU scene")
        # Mirror Genesis solver checkpoints, omitting INFO (model parameters,
        # constant during a trial). This also saves the PD targets, external
        # wrenches, collision state and constraint warm start.
        self.views = []
        if gs.use_zerocopy and hasattr(torch, "_foreach_copy_"):
            kinds = (DataKind.STATE, DataKind.WARMSTART, DataKind.DERIVED)
            self.views = [qd_to_torch(a, copy=False) for _, a, kind in self.solver.data if kind in kinds]
        self.backup = [torch.empty_like(a) for a in self.views]

    def predict(self, apply_load, read_result):
        """Apply only trial wrenches, then return a detached result supplied by read_result.

        Both callbacks run inside the trial. The caller must copy any views it
        returns and must commit the corrected interval with one scene.step().
        """
        rs, sim = self.solver, self.sim
        if self.views:
            flags = rs._is_forward_pos_updated, rs._is_forward_vel_updated
            torch._foreach_copy_(self.backup, self.views)
        else:
            snapshot = rs.__getstate__()
        try:
            apply_load()
            # Match Simulator.step's rigid-only loop with a local time index.
            for k in range(sim._substeps):
                rs.substep(sim.f_global_to_f_local(sim.cur_substep_global + k))
            rs.check_errno()
            return read_result()
        finally:
            if self.views:
                torch._foreach_copy_(self.views, self.backup)
                rs._is_forward_pos_updated, rs._is_forward_vel_updated = flags
                rs._restart()
            else:
                rs.__setstate__(snapshot)
