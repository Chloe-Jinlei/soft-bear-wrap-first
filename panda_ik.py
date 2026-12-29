"""Two Panda arm trajectory IK with the original MJCF and world bases.

    ik = PandaIK()
    q, report = ik.solve_path(T, q0=None, opening=.003)
    assert report['ok'], report
    actual = ik.fk(q)

T[i, side] describes the *hand* body, not the fingertip TCP. Units are
metres and radians. Side order is left, right. q0 is a preferred IK seed,
not an initial joint state that is enforced even for incompatible targets.
The collision checks use MuJoCo collision geoms at sampled configurations,
excluding mechanically adjacent links and the two fingers of one hand.
They do not test the cloth, the bear, or continuous motion between samples.
"""

from __future__ import annotations

import itertools
import json

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solveh_banded
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import robot_geometry as rg

SIDES = ("left", "right")
# Equivalent translational cost of one radian of hand rotation.
L = 0.19


def rotvec(r):
    return Rotation.from_matrix(np.ascontiguousarray(r)).as_rotvec()


def _poses(T):
    t = np.asarray(T, dtype=float)
    if not (t.ndim == 4 and t.shape[1:] == (2, 4, 4) and len(t) and np.isfinite(t).all()):
        raise ValueError("Expected finite hand targets of shape (N,2,4,4)")
    r = t[..., :3, :3]
    if (
        not np.allclose(t[..., 3, :], [0, 0, 0, 1], atol=1.0e-6)
        or not np.allclose(r.swapaxes(-2, -1) @ r, np.eye(3), atol=2.0e-5)
        or np.any(np.linalg.det(r) < 0.999)
    ):
        raise ValueError("Expected SE(3) transforms for hand")
    return t


def _openings(a, n):
    a = np.asarray(a, dtype=float)
    if a.shape == (n, 2):
        a = a[..., None]
    elif a.shape == (n,):
        a = a[:, None, None]
    elif a.shape == (2,):
        a = a[:, None]
    a = np.broadcast_to(a, (n, 2, 2))
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 0.04 + 1e-8)):
        raise ValueError("Panda finger joints must lie between 0 and .04 m")
    return a


def _banded_step(q, error, jac, lo, hi, vlim, prior, smooth, damping, extra=None, pin=None):
    """Linearized least squares with 1st/2nd differences, box and speed limits.

    In time-major order the normal matrix has half-bandwidth 14. Separate
    calls for each arm keep this operation linear in the number of frames.
    """
    n = len(q)
    H = jac.transpose(0, 2, 1) @ jac
    rhs = np.einsum("nki,nk->ni", jac, error)
    if extra is not None:
        H += extra[0]
        rhs += extra[1]
    B = np.zeros((15, 7 * n))
    for i in range(7):
        B[i].reshape(n, 7)[:, : 7 - i] = np.diagonal(H, offset=-i, axis1=1, axis2=2)
    B[0] += damping**2
    diag = B[0].reshape(n, 7)
    diag += 0.00003**2
    rhs += 0.00003**2 * (prior - q)
    if pin is not None:
        diag[0] += 0.06**2
        rhs[0] += 0.06**2 * (pin - q[0])
    diff = np.diff(q, axis=0)
    B1 = B[7].reshape(n, 7)[:-1]
    # Smooth velocity changes, including at the first and last knot.
    if n > 2:
        w = smooth**2
        acc = np.diff(diff, axis=0)
        diag[:-2] += w
        diag[1:-1] += 4 * w
        diag[2:] += w
        B1[:-1] -= 2 * w
        B1[1:] -= 2 * w
        B[14, :-14] += w
        rhs[:-2] -= w * acc
        rhs[1:-1] += 2 * w * acc
        rhs[2:] -= w * acc
    vweight = (smooth * 0.2) ** 2
    diag[:-1] += vweight
    diag[1:] += vweight
    B1 -= vweight
    rhs[:-1] += vweight * diff
    rhs[1:] -= vweight * diff
    # Add active bounds iteratively, so redundant joints can redistribute
    # motion before any step is projected back onto the feasible interval.
    bound_lo, bound_hi = lo - q, hi - q
    fixed = np.zeros_like(q, dtype=bool)
    fast = np.zeros_like(diff, dtype=bool)
    for _ in range(6):
        dq = solveh_banded(B, rhs.ravel(), lower=True, check_finite=False).reshape(n, 7)
        hit = ((dq < bound_lo) | (dq > bound_hi)) & ~fixed
        v = diff + np.diff(dq, axis=0)
        high = (np.abs(v) > vlim) & ~fast
        if not (hit.any() or high.any()):
            break
        if hit.any():
            fixed |= hit
            diag[hit] += 100.0
            rhs[hit] += 100.0 * np.clip(dq, bound_lo, bound_hi)[hit]
        if high.any():
            fast |= high
            weight = 1.0
            adjust = np.where(high, weight * (np.clip(v, -vlim, vlim) - diff), 0)
            diag[:-1][high] += weight
            diag[1:][high] += weight
            B1[high] -= weight
            rhs[:-1] -= adjust
            rhs[1:] += adjust
    dq *= min(1.0, 0.38 / max(1.0e-9, np.abs(dq).max()))
    return np.clip(q + dq, lo, hi)


class PandaIK:
    def __init__(self):
        # Same doubled MJCF as the original wrapping planner. Its old bear
        # ellipsoids are never queried here, since the new arms are spread.
        self.planner = p = rg.Planner()
        self.m, self.d = p.m, p.d
        self.qidx = np.stack([p.qindices[s] for s in SIDES])
        self.findex = np.array(
            [[self.m.joint(f"{s}_finger_joint{i}").qposadr[0] for i in (1, 2)] for s in SIDES]
        )
        self.bids = np.array([p.bodies[s] for s in SIDES], int)
        self.home = np.broadcast_to(rg.HOME, (2, 7)).copy()
        self.lo, self.hi = p.limits["left"].T.copy()
        self._j = np.empty((6, self.m.nv))
        self._names = [
            (self.m.body(int(b)).name if b else self.m.geom(i).name)
            for i, b in enumerate(self.m.geom_bodyid)
        ]
        sides = [p.geoms[s] for s in SIDES]
        # Include even stationary base link collision meshes in cross-arm tests.
        bases = [
            [
                i
                for i, name in enumerate(self._names)
                if name == s + "_link0" and self.m.geom_contype[i]
            ]
            for s in SIDES
        ]
        self.groups = {s + "_self": p.self_pairs[s] for s in SIDES}
        self.groups.update({s + "_table": [(i, p.table) for i in p.geoms[s]] for s in SIDES})
        self.groups["arms"] = list(itertools.product(sides[0] + bases[0], sides[1] + bases[1]))
        self.group_names = list(self.groups)
        self.pairs = [pair for pairs in self.groups.values() for pair in pairs]
        self.gid = np.repeat(np.arange(len(self.groups)), list(map(len, self.groups.values())))
        self.ia, self.ib = np.array(self.pairs).T
        self.radius = self.m.geom_rbound[self.ia] + self.m.geom_rbound[self.ib]
        self.last_metrics = {}

    def fk(self, q):
        """Return world-space hand transforms for (...,2,7) joint angles."""
        joint = np.asarray(q, dtype=float)
        if joint.shape[-2:] != (2, 7):
            raise ValueError("q must end in (2,7)")
        T = np.broadcast_to(np.eye(4), (*joint.shape[:-1], 4, 4)).copy()
        m, d = self.m, self.d
        for v, u in zip(joint.reshape(-1, 2, 7), T.reshape(-1, 2, 4, 4)):
            d.qpos[self.qidx] = v
            mj.mj_kinematics(m, d)
            u[:, :3, :3] = d.xmat[self.bids].reshape(2, 3, 3)
            u[:, :3, 3] = d.xpos[self.bids]
        return T

    def _linear(self, side, q, t):
        m, d = self.m, self.d
        bid = int(self.bids[side])
        idx = self.qidx[side]
        v = np.empty((len(q), 3))
        R = np.empty((len(q), 3, 3))
        J = np.empty((len(q), 6, m.nv))
        for i, row in enumerate(q):
            d.qpos[idx] = row
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            v[i] = d.xpos[bid]
            R[i] = d.xmat[bid].reshape(3, 3)
            mj.mj_jacBody(m, d, J[i, :3], J[i, 3:], bid)
        a = rotvec(t[:, :3, :3] @ R.transpose(0, 2, 1))
        J[:, 3:] *= L
        return np.concatenate([t[:, :3, 3] - v, L * a], axis=1), J[:, :, idx]

    def _seed(self, side, t, seed):
        """Bounded single-pose solve used only at rollout endpoints."""
        m, d, j = self.m, self.d, self._j
        bid = int(self.bids[side])
        idx = self.qidx[side]
        reg = 0.001

        def f(q):
            d.qpos[idx] = q
            mj.mj_kinematics(m, d)
            R = d.xmat[bid].reshape(3, 3)
            res = np.empty(13)
            res[:3] = d.xpos[bid] - t[:3, 3]
            res[3:6] = L * rotvec(R @ t[:3, :3].T)
            res[6:] = reg * (q - seed)
            return res

        def jac(q):
            d.qpos[idx] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, j[:3], j[3:], bid)
            a = np.empty((13, 7))
            a[:6] = j[:, idx]
            a[3:6] *= L
            a[6:] = reg * np.eye(7)
            return a

        return least_squares(
            f,
            np.clip(seed, self.lo, self.hi),
            jac=jac,
            bounds=(self.lo, self.hi),
            max_nfev=50,
            ftol=1.0e-9,
            xtol=1.0e-9,
            gtol=1.0e-8,
        ).x

    def _roll(self, side, t, seed):
        """Track each coarse joint solution continuously to the next knot."""
        m, d, j = self.m, self.d, self._j
        idx = self.qidx[side]
        bid = int(self.bids[side])
        q = np.empty((len(t), 7))
        x = self._seed(side, t[0], seed)
        e = np.empty(6)
        eye = np.eye(7)
        for i, pose in enumerate(t):
            prev = x
            for step in range(9):
                d.qpos[idx] = x
                mj.mj_kinematics(m, d)
                R = d.xmat[bid].reshape(3, 3)
                e[:3] = pose[:3, 3] - d.xpos[bid]
                e[3:] = L * rotvec(pose[:3, :3] @ R.T)
                if e @ e < 2.0e-10:
                    break
                mj.mj_comPos(m, d)
                mj.mj_jacBody(m, d, j[:3], j[3:], bid)
                A = j[:, idx]
                A[3:] *= L
                lam = 0.000015 if step < 4 else 0.0001
                H = A.T @ A + lam * eye
                g = A.T @ e + lam * (prev - x)
                for _ in range(4):
                    dx = np.linalg.solve(H, g)
                    bound = np.clip(x + dx, self.lo, self.hi) - x
                    hit = (np.abs(bound - dx) > 1.0e-6) & (np.diag(H) < 1.0)
                    if not hit.any():
                        break
                    H[hit, hit] += 100.0
                    g[hit] += 100.0 * bound[hit]
                x = np.clip(
                    x + dx * min(1.0, 0.24 / max(1.0e-9, np.abs(dx).max())), self.lo, self.hi
                )
                if np.abs(bound).max() < 1.0e-6:
                    break
            q[i] = x
        return q

    def _refine(self, s, t, q, vlim, steps, prior, pin=None, coarse=False):
        lower, upper = self.lo + 2.0e-7, self.hi - 2.0e-7
        for it in range(steps):
            e, J = self._linear(s, q, t)
            u = it / max(1, steps - 1)
            damp = 0.0002 + (0.009 if coarse else 0.001) * (1.0 - u) ** 3
            smooth = (0.024 if coarse else 0.045) * (0.035 + 0.965 * (1.0 - u) ** 2)
            q = _banded_step(q, e, J, lower, upper, vlim, prior, smooth, damp, pin=pin)
        return q

    def _score(self, s, t, q, vlim, seed, pin):
        e, _ = self._linear(s, q, t)
        rms = np.linalg.norm(e, axis=1)
        dq = np.abs(np.diff(q, axis=0))
        viol = np.maximum(dq - vlim, 0.0)
        cost = (
            3 * rms.max() + np.mean(rms) + 0.02 * viol.max(initial=0.0) + 0.00001 * np.sum(dq * dq)
        )
        if pin is not None:
            cost += 0.02 * np.linalg.norm(q[0] - pin)
        return cost + 0.000001 * np.linalg.norm(q[0] - seed)

    def _arm(self, s, t, idx, seed, step, trials, pin):
        target = t[idx]
        vlim = step * np.diff(idx)[:, None]
        sign = 1.0 - 2 * s
        alternatives = [
            seed,
            np.array(
                [-0.48 * sign, -1.4, 1.7 * sign, -2.38, 1.1 * sign, 3.1, 1.35 if not s else -2.8]
            ),
            np.array([-0.35 * sign, 0.55, -0.1 * sign, -1.65, 0.1 * sign, 2.25, -0.7]),
            np.array([0.0, -0.8, 1.4 * sign, -2.0, 0.9 * sign, 2.2, 0.6 if not s else -2.0]),
            np.array([0.3 * sign, 0.85, -1.3 * sign, -1.8, 0.7 * sign, 1.7, 1.1 * sign]),
        ]
        rng = np.random.default_rng(100 + s)
        best = None
        for i in range(max(1, trials)):
            start = alternatives[i] if i < len(alternatives) else rng.uniform(self.lo, self.hi)
            order = -1 if i % 2 else 1
            coarse = self._roll(s, target[::order], start)[::order].copy()
            coarse = self._refine(s, target, coarse, vlim, 10, seed, pin, coarse=True)
            score = self._score(s, target, coarse, vlim, seed, pin)
            if best is None or score < best[0]:
                best = (score, coarse)
            if score < 0.00009:
                break
        q = best[1]
        if len(t) != len(q):
            q = CubicSpline(idx, q, axis=0)(np.arange(len(t)))
        return self._refine(s, t, np.clip(q, self.lo, self.hi), step, 6, seed, pin)

    def _distances(self, q, opening, cap=0.05):
        """Conservative sphere broad phase followed by MJCF geom distances."""
        m, d = self.m, self.d
        distances = np.full((len(q), len(self.groups)), cap, dtype=float)
        hits = np.full(distances.shape, -1, dtype=int)
        # Sphere overlap is less selective for the table than the Z extent.
        threshold = (self.radius + cap) ** 2
        for k, x in enumerate(q):
            d.qpos[self.qidx] = x
            d.qpos[self.findex] = opening[k]
            mj.mj_fwdPosition(m, d)
            delta = d.geom_xpos[self.ia] - d.geom_xpos[self.ib]
            cand = np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= threshold)
            for i in cand:
                a, b = self.pairs[i]
                g = self.gid[i]
                bound = distances[k, g]
                v = mj.mj_geomDistance(m, d, a, b, max(bound, 1.0e-8), None)
                if v < bound:
                    distances[k, g] = v
                    hits[k, g] = i
        return distances, hits

    def _nudge(self, q, T, opening, clearance, step, seed):
        """Use closest-point Jacobians for redundant-link collision avoidance."""
        m, d = self.m, self.d
        dist, hits = self._distances(q, opening, clearance + 0.0005)
        bad = np.argwhere(dist < clearance)
        if not len(bad):
            return q, 0
        jj = np.zeros((2, len(q), 7, 7))
        gg = np.zeros_like(q)
        ab = np.empty(6)
        aJ = np.empty((3, m.nv))
        bJ = np.empty_like(aJ)
        for i, g in bad:
            a, b = self.pairs[hits[i, g]]
            d.qpos[self.qidx] = q[i]
            d.qpos[self.findex] = opening[i]
            mj.mj_fwdPosition(m, d)
            v = mj.mj_geomDistance(m, d, a, b, clearance + 0.001, ab)
            if abs(v) < 1.0e-10:
                continue
            u = (ab[3:] - ab[:3]) / v
            mj.mj_jac(m, d, aJ, None, ab[:3], int(m.geom_bodyid[a]))
            mj.mj_jac(m, d, bJ, None, ab[3:], int(m.geom_bodyid[b]))
            grad = (u @ (bJ - aJ))[self.qidx]
            for s in range(2):
                jj[s, i] += 0.015 * np.outer(grad[s], grad[s])
                gg[i, s] += 0.015 * (clearance + 0.001 - v) * grad[s]
        new = q.copy()
        for s in range(2):
            e, A = self._linear(s, q[:, s], T[:, s])
            new[:, s] = _banded_step(
                q[:, s], e, A, self.lo, self.hi, step, seed[s], 0.03, 0.001, (jj[s], gg[:, s])
            )
        return new, len(bad)

    def check(
        self, T, q, opening=0.003, max_step=0.08, clearance=0.001, pos_tol=0.0005, rot_tol=0.003
    ):
        """Check each returned sample, retaining per-sample arrays in last_metrics."""
        T = _poses(T)
        q = np.asarray(q, dtype=float)
        if q.shape != (len(T), 2, 7) or not np.isfinite(q).all():
            raise ValueError("Expected (N,2,7) finite joint angles")
        actual = self.fk(q)
        ex = np.linalg.norm(actual[:, :, :3, 3] - T[:, :, :3, 3], axis=2)
        delta = actual[:, :, :3, :3] @ T[:, :, :3, :3].transpose(0, 1, 3, 2)
        er = np.linalg.norm(rotvec(delta.reshape(-1, 3, 3)), axis=1).reshape(-1, 2)
        lim = np.minimum(q - self.lo, self.hi - q)
        dq = np.abs(np.diff(q, axis=0, prepend=q[:1]))
        gap, who = self._distances(q, _openings(opening, len(q)), max(0.05, clearance + 0.001))
        self.last_metrics = {
            "actual": actual,
            "position_m": ex,
            "rotation_rad": er,
            "margin_rad": lim,
            "abs_dq_rad": dq,
            "distances_m": gap,
            "geom_pair_index": who,
            "groups": np.asarray(self.group_names),
            "geom_pairs": np.asarray(self.pairs),
        }
        reject = (
            (ex > pos_tol)
            | (er > rot_tol)
            | (lim.min(2) < -1.0e-9)
            | (dq.max(2) > max_step + 1.0e-9)
        ).any(1)
        reject |= (gap < clearance - 1.0e-9).any(1)
        report = {
            "ok": not reject.any(),
            "frames": len(T),
            "bad_frames": int(reject.sum()),
            "first_bad": int(np.argmax(reject)) if reject.any() else None,
            "min_limit_margin_rad": float(lim.min()),
            "max_step_rad": float(dq.max()),
            "max_step_index": list(map(int, np.unravel_index(dq.argmax(), dq.shape))),
            "max_position_m": float(ex.max()),
            "max_rotation_rad": float(er.max()),
            "position_tol_m": pos_tol,
            "rotation_tol_rad": rot_tol,
            "allowed_step_rad": max_step,
            "required_gap_m": clearance,
            "min_gap_m": float(gap.min()),
            "gap_query_cap_m": max(0.05, clearance + 0.001),
            "closest": {},
            "sides": {},
        }
        for s, name in enumerate(SIDES):
            report["sides"][name] = {
                "max_position_m": float(ex[:, s].max()),
                "position_frame": int(ex[:, s].argmax()),
                "max_rotation_rad": float(er[:, s].max()),
                "rotation_frame": int(er[:, s].argmax()),
                "max_step_rad": float(dq[:, s].max()),
            }
        for j, name in enumerate(self.group_names):
            i = int(gap[:, j].argmin())
            g = who[i, j]
            report["closest"][name] = {
                "frame": i,
                "distance_m": float(gap[i, j]),
                "bodies": [self._names[v] for v in self.pairs[g]] if g >= 0 else [],
                "violating_frames": int((gap[:, j] < clearance - 1.0e-9).sum()),
            }
        return report

    def solve_path(
        self,
        T,
        q0=None,
        opening=0.003,
        max_step=0.08,
        clearance=0.001,
        strict=False,
        trials=5,
        pos_tol=0.0005,
        rot_tol=0.003,
        knots=85,
        pin_start=False,
        avoid=True,
    ):
        """Return (q, report). Set strict=True to raise on any failed check.

        opening is the prismatic coordinate per finger, in metres. Pass a scalar,
        (N,), (N,2) or (N,2,2). The second axis selects the gripper.
        q0 can also be a (N,2,7) near-solution to refine. pin_start adds
        a soft initial-state preference. It is not a hard equality.
        """
        T = _poses(T)
        if max_step <= 0 or clearance < 0 or knots < 2 or trials < 1:
            raise ValueError("Invalid IK settings")
        O = _openings(opening, len(T))
        seed = self.home if q0 is None else np.asarray(q0, dtype=float)
        if seed.shape not in ((2, 7), (len(T), 2, 7)) or not np.isfinite(seed).all():
            raise ValueError("Bad IK seed")
        idx = np.unique(np.rint(np.linspace(0, len(T) - 1, min(len(T), knots))).astype(int))
        q = np.empty((len(T), 2, 7))
        for s in range(2):
            x0 = seed[s] if seed.ndim == 2 else seed[0, s]
            pin = x0 if pin_start else None
            if seed.ndim == 3:
                q[:, s] = self._refine(s, T[:, s], seed[:, s], max_step, 10, x0, pin)
            else:
                q[:, s] = self._arm(s, T[:, s], idx, x0, max_step, trials, pin)
        if avoid:
            for _ in range(4):
                candidate, bad = self._nudge(
                    q, T, O, clearance, max_step, seed if seed.ndim == 2 else seed[0]
                )
                if not bad:
                    break
                for s in range(2):
                    candidate[:, s] = self._refine(
                        s, T[:, s], candidate[:, s], max_step, 3, q[0, s]
                    )
                if np.abs(candidate - q).max() < 1.0e-5:
                    break
                q = candidate
        report = self.check(T, q, O, max_step, clearance, pos_tol, rot_tol)
        if strict and not report["ok"]:
            raise ValueError(json.dumps(report, indent=2))
        return q, report


def solve_path(T, **kwargs):
    return PandaIK().solve_path(T, **kwargs)
