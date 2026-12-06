"""Reaching far over the table with the hand leaning away from its arm's base.

A hand pointing straight down reaches about 0.50 m out from its arm's base low over the table (0.42 m with the TCP 17 cm higher); leaned
40 degrees away from the base it reaches 0.66 / 0.60 m. These helpers lean the hand only as far as a point needs it, and let the lean
grow gradually along a Cartesian path (at most 4 degrees per point, with in-between points), so that a far place or put is solvable
where a vertical hand is not.

    from rdskills import leanreach as LR
    q, R, ok = LR.solve_down(ctx, arm, p, heading, ctx.q[arm])           # hand down at p, closing axis along `heading` (either way round),
                                                                         # leaning 0..60 deg, the least that solves
    traj, R, t, ok = LR.follow(ctx, arm, ctx.q[arm], pts, R0, t0=0.0)    # IK along Cartesian points, each from the previous solution; the
                                                                         # lean t (rad) only grows; traj = densified joint waypoints
    R_t = LR.lean(arm, p, R0, t)                                         # R0 with the approach tilted by t away from the arm's base

Run the joint waypoints with motion.Path. ok is False when a point has no solution even at 60 degrees (there is no fallback yet) or the
joint path jumps. Lesson from the task this came from: letting go while leaned and then rising straight up hooks cloth with the fingers
(a cuff was dragged back 13-15 cm); first withdraw about 3 cm along the fingers' own direction, then rise.

Merged 2026-11-11 from acct2-fold_clothes (rdskills/scripts/_fold_clothes_move.py: _np, LEANS, lean, solve_down, follow), bodies unchanged.
Held-out simulation with these functions: std s100 0-9 8/10, std s102 0-9 10/10, rnd s102 0-4 4/4, leans of 10-40 degrees followed on
the way; without leaning the hem's arc had no solution in 13 of 14 layouts. Not merged: let_go (carries the script's flag sync and
speed constants), follow_pts, line_pts.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import calib
from .kin import hand_rot
from .motion import densify


def _np(p):
    return np.asarray(p.cpu().numpy() if hasattr(p, "cpu") else p, dtype=np.float64)


LEANS = tuple(math.radians(t) for t in (0, 10, 20, 30, 40, 50, 60))  # how far the hand may lean away from its arm's base


def lean(arm, p, R0, t):
    """R0 with the approach (pointing down) tilted by t towards the direction away from the arm's base (a person reaching far over a
    table turns the wrist over the same way)."""
    if t == 0.0:
        return R0
    d = np.asarray(p[:2], dtype=np.float64) - np.asarray(calib.ARM_BASE_POS[arm][:2])
    d /= max(np.linalg.norm(d), 1e-9)
    k = np.array([d[1], -d[0], 0.0])  # rotating -z about k by +t moves it towards d
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Rk = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    return torch.tensor(Rk @ _np(R0), dtype=torch.float32)


def solve_down(ctx, arm, p, a, q_near, leans=LEANS):
    """IK for the hand down at p with the fingers closing along heading a (either way round: the one nearer q_near), leaning away
    from the base only as far as needed to reach. -> (q, R, ok)."""
    for t in leans:
        best = None
        for aa in (a, a + math.pi):
            R = lean(arm, p, hand_rot(aa), t)
            q, ok = ctx.arms.solve(arm, torch.tensor(p, dtype=torch.float32), R, q_near, seeds=32, iters=60)
            cost = float((q - q_near).abs().max()) + (0.0 if ok else 100.0)
            if best is None or cost < best[3]:
                best = (q, R, ok, cost)
        if best[2]:
            return best[0], best[1], True
    return best[0], best[1], False


def follow(ctx, arm, q0, pts, R0, t0=0.0, max_dt=math.radians(4)):
    """IK along Cartesian points, each from the previous solution. The hand keeps R0 leaned by t (away from the base); t only grows,
    by at most max_dt per point, and only when the point cannot be reached with less. -> (joint traj, final R, final t, ok)."""
    q, ok, traj, t = torch.as_tensor(q0, dtype=torch.float32), True, [], t0
    R = lean(arm, pts[0], R0, t) if pts else R0
    for p in pts:
        pt = torch.tensor(p, dtype=torch.float32)
        got = None
        for t_try in [t] + [tt for tt in LEANS if tt > t]:
            R_try = lean(arm, p, R0, t_try)
            q_try, good = ctx.arms.follow(arm, pt, R_try, q)
            if good:
                got = (q_try, R_try, t_try)
                break
        if got is None:
            ok = False
            got = (ctx.arms.follow(arm, pt, R, q)[0], R, t)
        q_new, R_new, t_new = got
        if t_new > t + max_dt:  # lean in gradually: put in-between points so the wrist turns at most max_dt per step
            n = int(math.ceil((t_new - t) / max_dt))
            for k in range(1, n):
                tk = t + (t_new - t) * k / n
                q, _ = ctx.arms.follow(arm, pt, lean(arm, p, R0, tk), q)
                traj.append(q)
        q, R, t = q_new, R_new, t_new
        traj.append(q)
    try:
        traj = densify(q0, traj, 0.1)
    except ValueError:
        ok = False
    return traj, R, t, ok
