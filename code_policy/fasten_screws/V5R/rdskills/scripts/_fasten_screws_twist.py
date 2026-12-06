"""Turning a held part about the hand's own approach axis (joint 6): screwing a nut onto a threaded end, a cap onto a bottle, a knob.

The hand keeps the TCP on the observed axis with the requested downward advance per turn.

Joint 6 has a limited range (+-pi on the X5), so a long turn is a ratchet: grip at the low end of the joint-6 window, turn to the high
end, open, turn back, grip again. For a part with n-fold symmetry (a hex nut: 6) the fingers line up with it again every 2 pi / n.
Sign: with the hand pointing straight down, + on joint 6 turns clockwise seen from above (tightens a right-hand thread, which is what
almost every screw has: common knowledge, not a scene fact).
"""

from __future__ import annotations

import math

import numpy as np
import torch

J6_LO, J6_HI = -math.pi, math.pi


def twist_window(j6, fold, margin=0.05):
    """For a part with `fold`-fold symmetry held at joint 6 = j6: the lowest and highest joint-6 values (within the limits) at which the
    fingers line up with the part again. A screwing cycle grips at the low one, turns to the high one, lets go, turns back."""
    step = 2 * math.pi / fold
    lo = j6 - step * math.floor((j6 - (J6_LO + margin)) / step)
    hi = lo + step * math.floor(((J6_HI - margin) - lo) / step)
    return lo, hi


def sym_headings(heading, fold):
    """Closing-axis headings that put the fingers across a `fold`-fold symmetric part (hex nut: every 60 deg), wrapped to [-pi, pi)."""
    step = 2 * math.pi / fold
    return [((heading + k * step + math.pi) % (2 * math.pi)) - math.pi for k in range(fold)]


class Twist:
    """Ratchet stroke about the measured vertical axis. The hand advances by lead per turn."""

    def __init__(self, arms, arm, q0, axis_xy, z0, angle, lead, grip, w=0.15, ease=4, settle_tol=0.02, cap=20, what="twist"):
        self.arms, self.arm, self.grip, self.settle_tol, self.cap, self.what = arms, arm, grip, settle_tol, cap, what
        self.axis = (float(axis_xy[0]), float(axis_xy[1]))
        self.z0, self.lead = float(z0), float(lead)
        n = max(2, int(math.ceil(abs(angle) / w)) + ease)
        self.ths = []
        for i in range(1, n + 1):
            t = i / n
            s = 3 * t * t - 2 * t * t * t if ease else t
            self.ths.append(angle * s)
        self.q0 = torch.as_tensor(q0, dtype=torch.float32).clone()
        self.angle = angle
        self.ok = True
        self.z_cmd = self.z0
        self.traj = []
        q = self.q0.clone()
        for th in self.ths:
            q = self._solve(th, self.z0 - self.lead * th / (2 * math.pi), q)
            self.traj.append(q)
        self.i, self.t = 0, 0

    def _solve(self, th, z, q_prev):
        qt = self.q0.clone()
        qt[5] = self.q0[5] + th
        _, R = self.arms.fk(self.arm, qt)
        q_try = q_prev.clone()
        q_try[5] = qt[5]
        q, good = self.arms.follow(self.arm, np.array([self.axis[0], self.axis[1], z]), R, q_try)
        self.ok &= bool(good)
        return q

    def step(self, q, grip):
        self.t += 1
        k = min(self.i, len(self.ths) - 1)
        ref = self.traj[k]
        self.z_cmd = self.z0 - self.lead * self.ths[k] / (2 * math.pi)
        self.i += 1
        done = self.i >= len(self.ths) and (float((ref - q).abs().max()) < self.settle_tol or self.t >= len(self.ths) + self.cap)
        return ref, self.grip, done

    @property
    def goal_q(self):
        return self.traj[-1]
