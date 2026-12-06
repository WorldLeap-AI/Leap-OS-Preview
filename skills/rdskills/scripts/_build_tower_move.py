"""Motion helpers for the tower script: pure robot kinematics, nothing about objects.

Hands tilted about their closing axis (a held piece stays level when the grasp and the placement use the same tilt), Cartesian lines
whose hand turns about the vertical only (cosine speed, joint steps capped), two hands following translated polylines in lockstep
(one long thing held by both hands), an integral joint servo (an arm sags under load) and a joint-waypoint follower.
Ported from the old two-arm stacking expert's motion skills; every function here uses only the robot model (rdskills.kin.Arms).
Motions follow the library's motion protocol: step(q, grip) -> (joint target, gripper command, done), `what`, `goal_q`.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib

TIP = calib.TIP  # fingertip centre beyond the TCP along the approach


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def wrap_half(a):
    """Angle modulo pi into [-pi/2, pi/2) (a box looks the same turned by 180 deg)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def hand(a, sgn=1.0, th=0.0):
    """Hand rotation (columns: approach, closing axis, approach x closing) as float64 (3, 3): closing axis along (cos a, sin a, 0), the
    approach tilted by th about it, its horizontal part along sgn * (-sin a, cos a)."""
    c = np.array([math.cos(a), math.sin(a), 0.0])
    n = sgn * np.array([-math.sin(a), math.cos(a), 0.0])
    d = math.sin(th) * n + np.array([0.0, 0.0, -math.cos(th)])
    return np.stack((d, c, np.cross(d, c)), 1)


def tcp_for(grip_point, R):
    """TCP that puts the fingertip centre at grip_point for hand rotation R."""
    return np.asarray(grip_point, dtype=np.float64) - TIP * np.asarray(R)[:, 0]


def pose(arms, arm, q):
    p, R = arms.fk(arm, q)
    return p.numpy().astype(np.float64), R.numpy().astype(np.float64)


def closing_angle(R):
    """Heading of a hand's closing axis in the table plane."""
    return math.atan2(float(R[1, 1]), float(R[0, 1]))


def tilt_of(R):
    """Angle of the approach from straight down."""
    return math.acos(max(-1.0, min(1.0, -float(R[2, 0]))))


def follow(arms, arm, pos, R, q0, iters=24):
    """IK from a nearby solution, stopping as soon as it has converged (stays on q0's branch). -> (q, ok)."""
    pb, rb = arms._targets(arm, np.asarray(pos, dtype=np.float32), np.asarray(R, dtype=np.float32))
    q = torch.as_tensor(q0, dtype=torch.float32)[None]
    done, pe, re = 0, torch.ones(1), torch.ones(1)
    while done < iters:
        q, pe, re = arms.kin.ik(q, pb[None], rb[None], arms.q_lo, arms.q_hi, iters=4)
        done += 4
        if float(pe[0]) < 2e-4 and float(re[0]) < 2e-3:
            break
    return q[0], bool(pe[0] < 0.003 and re[0] < 0.03)


def solve(arms, arm, pos, R, q_near, seeds=24, iters=40):
    return arms.solve(arm, tuple(float(v) for v in pos), torch.as_tensor(np.asarray(R, dtype=np.float32)), q_near, seeds=seeds, iters=iters)


def high_enough(arms, arm, q, z_min):
    """Every joint frame of the arm above z_min (a cheap table clearance check)."""
    _, jp, _ = arms.kin.fk(torch.as_tensor(q, dtype=torch.float32)[None])
    return bool((jp[0, 1:, 2] + arms.base[arm][2] > z_min).all())


def densify(q0, traj, jmax):
    """Joint points inserted so that no step moves any joint more than jmax (a whip throws what the hand holds)."""
    out, prev = [], torch.as_tensor(q0, dtype=torch.float32)
    for q in traj:
        d = float((q - prev).abs().max())
        n = int(math.ceil(d / jmax)) if jmax else 1
        for j in range(1, n):
            out.append(prev + (q - prev) * (j / n))
        out.append(q)
        prev = q
    return out


def cos_stops(length, v, v_min=0.002):
    """Arc-length samples with a cosine-shaped speed (slow start and end): peak speed v, never below v_min."""
    if length < 1e-6:
        return [0.0]
    n = max(2, int(math.ceil(1.6 * length / v)))
    s = [length * 0.5 * (1 - math.cos(math.pi * (k / n))) for k in range(1, n + 1)]
    out, last = [], 0.0
    for x in s:
        if x - last >= v_min or x == s[-1]:
            out.append(x)
            last = x
    return out


def rot_line(arms, arm, q0, p0, p1, R0, dyaw=0.0, v=0.01, jmax=None, v_min=0.002):
    """Joint waypoints for a straight Cartesian line p0 -> p1 while the hand turns by dyaw about the vertical. -> (traj, ok)."""
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    R0 = np.asarray(R0, dtype=np.float64)
    length = max(float(np.linalg.norm(p1 - p0)), abs(dyaw) * 0.06)
    q, ok, traj = torch.as_tensor(q0, dtype=torch.float32), True, []
    for st in cos_stops(length, v, v_min):
        f = st / max(length, 1e-9)
        q, good = follow(arms, arm, p0 + (p1 - p0) * f, rz(dyaw * f) @ R0, q)
        ok &= good
        traj.append(q)
    if jmax:
        traj = densify(q0, traj, jmax)
    return traj, ok


def poly_traj(arms, arm, q0, pts, R0, yaws=None, v=0.01, jmax=None):
    """Joint waypoints along a polyline; yaws[k] = hand turn about the vertical (relative to R0) reached at pts[k]."""
    yaws = yaws or [0.0] * len(pts)
    q, ok, out = torch.as_tensor(q0, dtype=torch.float32), True, []
    R0 = np.asarray(R0, dtype=np.float64)
    for k in range(len(pts) - 1):
        tr, good = rot_line(arms, arm, q, pts[k], pts[k + 1], rz(yaws[k]) @ R0, yaws[k + 1] - yaws[k], v, jmax)
        ok &= good
        out += tr
        q = tr[-1] if tr else q
    return out, ok


def dual_lines(arms, q0s, pts0, pts1, R0s, v=0.006, jmax=0.04):
    """Both arms along polylines with the same samples at the same arc-length fractions (lockstep); the two polylines are translations of
    each other when both hands hold one thing. -> (traj0, traj1, ok), densified with the same factor for both."""
    trajs, ok = [[], []], True
    qs = [torch.as_tensor(q0s[0], dtype=torch.float32), torch.as_tensor(q0s[1], dtype=torch.float32)]
    for k in range(len(pts0) - 1):
        seg = [(np.asarray(p[k], dtype=np.float64), np.asarray(p[k + 1], dtype=np.float64)) for p in (pts0, pts1)]
        length = max(float(np.linalg.norm(b - a)) for a, b in seg)
        for st in cos_stops(length, v):
            f = st / max(length, 1e-9)
            for a in (0, 1):
                p = seg[a][0] + (seg[a][1] - seg[a][0]) * f
                qs[a], good = follow(arms, a, p, R0s[a], qs[a])
                ok &= good
                trajs[a].append(qs[a])
    out, prev = [[], []], [qs0.clone() for qs0 in (torch.as_tensor(q0s[0], dtype=torch.float32), torch.as_tensor(q0s[1], dtype=torch.float32))]
    for i in range(len(trajs[0])):
        d = max(float((trajs[a][i] - prev[a]).abs().max()) for a in (0, 1))
        n = int(math.ceil(d / jmax)) if jmax else 1
        for j in range(1, n + 1):
            for a in (0, 1):
                out[a].append(prev[a] + (trajs[a][i] - prev[a]) * (j / max(n, 1)))
        prev = [trajs[0][i], trajs[1][i]]
    return out[0], out[1], ok


class Traj:
    """Follow joint waypoints, one per control step; done at the last one once the arm is within settle_tol or has stopped getting
    nearer. grip: a command or a function of the waypoint index."""

    def __init__(self, traj, grip, settle_tol=0.012, cap_extra=30, what="traj"):
        self.traj = [torch.as_tensor(q, dtype=torch.float32) for q in traj] or [None]
        self.grip, self.settle_tol, self.what = grip, settle_tol, what
        self.cap = len(self.traj) + cap_extra
        self.i, self.t = 0, 0
        self.best, self.flat = 9.0, 0

    @property
    def goal_q(self):
        return self.traj[-1]

    def step(self, q, grip):
        self.t += 1
        if self.traj[0] is None:  # nothing to do
            self.traj = [q.clone()]
        ref = self.traj[min(self.i, len(self.traj) - 1)]
        self.i += 1
        done = False
        if self.i >= len(self.traj):
            err = float((self.traj[-1] - q).abs().max())
            self.flat = self.flat + 1 if err > self.best - 0.002 else 0
            self.best = min(self.best, err)
            done = err < self.settle_tol or self.t >= self.cap or (self.flat >= 3 and err < 0.06)
        g = self.grip(self.i) if callable(self.grip) else self.grip
        return ref, g, done


class Servo:
    """Hold a joint goal precisely: command = goal + integrated error (the arm sags under load)."""

    def __init__(self, goal, grip, tol=0.0015, gain=0.5, cap=10, min_t=2, what="servo"):
        self.goal = torch.as_tensor(goal, dtype=torch.float32)
        self.grip, self.tol, self.gain, self.cap, self.min_t, self.what = grip, tol, gain, cap, min_t, what
        self.acc = torch.zeros_like(self.goal)
        self.t, self.ok, self.err = 0, 0, 9.0

    @property
    def goal_q(self):
        return self.goal

    def step(self, q, grip):
        self.t += 1
        err = self.goal - q
        self.err = float(err.abs().max())
        self.acc = (self.acc + self.gain * err).clamp(-0.05, 0.05)
        self.ok = self.ok + 1 if self.err < self.tol else 0
        done = (self.ok >= 2 and self.t >= self.min_t) or self.t >= self.cap
        return self.goal + self.acc, self.grip, done


class Seq:
    """Several motions one after the other as one motion (None entries skipped)."""

    def __init__(self, motions, what=None):
        self.motions = [m for m in motions if m is not None]
        self.k = 0
        self.what = what or (self.motions[0].what if self.motions else "seq")

    @property
    def goal_q(self):
        return self.motions[-1].goal_q

    def step(self, q, grip):
        if not self.motions:
            return q.clone(), grip, True
        target, cmd, done = self.motions[self.k].step(q, grip)
        if done and self.k + 1 < len(self.motions):
            self.k += 1
            done = False
        return target, cmd, done
