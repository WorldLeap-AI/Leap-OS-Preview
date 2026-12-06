"""Motion helpers for scripts/insert_tubes.py: take a long round thing lying on the table from above across its axis, turn the hand
level so that the thing hangs straight down (its plain end down, the wrist camera on top), carry it, lower it into a round hole,
let go and back the hand out along its own axis. Where the thing sits in the hand comes from the grasp itself: the two fingers centre
it across the closing axis; along the hand's axis it sits where its axis was below the hand when the fingers closed (the axis height
of a round thing lying on a table is its radius, which the finger opening measures); along its own axis where it was taken.
Only the robot model, the calibrated table and the gripper reading are used."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from .. import calib
from ..kin import frame_from_axes, side_rot
from ..motion import Grip, Hold, JointMove, Line, safe_joint_move

TZ = calib.TABLE_Z
TIP = calib.TIP
FT = calib.FINGER_THICK


@dataclass
class Taken:
    """A rod in the hand. In the hand frame (approach a, closing u, third axis w = a x u) the rod's axis passes through
    TCP + delta * a and runs along w (its plain end at -s from the TCP)."""

    arm: int
    rod: object
    s: float  # distance from the plain end to where the fingers hold it
    delta: float  # the rod's axis lies this far along the hand's approach from the TCP
    r: float  # radius from the finger opening
    reading: float
    R_grasp: torch.Tensor
    info: dict = field(default_factory=dict)

    def tcp_for_tip(self, tip_xyz, R):
        """TCP that puts the plain end at tip_xyz with the hand at rotation R (whose w axis is vertical, up)."""
        R = np.asarray(R, dtype=np.float64)
        return np.asarray(tip_xyz, dtype=np.float64) - self.delta * R[:, 0] + self.s * R[:, 2]

    def tip_of(self, p, R):
        R = np.asarray(R, dtype=np.float64)
        return np.asarray(p, dtype=np.float64) + self.delta * R[:, 0] - self.s * R[:, 2]


def grasp_rotation(d):
    """Hand straight down, closing axis across the rod (horizontal), and its third axis w along the rod towards the capped end: after a
    quarter turn about the closing axis the hand is level, pointing along the rod, the wrist camera on top and the plain end down."""
    d3 = np.array([d[0], d[1], 0.0])
    d3 /= np.linalg.norm(d3)
    a = np.array([0.0, 0.0, -1.0])
    u = np.cross(d3, a)  # a x u = d  <=>  u = d x a
    return frame_from_axes(a, u)


def level_rotation(psi):
    """Hand level, pointing at heading psi, closing axis horizontal, third axis (wrist camera side) up."""
    return side_rot(psi, 0.0, flip=False)


def finger_boxes(p, R, half, depth=0.03):
    """Sample points of the two open fingers of a downward hand at TCP p (the lowest `depth` of them)."""
    R = np.asarray(R, dtype=np.float64)
    a, u, w = R[:, 0], R[:, 1], R[:, 2]
    out = []
    for s in (-1.0, 1.0):
        for du in (0.0, 0.5 * FT, FT):
            for dw in np.linspace(-0.011, 0.011, 4):
                for da in np.linspace(TIP - depth, TIP, 4):
                    out.append(p + a * da + s * (half + du) * u + dw * w)
    return np.array(out)


def plan_grasp(arms, arm, rod, q_now, obstacles, fracs=(0.64, 0.6, 0.68, 0.56, 0.72, 0.52, 0.48, 0.44, 0.4, 0.36), above=0.004, clear=0.005,
               hover=0.08, skip=()):
    """Where to take the rod: TCP on its axis at a fraction of its length from the plain end (above the middle first: it then hangs
    straight; nearer the plain end only when the fingers would touch something there), the fingers' lowest part clear of the obstacle
    points by `clear`; the IK for the hover pose and the grasp pose. -> dict or None."""
    R = grasp_rotation(rod.d)
    Rn = R.numpy().astype(np.float64)
    obs = None if obstacles is None or len(obstacles) == 0 else np.asarray(obstacles, dtype=np.float64)
    best = None
    for f in fracs:
        s = f * rod.length
        xy = rod.at(s)
        p = np.array([xy[0], xy[1], rod.z + above])
        for half in (rod.r + 0.016, rod.r + 0.010, rod.r + 0.007):
            if (f, round(half, 4)) in skip:
                continue
            if obs is not None:
                F = finger_boxes(p, Rn, half)
                dmin = float(np.min(np.linalg.norm(F[:, None, :] - obs[None], axis=-1)))
                if dmin < clear:
                    continue
            q_h, ok_h = arms.solve(arm, tuple(p + [0, 0, hover]), R, q_now, seeds=24, iters=60)
            if not ok_h:
                continue
            q_g, ok_g = arms.follow(arm, p, R, q_h, iters=40)
            if not ok_g:
                q_g, ok_g = arms.solve(arm, tuple(p), R, q_h, seeds=16, iters=60)
            if not ok_g:
                continue
            best = {"p": p, "R": R, "s": s, "half": half, "q_hover": q_h, "q": q_g, "frac": f}
            break
        if best is not None:
            break
    return best


def lag_z(arms, arm, q_cmd, q_meas):
    """How far the hand trails its command upwards (m): > 0 when something below stops it."""
    pc, _ = arms.fk(arm, q_cmd)
    pm, _ = arms.fk(arm, q_meas)
    return float(pm[2] - pc[2])


def rod_obstacle_points(rods, skip=None, step=0.01):
    """Points along the axes of lying rods (and around them at their radius): obstacles for the fingers."""
    out = []
    for k, rd in enumerate(rods):
        if k == skip or rd is None:
            continue
        n = np.array([-rd.d[1], rd.d[0]])
        for s in np.arange(-0.005, rd.length + 0.006, step):
            c = rd.at(s)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                off = rd.r * (math.cos(ang) * np.r_[n, 0.0] + math.sin(ang) * np.array([0, 0, 1.0]))
                out.append(np.r_[c, rd.z] + off)
    return np.array(out) if out else np.zeros((0, 3))


def box_points(centre, yaw, long, short, z_lo, z_hi, step=0.01):
    """Sample points on the outside of an upright box (x, y centre, heading of the long side)."""
    e = np.array([math.cos(yaw), math.sin(yaw)])
    n = np.array([-e[1], e[0]])
    out = []
    for z in np.arange(z_lo, z_hi + 1e-6, step):
        for a in np.arange(-0.5 * long, 0.5 * long + 1e-6, step):
            for b in (-0.5 * short, 0.5 * short):
                out.append(np.r_[centre + a * e + b * n, z])
        for b in np.arange(-0.5 * short, 0.5 * short + 1e-6, step):
            for a in (-0.5 * long, 0.5 * long):
                out.append(np.r_[centre + a * e + b * n, z])
    for a in np.arange(-0.5 * long, 0.5 * long + 1e-6, step):
        for b in np.arange(-0.5 * short, 0.5 * short + 1e-6, step):
            out.append(np.r_[centre + a * e + b * n, z_hi])
    return np.array(out)


def line_traj(arms, arm, q0, p0, p1, R0, R1=None, v=0.012, v_end=None, end_len=0.015, lim=0.08, eased=False, iters=12):
    """Joint waypoints of a straight Cartesian line (rotation slerped to R1 if given), like motion.Line but cheaper (warm-started IK
    with few iterations) and meant to run in a worker thread (ctx.call(..., pool="cpu")). -> (traj [q], ok)."""
    from ..motion import densify, ease, slerp_R

    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    R0 = np.asarray(R0.cpu().numpy() if hasattr(R0, "cpu") else R0, dtype=np.float64)
    R1 = None if R1 is None else np.asarray(R1.cpu().numpy() if hasattr(R1, "cpu") else R1, dtype=np.float64)
    length = float(np.linalg.norm(p1 - p0))
    rot_len = 0.0
    if R1 is not None:
        D = R0.T @ R1
        rot_len = math.acos(max(-1.0, min(1.0, (np.trace(D) - 1) / 2))) * 0.08
    total = max(length, rot_len)
    v_end = v_end or v
    s, stops = 0.0, []
    while s < total:
        s += v_end if total - s <= end_len else v
        stops.append(min(s, total))
    if eased and len(stops) > 2:
        stops = list(total * ease(len(stops)))
    q, ok, traj = torch.as_tensor(q0, dtype=torch.float32), True, []
    for st in stops or [0.0]:
        f = st / max(total, 1e-9)
        p = p0 + (p1 - p0) * f
        R = R0 if R1 is None else slerp_R(R0, R1, f)
        q, good = arms.follow(arm, p, torch.tensor(R, dtype=torch.float32), q, iters=iters)
        if not good:
            q, good = arms.follow(arm, p, torch.tensor(R, dtype=torch.float32), q, iters=40)
        ok &= good
        traj.append(q)
    if lim:
        traj = densify(q0, traj, lim)
    return traj, bool(ok)
