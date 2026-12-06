"""Planning for hanging a cup by its handle on a peg (adapted from an earlier mesh-based expert; every geometric input here comes from
perception: the cup's body circle, handle heading/reach/height range, and the peg's axis line).

The way the human demonstrations do it: pinch the rim from above on the arm's own side, about 72 deg around from the handle; turn the cup
so that the handle points up and the cup's mouth faces the robot, tipped up ~28 deg; bring the handle's hole onto the peg's axis line
beyond the tip; slide in along the peg; open; back the fingers off the rim along the hand's approach axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from .. import calib, grasp as G
from ..kin import frame_from_axes

TZ = calib.TABLE_Z
GRASP_PHI = math.radians(72.0)  # rim point this far around from the handle, on the arm's own side (human demos)
GRASP_DEPTH = 0.028  # TCP this far below the rim (human demos: 11-40 mm, median 28)
PHI_OFFSETS = tuple(math.radians(v) for v in (0.0, 20.0, -20.0, 40.0, -40.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 180.0))
import os  # noqa: E402

MOUTH_UPS = tuple(math.radians(float(v)) for v in os.environ.get("RDSK_HANG_MOUTHS", "28,14,42,0,56").split(","))  # cup mouth above level when hung (demos: ~28)
# [src:rl] the handle's hole is taken this far inside the middle of the measured handle (between the body and the handle's measured
# outermost reach): a placement correction for the handle's outer bar. Dose curve (fix_o4 runs/d1, 2026-11-18: hang_rl4's 303 saved
# lifts of development seeds 200-203, restarted once per setting, outcome = the cup hangs by simulator truth): 1.5 / 3.5 / 5.5 mm hung
# 93.4 / 94.1 / 94.7 %, paired against 3.5 mm net -2 / +2 (lines 4.9): flat; the middle of the stretch tried
HOLE_IN = 0.0035
FRAC = 0.45  # handle's hole this far along the peg from the pole (the peg's middle)
OUT = 0.035  # the slide starts this far beyond the peg's tip
# [src:rl] the pinch point this far inside the wall's measured outer radius: a placement correction for where the fingers take the wall
# (the wall's thickness itself is read from the gripper once closed). Same dose curve: 1.5 / 3 / 4.5 mm hung 92.4 / 94.1 / 93.7 %;
# 1.5 mm is worse (paired against 3 mm net -5, line 4.5), 3 and 4.5 mm are level (net -1, line 6.6): the middle of that flat stretch
PINCH_IN = 0.00375
# [src:hand-set] fingertips come down this far either side of the pinch point (room for a wall and for the radius' error; closing then
# goes on until the fingers touch the wall)
OPEN_HALF = 0.025


def _T(R, p):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)
    T[:3, 3] = np.asarray(p, dtype=np.float64)
    return T


def reachable_xy(xy, reach=0.66):
    """A table point one of the arms can get a hand to (within `reach` of an arm's base, horizontally): where things to pick can be."""
    from ..calib import ARM_BASE_POS as ARM_BASE

    return any(math.hypot(float(xy[0]) - b[0], float(xy[1]) - b[1]) <= reach for b in ARM_BASE)


def rim_grasp(cs, arm, dphi=0.0, flip=False, pinch_in=PINCH_IN):
    """A pinch on the rim of cup shape `cs` for `arm` (0 left, 1 right). -> grasp.Grasp (top grasp, no lean, closing axis radial)."""
    side = 1.0 if arm == 1 else -1.0
    phi = cs.handle - side * GRASP_PHI + dphi  # the right hand goes clockwise from the handle (288 deg), the left one counter-clockwise
    rad = np.array([math.cos(phi), math.sin(phi)])
    # the wall where the fingers take it (a cup narrower at the rim than lower down was pinched 3 mm outside its wall, and dropped:
    # V1R held-out, tasks_dev/hang_mugs/eval_grasp.py)
    rr = (cs.r_grip if getattr(cs, "r_grip", None) else cs.r) - pinch_in
    # (one conical cup model slides out of this pinch on every lift; tipping the pads to its measured lean, or pinching it higher up,
    # made it worse on held-out s102 0-9, so the depth stays the demos' median for every cup)
    z_tcp = TZ + cs.height - GRASP_DEPTH
    p = np.array([cs.centre[0] + rr * rad[0], cs.centre[1] + rr * rad[1], z_tcp])
    sign = -side if not flip else side  # closing axis inward for the right hand, outward for the left (wrist camera on the same side)
    ang = phi if sign > 0 else phi + math.pi
    g = G.Grasp(p, ang, OPEN_HALF, 0.0, 0.0, z_tcp - TZ - G.TIP, False, "rim", (0.0,))  # cw (the wall between the fingers): read once closed
    g.info.update(phi_deg=round(math.degrees(phi), 1), dphi_deg=round(math.degrees(dphi), 1), flip=flip)
    return g


def hand_R(g):
    """The hand rotation plan_pick will use for this grasp (no lean, no flip; the closing axis tipped by g.roll as plan_pick does)."""
    from ..kin import hand_rot

    R = hand_rot(g.ang, 0.0).numpy().astype(np.float64)
    if g.roll:
        k = np.array([-math.sin(g.ang), math.cos(g.ang), 0.0])
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        R = (np.eye(3) + math.sin(g.roll) * K + (1.0 - math.cos(g.roll)) * (K @ K)) @ R
    return R


def peg_frame(peg):
    """Axes of a peg: x along it (outwards), z square to it in the vertical plane through it (up), y = z x x; and the level direction
    square to the peg that points towards the robot (-y side)."""
    d = np.asarray(peg.d, dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0])
    hz = up - (up @ d) * d
    hz /= np.linalg.norm(hz)
    hy = np.cross(hz, d)
    toward = hy if hy[1] < 0 else -hy
    return d, hz, toward


def hole_local(cs, hole_in=HOLE_IN):
    """Centre of the handle's hole in the cup frame (x toward the handle from the axis, z above the table): the middle of the measured
    handle (body radius .. the handle's reach, its height range), hole_in toward the body."""
    return np.array([0.5 * (cs.r + cs.reach) - hole_in, 0.0, 0.5 * (cs.h_lo + cs.h_hi)])


def rot_axis(k, ang):
    """Rotation matrix by `ang` about the unit vector k (right hand)."""
    k = np.asarray(k, dtype=np.float64) / float(np.linalg.norm(k))
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def hang_poses_rel(cs, rel, peg, mouth_up, frac=FRAC, out=OUT, hole_in=HOLE_IN):
    """TCP poses (4x4) for the hang given the hand's pose in the cup frame `rel`: the handle's hole on the peg's axis `out` beyond the
    tip (pre) and at `frac` along it (goal), the cup turned handle up, mouth toward the robot tipped up by `mouth_up`."""
    d, hz, toward = peg_frame(peg)
    c, s = math.cos(mouth_up), math.sin(mouth_up)
    hdir = c * hz - s * toward
    mouth = c * toward + s * hz
    Rg = np.stack((hdir, np.cross(mouth, hdir), mouth), 1)
    target = peg.at(frac)
    origin = target - Rg @ hole_local(cs, hole_in)
    Cg = _T(Rg, origin)
    Cp = _T(Rg, origin + ((1.0 - frac) * peg.length + out) * d)
    return Cp @ rel, Cg @ rel


def hang_poses(cs, T_grasp, peg, mouth_up, frac=FRAC, out=OUT, hole_in=HOLE_IN):
    """hang_poses_rel for a cup held rigidly as it was grasped (TCP pose T_grasp, 4x4, with the cup standing as measured)."""
    return hang_poses_rel(cs, np.linalg.inv(cs.frame()) @ T_grasp, peg, mouth_up, frac, out, hole_in)


def turned_rel(cs, T_grasp, T_now, axis, ang):
    """The hand's pose in the cup frame after the cup turned by `ang` about `axis` through the TCP (the pinch is a hinge)."""
    rel = np.linalg.inv(cs.frame()) @ T_grasp
    C = T_now @ np.linalg.inv(rel)  # the cup, had it stayed put in the fingers
    Rk = rot_axis(axis, ang)
    p = T_now[:3, 3]
    C2 = _T(Rk @ C[:3, :3], p + Rk @ (C[:3, 3] - p))
    return np.linalg.inv(C2) @ T_now


@dataclass
class HangPlan:
    arm: int
    grasp: object
    peg: object
    mouth_up: float
    T_pre: np.ndarray
    T_goal: np.ndarray
    q_pre: torch.Tensor
    q_goal: torch.Tensor
    info: dict = field(default_factory=dict)


def plan_hang(arms, cs, arm, pegs, q_now, lift=0.10, pinch_in=PINCH_IN, hole_in=HOLE_IN):
    """The first (grasp offset, peg, mouth angle) for which the pick (pre-grasp, grasp, lift) and the hang (pre, goal) all have IK
    solutions for `arm`. pegs: candidates in order of preference. -> HangPlan or None."""
    for dphi in PHI_OFFSETS:
        for flip in (False, True):
            g = rim_grasp(cs, arm, dphi, flip, pinch_in)
            R = hand_R(g) if not flip else hand_R(g)
            pos = g.pos.copy()
            T_grasp = _T(R, pos)
            a = R[:, 0]
            poses = [(pos - 0.08 * a, R), (pos, R), (pos + np.array([0.0, 0.0, lift]), R)]
            sol = arms.solve_many(arm, [(torch.tensor(p, dtype=torch.float32), torch.tensor(Rm, dtype=torch.float32)) for p, Rm in poses], q_now)
            if not all(ok for _, ok in sol):
                continue
            q_lift = sol[2][0]
            for peg in pegs:
                hp = []
                for mu in MOUTH_UPS:
                    T_pre, T_goal = hang_poses(cs, T_grasp, peg, mu, hole_in=hole_in)
                    hp.append((mu, T_pre, T_goal))
                flat = []
                for mu, T_pre, T_goal in hp:
                    flat += [(torch.tensor(T_pre[:3, 3], dtype=torch.float32), torch.tensor(T_pre[:3, :3], dtype=torch.float32)),
                             (torch.tensor(T_goal[:3, 3], dtype=torch.float32), torch.tensor(T_goal[:3, :3], dtype=torch.float32))]
                s2 = arms.solve_many(arm, flat, q_lift, seeds=16, iters=50)
                for k, (mu, T_pre, T_goal) in enumerate(hp):
                    (qp, okp), (qg, okg) = s2[2 * k], s2[2 * k + 1]
                    if okp and okg and float((qp - qg).abs().max()) < 1.0:
                        return HangPlan(arm, g, peg, mu, T_pre, T_goal, qp, qg,
                                        {"dphi_deg": round(math.degrees(dphi), 1), "flip": flip, "mouth_deg": round(math.degrees(mu), 1),
                                         "peg": peg.row(), "pre": np.round(T_pre[:3, 3], 4).tolist(), "goal": np.round(T_goal[:3, 3], 4).tolist()})
    return None
