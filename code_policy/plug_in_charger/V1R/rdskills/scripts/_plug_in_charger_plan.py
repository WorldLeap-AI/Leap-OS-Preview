"""Grasp, turn and insertion planning for the plug-in script (rdskills/scripts/plug_in_charger.py). Robot model only (IK of the two arms);
every pose of the plug and the socket comes from what the script measured.

Plug frame (right-handed): Yc = from the blades into the body (the blades point along -Yc), O = midpoint of the blade roots on the body's
end face, at the blades' height. Lying on the table: Zc up. Plugged in: Yc up (blades down), Xc along the outlet's slot-to-slot line.

The grasp (robot-side choice, not a task fact): the fingers close across the body (along Xc); the approach is tilted `beta` from straight
down towards the blades, so that after the hand turns the plug blades-down it points forward and `beta` below level, which keeps a whole
side of the table in reach. The hand-to-plug transform stays as grasped (the fingers centre the body across their closing axis; the
grasp height is set against the table) and is reused for the insertion pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

PRE = 0.05  # back off along the approach before the grasp
LIFT = 0.07
HIGH = 0.06  # plug root this far above the face at the end of the carry
PRE_INSERT = 0.025
PRESS = 0.003  # aim the blade roots this far below the face (the body stops on the face; the rest is pressure)
BACK = 0.05
GRASP_Z = 0.003  # TCP above the blades' plane at the grasp
BETAS = (15.0, 10.0, 20.0, 25.0, 5.0, 30.0)
# relay spots: where both arms reach (between the arms, near the robot), and yaws of the plug's Xc there (deg)
SPOTS = [(sx, sy) for sy in (-0.21, -0.235, -0.185) for sx in (0.0, 0.02, -0.02, 0.04, -0.04)]
SPOT_YAWS = (0.0, 10.0, -10.0, 20.0, -20.0)
CLEAR_ARMS = 0.12  # skeleton distance kept from the other arm standing at its start pose (two links ~4 cm thick each, plus margin)


def T(x):
    return torch.tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32)


def hand_rot(Xc, Yc, Zc, beta):
    """Hand rotation (columns: approach = link6 x, closing axis, link6 z) for fingers across Xc, approach tilted beta from -Zc towards -Yc."""
    x6 = -math.sin(beta) * Yc - math.cos(beta) * Zc
    y6 = -Xc
    z6 = np.cross(x6, y6)
    return np.stack((x6, y6, z6), 1)


def frame_flat(root_xy, z_blade, ydir):
    """The plug lying on the table: (O, Xc, Yc, Zc)."""
    Yc = np.array([ydir[0], ydir[1], 0.0])
    Yc /= np.linalg.norm(Yc)
    Zc = np.array([0.0, 0.0, 1.0])
    Xc = np.cross(Yc, Zc)
    return np.array([root_xy[0], root_xy[1], z_blade]), Xc, Yc, Zc


def frame_in(c_xy, across, z, flip):
    """The plug plugged into an outlet (blades down, blade-to-blade line along `across`): (O, Xc, Yc, Zc)."""
    Xc = np.array([across[0], across[1], 0.0]) * (-1.0 if flip else 1.0)
    Xc /= np.linalg.norm(Xc)
    Yc = np.array([0.0, 0.0, 1.0])
    Zc = np.cross(Xc, Yc)
    return np.array([c_xy[0], c_xy[1], z]), Xc, Yc, Zc


@dataclass
class Hold:
    """Where the TCP sits in the plug frame: TCP = O + x * Xc + y * Yc + z * Zc (x: the body's centre line beside the blades' midpoint;
    the fingers centre the body there)."""

    x: float
    y: float
    z: float
    beta: float

    def pose(self, frame):
        O, Xc, Yc, Zc = frame
        return O + self.x * Xc + self.y * Yc + self.z * Zc, hand_rot(Xc, Yc, Zc, self.beta)


def apart(arms, arm, qs, q_other):
    """Whether `arm` at each of the joint vectors qs keeps CLEAR_ARMS from the other arm at q_other (an arm reaching across the
    middle can run into the other one)."""
    from ..motion import skeleton_clearance

    for q in qs:
        d = skeleton_clearance(arms, q, q_other) if arm == 0 else skeleton_clearance(arms, q_other, q)
        if d < CLEAR_ARMS:
            return False
    return True


def _solve(arms, arm, p, R, q_near, seeds=32):
    return arms.solve(arm, T(p), T(R), q_near, seeds=seeds, iters=50)


def _follow(arms, arm, p, R, q0):
    return arms.follow(arm, T(p), T(R), q0, iters=40)


def plan_grasp(arms, arm, frame, hold: Hold, q_near, obstacles=None):
    """Pre-grasp (backed off along the approach), grasp, lift. -> dict or None."""
    tcp, R = hold.pose(frame)
    q_pre, ok = _solve(arms, arm, tcp - PRE * R[:, 0], R, q_near)
    if not ok:
        return None
    if obstacles is not None and not bool(arms.clear(arm, q_pre[None], table_margin=0.005, obstacles=obstacles, obstacle_margin=0.01)[0]):
        return None
    q_g, ok = _follow(arms, arm, tcp, R, q_pre)
    if not ok:
        return None
    q_l, ok = _follow(arms, arm, tcp + np.array([0.0, 0.0, LIFT]), R, q_g)
    if not ok:
        return None
    return {"tcp": tcp, "R": R, "q_pre": q_pre, "q_g": q_g, "q_l": q_l, "beta": hold.beta}


def plan_insert(arms, arm, outlets, z_face, hold: Hold, q_near):
    """The first outlet (in the given order) and flip whose insertion pose and the pose HIGH above it the arm reaches. -> dict or None."""
    for k, o in enumerate(outlets):
        best = None
        for flip in (0, 1):
            fr = frame_in(o.c, o.across, z_face - PRESS, flip)
            tcp, R = hold.pose(fr)
            q_hi, ok = _solve(arms, arm, tcp + np.array([0.0, 0.0, HIGH + PRESS]), R, q_near)
            if not ok:
                continue
            q_i, ok = _follow(arms, arm, tcp, R, q_hi)
            if not ok:
                continue
            travel = float((q_hi - q_near).abs().max())
            if best is None or travel < best[0] - 0.3:
                best = (travel, {"k": k, "flip": flip, "tcp": tcp, "R": R, "q_hi": q_hi, "q_i": q_i, "outlet": o})
        if best is not None:
            return best[1]
    return None


@dataclass
class Plan:
    mode: str  # "direct" | "relay" | "none"
    arm: int = -1  # the arm that inserts
    giver: int = -1
    hold: Hold | None = None
    hold_give: Hold | None = None
    grasp: dict | None = None
    give: dict | None = None
    place: dict | None = None
    spot: tuple | None = None
    insert: dict | None = None
    info: dict = field(default_factory=dict)


def plan_all(arms, q_home, flat, hold_xy, outlets, z_face, ins_first, obstacles=None, keep_out=None, spot_clear=0.035):
    """Direct (one arm grasps and inserts) if any arm can, the socket's side first; else relay (the plug's side arm lays it down where
    the other arm can take it with an insertable grasp). flat = the plug's frame on the table; hold_xy = (x, y) of the TCP in it;
    keep_out(xy) -> distance from a table point to the socket (relay spots keep spot_clear from it). -> Plan."""
    hx, hy = hold_xy
    O = flat[0]
    order = (ins_first, 1 - ins_first)
    for arm in order:
        for b in BETAS:
            hold = Hold(hx, hy, GRASP_Z, math.radians(b))
            g = plan_grasp(arms, arm, flat, hold, q_home[arm], obstacles)
            if g is None:
                continue
            i = plan_insert(arms, arm, outlets, z_face, hold, g["q_l"])
            if i is None:
                continue
            if not apart(arms, arm, (g["q_pre"], g["q_g"], g["q_l"], i["q_hi"], i["q_i"]), q_home[1 - arm]):
                continue
            return Plan("direct", arm=arm, hold=hold, grasp=g, insert=i, info={"beta": b})
    # relay
    giver0 = 0 if O[0] < 0 else 1
    for b in BETAS:
        hold = Hold(hx, hy, GRASP_Z, math.radians(b))
        for take in order:
            for giver in (1 - take,):
                ga = None
                for bg in (b, 0.0, 10.0, 20.0, 30.0):
                    hg = Hold(hx, hy, GRASP_Z, math.radians(bg))
                    ga = plan_grasp(arms, giver, flat, hg, q_home[giver], obstacles)
                    if ga is not None:
                        break
                if ga is None:
                    continue
                for sx, sy in SPOTS:
                    if keep_out is not None and keep_out((sx, sy)) < spot_clear + hy:
                        continue
                    for syaw in SPOT_YAWS:
                        a = math.radians(syaw)
                        ydir = np.array([-math.sin(a), math.cos(a)])
                        spot = frame_flat((sx, sy), O[2], ydir)
                        pa = plan_grasp(arms, giver, spot, hg, ga["q_l"])
                        if pa is None:
                            continue
                        tb = plan_grasp(arms, take, spot, hold, q_home[take])
                        if tb is None:
                            continue
                        i = plan_insert(arms, take, outlets, z_face, hold, tb["q_l"])
                        if i is None or not apart(arms, take, (i["q_hi"], i["q_i"]), q_home[giver]):
                            continue
                        return Plan("relay", arm=take, giver=giver, hold=hold, hold_give=hg, grasp=tb, give=ga, place=pa, spot=(sx, sy, syaw), insert=i,
                                    info={"beta": b, "beta_give": round(math.degrees(hg.beta)), "giver_own_side": giver == giver0})
    return Plan("none")
