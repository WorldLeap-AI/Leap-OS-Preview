"""Motions for putting slices into a toaster: take a standing slice out of a rack by the middle of its top edge, carry it hanging,
lower it into a slot, let go; press a lever down with closed fingers.

The choreography (grip a thin plate at the middle of its top edge so that it hangs straight, lift a little, slide it out in its own
plane, release with the fingertips just over the rim, press from the outside of a lever) is adapted from an earlier mesh-based expert;
every pose here comes from the measured slice, slot and lever (see _make_toast_see.py), the robot model and the gripper reading.

Common-sense priors written where they are used: a slice of bread is a thin, roughly square plate; held at one point of an edge it
turns in the fingers until its centre of mass hangs under them; a toaster's lever goes down when pushed from above.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from .. import calib, skills as S
from ..kin import frame_from_axes, rotvec_from_matrix
from ..motion import Grip, Hold, JointMove

TZ = calib.TABLE_Z
TIP = calib.TIP
FLIP = torch.diag(torch.tensor([1.0, -1.0, -1.0]))  # half a turn about the approach axis (the two fingers are alike)
Z = np.array([0.0, 0.0, 1.0])


@dataclass
class Slice:
    """A standing slice as measured: c its middle (x, y, z), n its unit normal (horizontal), u the unit horizontal direction in its
    plane, top the height of its top edge, width its extent along u."""

    c: np.ndarray
    n: np.ndarray
    u: np.ndarray
    top: float
    width: float
    info: dict = field(default_factory=dict)


@dataclass
class Slot:
    """A toaster slot: c its middle on the rim plane (x, y, z = rim height), d the unit horizontal direction along it, half its half
    length, wide its width."""

    c: np.ndarray
    d: np.ndarray
    half: float
    wide: float
    info: dict = field(default_factory=dict)


@dataclass
class Lever:
    """The point to press (x, y, z of the lever's top there) and the horizontal direction pointing out of the toaster (away from its
    body) at the lever."""

    p: np.ndarray
    out: np.ndarray
    info: dict = field(default_factory=dict)


def hor(v):
    v = np.array([v[0], v[1], 0.0], dtype=np.float64)
    return v / max(np.linalg.norm(v), 1e-9)


def hand_R(approach, closing, flip=False):
    R = frame_from_axes(approach, closing)
    return R @ FLIP if flip else R


def rotvec_matrix(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = np.asarray(w) / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


class Track:
    """Straight to a pose, speed-limited, re-solved every step from the MEASURED joints (so a hand pushed back by something keeps
    pushing with a bounded command). Done at the pose (tol), after `cap` steps, or after `stall` steps without progress (something
    solid stopped it). After it ran: .reached, .stalled, .left (distance left to the goal, m)."""

    def __init__(self, arms, arm, p_goal, R_goal, grip, v=0.005, v_rot=0.03, tol=0.003, rot_tol=0.02, cap=150, stall=25, v_joint=0.1,
                 what="track"):
        self.arms, self.arm = arms, arm
        self.p_goal = np.asarray(p_goal, dtype=np.float64)
        self.R_goal = np.asarray(R_goal.cpu().numpy() if hasattr(R_goal, "cpu") else R_goal, dtype=np.float64)
        self.grip, self.v, self.v_rot, self.tol, self.rot_tol, self.cap, self.stall, self.v_joint, self.what = grip, v, v_rot, tol, rot_tol, cap, stall, v_joint, what
        self.t, self.best, self.best_t = 0, float("inf"), 0
        self.reached = self.stalled = False
        self.left, self.ang = float("inf"), float("inf")

    def step(self, q, grip):
        self.t += 1
        p, R = self.arms.fk(self.arm, q)
        p, R = p.cpu().numpy().astype(np.float64), R.cpu().numpy().astype(np.float64)
        d = self.p_goal - p
        dist = float(np.linalg.norm(d))
        w = rotvec_from_matrix(torch.tensor(self.R_goal @ R.T, dtype=torch.float32)[None])[0].numpy().astype(np.float64)
        ang = float(np.linalg.norm(w))
        self.left, self.ang = dist, ang
        if dist < self.tol and ang < self.rot_tol:
            self.reached = True
            return q, self.grip, True
        score = dist + 0.05 * ang
        if score < self.best - 0.0005:
            self.best, self.best_t = score, self.t
        elif self.t - self.best_t >= self.stall:
            self.stalled = True
            return q, self.grip, True
        if self.t >= self.cap:
            return q, self.grip, True
        p_cmd = p + d * min(1.0, self.v / max(dist, 1e-6))
        R_cmd = self.R_goal if ang < self.v_rot else rotvec_matrix(w * (self.v_rot / ang)) @ R
        q_des, ok = self.arms.follow(self.arm, torch.tensor(p_cmd, dtype=torch.float32), torch.tensor(R_cmd, dtype=torch.float32), q)
        if not ok:  # the IK cannot follow from here (a joint limit, a turn it cannot make): hold, and let the stall count end it
            self.ik_fail = getattr(self, "ik_fail", 0) + 1
            return q, self.grip, False
        dq = q_des - q
        m = float(dq.abs().max())
        return q + dq * min(1.0, self.v_joint / max(m, 1e-6)), self.grip, False

    @property
    def goal_q(self):
        return None


# ---------------------------------------------------------------------- taking a slice


@dataclass
class PickPlan:
    arm: int
    q_pre: torch.Tensor
    p_pre: np.ndarray
    p_grasp: np.ndarray
    p_lift: np.ndarray
    p_pull: np.ndarray
    R: torch.Tensor
    phi: float
    free: np.ndarray  # unit normal pointing to the slice's free side (away from its neighbour)
    hang: float  # how far the slice's middle hangs below the TCP once held
    p_short: np.ndarray = None  # a short lift, the start of the slide-out
    R_lift: torch.Tensor = None  # the hand's rotation at the top of the lift (it may lean differently there: the slice hangs from a pivot)


PICK_PHIS = (15.0, 25.0, 35.0, 45.0, 55.0, 65.0)  # the hand leans in the slice's plane; nearer upright first (kinder to the neighbour)
TCP_BELOW_TOP = 0.013  # the TCP this far under the top edge: the pads' contact zone straddles the top ~2.5 cm of the slice
PRE_BACK = 0.07
LIFT = 0.08  # straight up out of the rack, as the human demonstrations do (a rack's notches are open upwards)
PULL = 0.15  # if the straight lift is stopped: out of the rack in its own plane, towards the robot, rising
PULL_UP = 0.03
LIFT_SHORT = 0.03
# the TCP this far off the slice's middle plane towards its free side: the inner finger keeps clear of the neighbour (held-out:
# with 2.5 mm and the fingers 19 mm apart the first take pushed the next slice over against its own neighbour in 4 of 8 layouts,
# and the second take then found no room for a finger)
PICK_N = 0.0035


def plan_pick(arms, arm, sl: Slice, q_now, free_n, phis=PICK_PHIS, seeds=16):
    """The first hand lean / wrist option with which `arm` reaches the pre-grasp, the grasp, the lift and the pull-out of this slice.
    free_n: unit normal towards the slice's free side. -> PickPlan or None."""
    u_out = sl.u if float(sl.u[1]) < 0 else -sl.u  # in the slice's plane, towards the robot (-y)
    p_grasp = np.array([sl.c[0], sl.c[1], sl.top - TCP_BELOW_TOP]) + PICK_N * free_n
    hang = float(p_grasp[2] - sl.c[2])
    p_short = p_grasp + LIFT_SHORT * Z
    for phi in phis:
        for s in (1.0, -1.0):  # lean towards +u or -u
            a = math.sin(math.radians(phi)) * s * sl.u - math.cos(math.radians(phi)) * Z
            for flip in (False, True):
                R = hand_R(a, sl.n, flip)
                p_pre = p_grasp - PRE_BACK * a
                p_lift = p_grasp + LIFT * Z
                p_pull = p_short + PULL * u_out + PULL_UP * Z
                got = arms.solve_many(arm, [(torch.tensor(p_pre, dtype=torch.float32), R)], q_now, seeds=seeds)
                q_pre, ok = got[0]
                if not ok:
                    continue
                q = q_pre
                good = True
                for p in (p_grasp, p_short):  # the rest of the lift is tracked (it stops where the arm cannot go further)
                    q, ok = arms.follow(arm, torch.tensor(p, dtype=torch.float32), R, q, iters=40)
                    if not ok:
                        good = False
                        break
                if good:
                    # the whole lift with the same lean if the arm can; else with another lean at the top (the hand turns about its
                    # closing axis on the way up: the slice hangs from the pinch as from a pivot and does not mind)
                    R_lift = R
                    q_l, ok = arms.follow(arm, torch.tensor(p_lift, dtype=torch.float32), R, q, iters=40)
                    if not ok:
                        for phi2 in sorted(phis, key=lambda v: abs(v - phi)):
                            a2 = math.sin(math.radians(phi2)) * s * sl.u - math.cos(math.radians(phi2)) * Z
                            R2 = hand_R(a2, sl.n, flip)
                            q_l, ok = arms.follow(arm, torch.tensor(p_lift, dtype=torch.float32), R2, q, iters=60)
                            if ok:
                                R_lift = R2
                                break
                    return PickPlan(arm, q_pre, p_pre, p_grasp, p_lift, p_pull, R, phi, free_n, hang, p_short, R_lift)
    return None


G_PICK = 0.33  # fingers open to ~17 mm between the pads: a ~5 mm slice with ~6 mm to spare each side (neighbours stand ~2.5 cm apart)
EMPTY = 0.03  # a held slice reads ~0.07-0.1; an empty hand ~0
LOOSE = 0.14  # above this the fingers have stopped on the slice's edge, not closed on it (held-out: such grips lose the slice)
LANDED = 0.006  # stopped this far short of the grasp: the fingers came down on the slice's top edge


def plan_touch(arms, arm, p_top, n, u, q_now, above, below, phis=None, seeds=16):
    """Closed fingertips `above` over the point p_top of a standing slice's top edge, the hand leaning in the slice's plane (as for
    taking it: straight down is out of reach at arm's length), the closing axis across the slice so that the two fingertips lie
    across its edge; and the arm must be able to go straight down from there to `below` under the point. -> (R, q, phi) or None."""
    for phi in (phis or PICK_PHIS):
        for s in (1.0, -1.0):
            a = math.sin(math.radians(phi)) * s * np.asarray(u, dtype=np.float64) - math.cos(math.radians(phi)) * Z
            for flip in (False, True):
                R = hand_R(a, np.asarray(n, dtype=np.float64), flip)
                p = np.asarray(p_top, dtype=np.float64) + above * Z - TIP * a
                q, ok = arms.solve_many(arm, [(torch.tensor(p, dtype=torch.float32), R)], q_now, seeds=seeds)[0]
                if not ok:
                    continue
                q2, ok = arms.follow(arm, torch.tensor(p - (above + below) * Z, dtype=torch.float32), R, q, iters=40)
                if ok:
                    return R, q, phi
    return None


def touch_top(ctx, arm, xy, n, u, z_guess, above=0.05, below=0.05, pitch=0.0125):
    """How high a standing slice's top edge is, by touch: closed fingertips down onto it, slowly, until the arm is held up (the
    slice stands in its rack's notches and does not give way). Seeing gives the height of a thin edge only to a centimetre or two,
    and the grasp and the top view's scale both hang on it. Twice, the second time half a slice's spacing further along the row,
    and the higher of the two counts: fingertips that come down between two slices wedge in a few cm lower (held-out, 1 of 15).
    -> the height the fingertips stopped at, or None (nothing met)."""
    p_top = np.array([xy[0], xy[1], z_guess])
    pl = yield from ctx.call(plan_touch, ctx.arms, arm, p_top, n, u, ctx.q[arm], above, below, pool="cpu")
    if pl is None:
        ctx.note("touch: out of reach", arm)
        return None
    R, q, phi = pl
    tip = TIP * math.cos(math.radians(phi))  # the fingertips are this far under the TCP
    yield from ctx.run({arm: JointMove(q, 0.0, v=0.12, tol=0.02, cap=90, what="over_slice")}, "over_slice")
    yield from ctx.run({arm: Hold(None, 0.0, n=3)})
    p0 = ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)
    best = None
    for k in range(2):
        why, z = yield from S.lower_until_contact(ctx, arm, R, z_guess - below + tip, 0.0, v=0.003, what="touch_slice", use_reading=False)
        if why and (best is None or z - tip > best):
            best = float(z - tip)
        side = p0 + (pitch * np.asarray(n, dtype=np.float64) if k == 0 else 0.0)
        if best is not None:  # no need to go all the way up again
            side = np.array([side[0], side[1], min(p0[2], best + tip + 0.025)])
        m = Track(ctx.arms, arm, side, R, 0.0, v=0.008, cap=30, stall=10, what="touch_up")
        yield from ctx.run({arm: m}, "touch_up")
    m = Track(ctx.arms, arm, p0, R, 0.0, v=0.008, cap=30, stall=10, what="touch_up")
    yield from ctx.run({arm: m}, "touch_up")
    return best


def to_pre_grasp(ctx, plan: PickPlan):
    """The open hand to its pose 7 cm back from the grasp, in the slice's plane (the wrist camera then looks along the slice)."""
    arm = plan.arm
    yield from ctx.run({arm: JointMove(plan.q_pre, G_PICK, v=0.12, tol=0.02, cap=90, what="pre_grasp")}, "pre_grasp")
    yield from ctx.run({arm: Hold(None, G_PICK, n=4)})


def nudge_pre(ctx, plan: PickPlan, shift):
    """Move the whole planned grasp by `shift` (3,) (what the look from the pre-grasp pose found) and the hand with it."""
    shift = np.asarray(shift, dtype=np.float64)
    plan.p_pre, plan.p_grasp, plan.p_lift, plan.p_pull, plan.p_short = (plan.p_pre + shift, plan.p_grasp + shift, plan.p_lift + shift,
                                                                           plan.p_pull + shift, plan.p_short + shift)
    m = Track(ctx.arms, plan.arm, plan.p_pre, plan.R, G_PICK, v=0.006, cap=25, stall=8, what="nudge")
    yield from ctx.run({plan.arm: m}, "nudge")
    yield from ctx.run({plan.arm: Hold(None, G_PICK, n=2)})


def take(ctx, plan: PickPlan, tries=(0.0, 0.002, -0.003)):
    """From the pre-grasp pose: down beside the slice's top edge, close, lift, slide out of the rack. Fingers that land on the edge
    or close on nothing: back up and try again a little to the side. -> True if the hand holds the slice at the end."""
    arm, R = plan.arm, plan.R
    for dn in tries:
        off = dn * plan.free
        m = Track(ctx.arms, arm, plan.p_pre + off, R, G_PICK, v=0.006, cap=20, stall=8, what="pre")
        yield from ctx.run({arm: m})
        m = Track(ctx.arms, arm, plan.p_grasp + off, R, G_PICK, v=0.004, tol=0.0015, cap=60, stall=8, what="descend")
        yield from ctx.run({arm: m}, "descend")
        landed = m.left > LANDED
        if not landed:
            yield from ctx.run({arm: Grip(None, 0.0, min_t=10, cap=18, ramp=0.05, what="close")}, "close")
            yield from ctx.run({arm: Hold(None, 0.0, n=5)})
            r = float(ctx.grip[arm])
            ctx.note("closed", round(r, 3), dn)
            if EMPTY <= r <= LOOSE:
                m = Track(ctx.arms, arm, plan.p_lift + off, plan.R_lift if plan.R_lift is not None else R, 0.0, v=0.004, v_rot=0.02, cap=60, stall=12, what="lift")
                yield from ctx.run({arm: m}, "lift")
                if m.left > 0.015 and float(ctx.grip[arm]) >= EMPTY:
                    # something holds it from above: back down a little and slide it out in its own plane instead
                    ctx.note("lift stopped", round(m.left, 4))
                    m = Track(ctx.arms, arm, plan.p_short + off, R, 0.0, v=0.003, cap=40, stall=12, what="lift_short")
                    yield from ctx.run({arm: m})
                    m = Track(ctx.arms, arm, plan.p_pull + off, R, 0.0, v=0.004, cap=80, stall=15, what="pull")
                    yield from ctx.run({arm: m}, "pull")
                if float(ctx.grip[arm]) >= EMPTY:
                    return True
                ctx.note("slice lost on the way out")
                return False
        ctx.note("miss", dn, "landed" if landed else "empty")
        yield from ctx.run({arm: Grip(None, G_PICK, min_t=6, cap=10, ramp=0.06, what="reopen")})
        m = Track(ctx.arms, arm, plan.p_pre + off, R, G_PICK, v=0.006, cap=25, stall=8, what="back")
        yield from ctx.run({arm: m})
    return False


# ---------------------------------------------------------------------- putting it into a slot

PLACE_PHIS = (35.0, 45.0, 25.0, 55.0, 15.0, 65.0)
CLEAR = 0.025  # the slice's lowest point this far over the rim on the way in
TIP_OVER_RIM = 0.004  # let go with the fingertips this far over the rim (the slice is then most of the way down the slot)
IN_SLOT = 0.025  # stopped this close to the release height: the slice is in the slot
CARRY_Z = 1.06


def place_poses(slot: Slot, hang: float, bottom: float, phi: float, s: float, flip: bool, rim_z: float):
    """Hand poses over the slot and at the release: the slice's plane along the slot, its middle over the slot's middle."""
    nrm = np.array([-slot.d[1], slot.d[0], 0.0])
    a = math.sin(math.radians(phi)) * s * slot.d - math.cos(math.radians(phi)) * Z
    R = hand_R(a, nrm, flip)
    xy = np.array([slot.c[0], slot.c[1]])
    z_up = rim_z + bottom + CLEAR
    z_down = rim_z + TIP_OVER_RIM + TIP * math.cos(math.radians(phi))
    return R, np.array([xy[0], xy[1], z_up]), np.array([xy[0], xy[1], z_down])


def plan_place(arms, arm, slot: Slot, hang: float, bottom: float, q_from, phis=None, seeds=16):
    """Hand lean / wrist option with which `arm` holds the slice over the slot and down to the release. bottom: how far the slice's
    lowest point hangs under the TCP. -> (R, p_up, p_down, q_up, phi) or None."""
    rim = float(slot.c[2])
    for phi in (phis or PLACE_PHIS):
        for s in (1.0, -1.0):
            for flip in (False, True):
                R, p_up, p_down = place_poses(slot, hang, bottom, phi, s, flip, rim)
                got = arms.solve_many(arm, [(torch.tensor(p_up, dtype=torch.float32), R)], q_from, seeds=seeds)
                q_up, ok = got[0]
                if not ok:
                    continue
                q_dn, ok = arms.follow(arm, torch.tensor(p_down, dtype=torch.float32), R, q_up, iters=40)
                if ok:
                    return R, p_up, p_down, q_up, phi
    return None


SHOW_PHIS = (0.0, 15.0, 30.0, 45.0, 60.0)
PLACE_STRAIGHT = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)  # without a look at the held slice: the hand as upright as it can be


def plan_show(arms, arm, p_show, to_cam, q_from, seeds=12):
    """A pose that holds the slice up face-on to the head camera: the closing axis (the slice's normal) along the level direction
    to the camera, the hand leaning in the slice's plane (so that neither hand nor arm stands before the slice). -> (R, q) or None."""
    n = hor(to_cam)
    hd = np.cross(Z, n)
    for phi in SHOW_PHIS:
        for s in (1.0, -1.0):
            a = math.sin(math.radians(phi)) * s * hd - math.cos(math.radians(phi)) * Z
            for flip in (False, True):
                R = hand_R(a, n, flip)
                q, ok = arms.solve_many(arm, [(torch.tensor(np.asarray(p_show), dtype=torch.float32), R)], q_from, seeds=seeds)[0]
                if ok:
                    return R, q
            if phi == 0.0:
                break
    return None


def insert_poses(slot: Slot, seen: dict, R_show):
    """Hand poses over the slot and at the release that put the held slice, as it was seen in the hand (held_slice_job), upright
    with its plane along the slot and its middle over the slot's middle. Two ways round (the slice's two faces).
    -> [(R, p_up, p_down, bottom)]"""
    R_show = np.asarray(R_show, dtype=np.float64)
    up_h, n_h, c_h = R_show.T @ seen["up"], R_show.T @ R_show[:, 1], R_show.T @ seen["centre"]
    F_h = np.stack((up_h, n_h, np.cross(up_h, n_h)), 1)
    rim = float(slot.c[2])
    out = []
    for sgn in (1.0, -1.0):
        nrm = sgn * np.array([-slot.d[1], slot.d[0], 0.0])
        F_w = np.stack((Z, nrm, np.cross(Z, nrm)), 1)
        R = F_w @ F_h.T
        c_w = R @ c_h  # from the TCP to the slice's middle, at the slot
        bottom = float(-c_w[2] + 0.5 * seen["wide"])  # a slice is about as tall as wide (the fingers hide its top in the image)
        lean = math.acos(max(-1.0, min(1.0, -float(R[2, 0]))))
        xy = np.asarray(slot.c[:2], dtype=np.float64) - c_w[:2]
        p_up = np.array([xy[0], xy[1], rim + bottom + CLEAR])
        p_down = np.array([xy[0], xy[1], rim + TIP_OVER_RIM + TIP * math.cos(lean)])
        out.append((torch.tensor(R, dtype=torch.float32), p_up, p_down, bottom))
    return out


def plan_insert(arms, arm, slot: Slot, seen: dict, R_show, q_from, seeds=16):
    """The hand pose over the slot (and down to the release) with which the slice, as it was seen to sit in the hand, goes in
    upright: either of the two exact ways round if the arm can; else the pose the arm can do that leaves the slice nearest
    upright (a hand cannot always lean the way the slice needs: a slice that sits along the fingers needs the hand straight
    down, which at arm's length over a tall toaster is out of reach). The slice's middle is put over the slot's middle in
    either case. -> (R, p_up, p_down, q_up, bottom, tilt left in deg) or None."""
    for R, p_up, p_down, bottom in insert_poses(slot, seen, R_show):
        q_up, ok = arms.solve_many(arm, [(torch.tensor(p_up, dtype=torch.float32), R)], q_from, seeds=seeds)[0]
        if not ok:
            continue
        q_dn, ok = arms.follow(arm, torch.tensor(p_down, dtype=torch.float32), R, q_up, iters=40)
        if ok:
            return R, p_up, p_down, q_up, bottom, 0.0
    R_show = np.asarray(R_show, dtype=np.float64)
    up_h, c_h = R_show.T @ seen["up"], R_show.T @ seen["centre"]
    rim = float(slot.c[2])
    cands = []
    for phi in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0):
        for s in (1.0, -1.0):
            for flip in (False, True):
                a = math.sin(math.radians(phi)) * s * slot.d - math.cos(math.radians(phi)) * Z
                R = hand_R(a, np.array([-slot.d[1], slot.d[0], 0.0]), flip)
                Rn = R.cpu().numpy().astype(np.float64)
                up_w = Rn @ up_h
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(up_w[2])))))
                cands.append((tilt, phi, R, Rn))
            if phi == 0.0:
                break
    cands.sort(key=lambda c: c[0])
    for tilt, phi, R, Rn in cands[:10]:
        c_w = Rn @ c_h
        t = math.radians(tilt)
        bottom = float(-c_w[2] + 0.5 * seen["wide"] * (abs(math.cos(t)) + abs(math.sin(t))))  # its lowest corner, turned as it is
        xy = np.asarray(slot.c[:2], dtype=np.float64) - c_w[:2]
        p_up = np.array([xy[0], xy[1], rim + bottom + CLEAR])
        p_down = np.array([xy[0], xy[1], rim + TIP_OVER_RIM + TIP * math.cos(math.radians(phi))])
        q_up, ok = arms.solve_many(arm, [(torch.tensor(p_up, dtype=torch.float32), R)], q_from, seeds=seeds)[0]
        if not ok:
            continue
        q_dn, ok = arms.follow(arm, torch.tensor(p_down, dtype=torch.float32), R, q_up, iters=40)
        if ok:
            return R, p_up, p_down, q_up, bottom, tilt
    return None


def _tcp(ctx, arm):
    return ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)


def carry_and_insert(ctx, arm, slot: Slot, hang: float, bottom: float, centre=None, look=None, cam_xy=None,
                     shifts=((0.0, 0.0), (0.003, 0.0), (-0.003, 0.0), (0.0, 0.006), (0.0, -0.006)), step_budget=1150):
    """Up to a carrying height; the slice held up face-on to the head camera over the toaster, and looked at: a slice does not
    hang square from the fingers (held-out truth: it sat turned 10-45 deg in its own plane and up to 3 cm off the hand's middle,
    and so jammed cornerwise in slots only a little longer than itself), so the hand's pose over the slot is worked out from how
    the slice is seen to sit in the hand (insert_poses). Then over the slot with the slice's plane along it and the slice
    upright, down until the fingertips are just over the rim, let go, back off. If the slice stops on the rim, up and again a few
    mm along / across the slot.
    centre: xy over the toaster where the slice is shown; look(ctx, arm): generator -> the held slice's measurement or None
    (the script's seeing); cam_xy: the head camera's place. Without them (or if the slice is not seen): the hand as upright as
    the arm allows.
    -> 'placed' (let go most of the way in), 'blocked' (still held: it never went in; the caller puts it back), 'noplan' or
    'lost' (the hand is empty)."""
    p, R0 = ctx.arms.fk(arm, ctx.q[arm])
    p = p.cpu().numpy().astype(np.float64)
    rim = float(slot.c[2])
    z_carry = max(CARRY_Z, rim + bottom + 0.04)
    if p[2] < z_carry - 0.01:
        m = Track(ctx.arms, arm, np.array([p[0], p[1], z_carry]), R0, 0.0, v=0.008, cap=50, stall=12, what="carry_up")
        yield from ctx.run({arm: m}, "carry_up")
    pl, how = None, ""
    if centre is not None and look is not None and cam_xy is not None:
        p_show = np.array([centre[0], centre[1], z_carry])
        to_cam = np.array([cam_xy[0] - centre[0], cam_xy[1] - centre[1], 0.0])
        ps = yield from ctx.call(plan_show, ctx.arms, arm, p_show, to_cam, ctx.q[arm], pool="cpu")
        if ps is not None:
            R_show, q_show = ps
            # by the planned joints (the wrist has to turn far: the step-by-step IK of a tracked line runs into a joint's end
            # and stops short; held-out, 6 of 8 carries), at a pace a held slice follows without swinging off
            yield from ctx.run({arm: JointMove(q_show, 0.0, v=0.06, tol=0.02, cap=140, what="show_joints")}, "show")
            yield from ctx.run({arm: Hold(None, 0.0, n=6)})
            if ctx.shell.hook:  # development: the held slice's true pose beside what is seen
                ctx.note("over top", np.round(_tcp(ctx, arm), 4).tolist(), "left", 0.0, 0.0)
                ctx.shell.hook("pose", ctx, {"c": _tcp(ctx, arm)})
            seen = yield from look(ctx, arm)
            if seen is None and float(ctx.grip[arm]) < EMPTY:  # not seen, and the fingers have closed on nothing: it fell on the way
                ctx.note("slice lost on the way to the toaster")
                return "lost"
            if seen is not None:
                R_now = ctx.arms.fk(arm, ctx.q[arm])[1].cpu().numpy().astype(np.float64)
                got = yield from ctx.call(plan_insert, ctx.arms, arm, slot, seen, R_now, ctx.q[arm], pool="cpu")
                if got is not None:
                    pl = got[:5]
                    how = "as seen" if got[5] < 1.0 else "as seen, %d deg short" % round(got[5])
                else:
                    how = "seen, out of reach"
    if pl is not None:
        R, p_up, p_down, q_up, bottom = pl
        phi = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 0])))))
    else:
        got = yield from ctx.call(plan_place, ctx.arms, arm, slot, hang, bottom, ctx.q[arm], PLACE_STRAIGHT, pool="cpu")
        if got is None:
            ctx.note("no place plan")
            return "noplan"
        R, p_up, p_down, q_up, phi = got
    z_carry = max(z_carry, float(p_up[2]))
    over_high = np.array([p_up[0], p_up[1], z_carry])
    q_hi, ok = ctx.arms.follow(arm, torch.tensor(over_high, dtype=torch.float32), R, q_up, iters=40)
    yield from ctx.run({arm: JointMove(q_hi if ok else q_up, 0.0, v=0.06, tol=0.02, cap=140, what="carry_joints")}, "carry_joints")
    ctx.note("place plan", round(phi), np.round(p_up, 3).tolist(), np.round(p_down, 3).tolist(), how)
    across = np.array([-slot.d[1], slot.d[0], 0.0])
    full = float(p_up[2] - p_down[2])
    left = full
    for k, (da, dc) in enumerate(shifts):
        if k and ctx.t > step_budget:
            break
        off = da * slot.d + dc * across
        m = Track(ctx.arms, arm, p_up + off, R, 0.0, v=0.003, cap=60, stall=12, what="over_slot")
        yield from ctx.run({arm: m}, "over_slot")
        if not m.reached and (m.left > 0.004 or m.ang > 0.05):  # not over the slot, or not square to it: the planned joints
            q_k, ok = ctx.arms.follow(arm, torch.tensor(p_up + off, dtype=torch.float32), R, q_up, iters=40)
            ctx.note("over slot: by joints", round(m.left, 4), round(m.ang, 3), bool(ok))
            if ok:
                yield from ctx.run({arm: JointMove(q_k, 0.0, v=0.05, tol=0.01, cap=120, what="over_slot_joints")}, "over_slot_joints")
                m = Track(ctx.arms, arm, p_up + off, R, 0.0, v=0.003, cap=30, stall=10, what="over_slot")
                yield from ctx.run({arm: m}, "over_slot")
        yield from ctx.run({arm: Hold(None, 0.0, n=8)})
        if ctx.shell.hook:  # development: the held slice's true pose beside where the hand is
            ctx.note("over slot", np.round(_tcp(ctx, arm), 4).tolist(), "left", round(m.left, 4), round(m.ang, 3))
            ctx.shell.hook("pose", ctx, {"c": _tcp(ctx, arm)})
        m = Track(ctx.arms, arm, p_down + off, R, 0.0, v=0.003, tol=0.002, cap=90, stall=8, what="lower")
        yield from ctx.run({arm: m}, "lower")
        left = m.left
        ctx.note("lowered", round(da, 4), round(dc, 4), round(left, 4), round(full - left, 4))
        if left < IN_SLOT:  # all the way down to the release: it is in the slot
            break
        # stopped high: the slice sits on the rim. Up and try a little to the side.
        m = Track(ctx.arms, arm, p_up + off, R, 0.0, v=0.003, cap=40, stall=10, what="up_again")
        yield from ctx.run({arm: m})
    if left >= IN_SLOT:  # stuck on the way in: let go there and it falls over (held-out: 5 of 10 layouts lost a slice so) -> put it back
        m = Track(ctx.arms, arm, over_high, R, 0.0, v=0.004, cap=60, stall=12, what="up_blocked")
        yield from ctx.run({arm: m})
        return "blocked"
    yield from ctx.run({arm: Grip(None, 0.5, min_t=12, cap=15, ramp=0.035, what="let_go")}, "let_go")
    yield from ctx.run({arm: Hold(None, 0.5, n=10)})
    p, Rn = ctx.arms.fk(arm, ctx.q[arm])
    p = p.cpu().numpy().astype(np.float64)
    a = Rn.cpu().numpy()[:, 0]
    m = Track(ctx.arms, arm, p - 0.08 * a, Rn, 1.0, v=0.006, cap=40, stall=10, what="back_off")
    yield from ctx.run({arm: m}, "back_off")
    return "placed"


def put_back(ctx, plan: PickPlan):
    """A slice that would not go into the slot goes back where it was taken from: over its place in the rack, down until it stands in
    the notches again (as high as it was taken, a little higher), let go, up. A slice let go anywhere else falls flat."""
    arm, R = plan.arm, plan.R
    p, Rn = ctx.arms.fk(arm, ctx.q[arm])
    p = p.cpu().numpy().astype(np.float64)
    over = plan.p_lift + np.array([0.0, 0.0, 0.03])
    m = Track(ctx.arms, arm, np.array([p[0], p[1], max(p[2], over[2])]), Rn, 0.0, v=0.006, cap=60, stall=15, what="back_up")
    yield from ctx.run({arm: m})
    m = Track(ctx.arms, arm, over, R, 0.0, v=0.012, v_rot=0.05, cap=120, stall=20, what="back_over")
    yield from ctx.run({arm: m}, "back_over")
    if not m.reached and (m.left > 0.01 or m.ang > 0.08):  # the tracked line stopped short (a far turn of the wrist): by joints
        q_o, ok = ctx.arms.follow(arm, torch.tensor(over, dtype=torch.float32), R, plan.q_pre, iters=40)
        yield from ctx.run({arm: JointMove(q_o if ok else plan.q_pre, 0.0, v=0.06, tol=0.02, cap=140, what="back_joints")}, "back_joints")
        m = Track(ctx.arms, arm, over, R, 0.0, v=0.006, cap=40, stall=10, what="back_over")
        yield from ctx.run({arm: m}, "back_over")
    yield from ctx.run({arm: Hold(None, 0.0, n=10)})
    m = Track(ctx.arms, arm, plan.p_grasp + np.array([0.0, 0.0, 0.008]), R, 0.0, v=0.002, cap=80, stall=10, what="back_down")
    yield from ctx.run({arm: m}, "back_down")
    yield from ctx.run({arm: Grip(None, G_PICK, min_t=8, cap=12, ramp=0.04, what="back_open")}, "back_open")
    m = Track(ctx.arms, arm, plan.p_pre, R, G_PICK, v=0.005, cap=40, stall=10, what="back_away")
    yield from ctx.run({arm: m})
    ctx.note("put back", round(m.left, 4))


# ---------------------------------------------------------------------- the lever

PRESS_PHI = (35.0, 50.0, 65.0, 20.0)
PRESS_ABOVE = 0.05
PRESS_OUT = 0.02  # come in from outside: the toaster's body can overhang a lever
PRESS_DEPTH = 0.09  # at most this far down (a lever that bottoms out stops the hand earlier)
PRESS_GOOD = 0.02  # a lever that went down at least this far (and then stopped the hand) is taken as pressed
KNOB_OUT = 0.004
PRESS_SURE = 0.03  # a first stop after less than this may be a stiff lever, not the bottom: the hand pushes once more, harder
PRESS_T_MAX = 1260  # no new press after this step: the hands still have to go home
# (along `out`, hand lean): a lever that does not give is pressed again further out and leaning further over (a lever held in a slot
# can bind when pushed near its root)
# (further out along `out`, hand lean, push per step): a lever that does not give is pressed again nearer its outer edge, leaning
# further over and harder (a stiff lever binds when pushed near its root; the hand's push grows with the step it is asked to make).
# Held-out: a plain box toaster's lever only went down on the second of these, every time.
PRESS_TRIES = ((0.0, 35.0, 0.004), (0.005, 50.0, 0.005), (0.008, 65.0, 0.006), (0.011, 65.0, 0.007))


def plan_press(arms, arm, lever: Lever, q_now, dx=0.0, phis=PRESS_PHI, seeds=16):
    """Closed fingertips on the lever's top, the hand leaning so that the arm stays outside the toaster. -> (R, p_pre, p_touch, q_pre, phi) or None."""
    out = hor(lever.out)
    side = np.array([-out[1], out[0], 0.0])
    # lever.p is the middle of the knob as seen from outside; the middle of its top (where a fingertip presses) is a little further out
    p_lever = np.asarray(lever.p, dtype=np.float64) + (KNOB_OUT + dx) * out
    for phi in phis:
        a = -math.sin(math.radians(phi)) * out - math.cos(math.radians(phi)) * Z  # fingers point down and in, the wrist stays outside
        for flip in (False, True):
            R = hand_R(a, side, flip)
            p_touch = p_lever - TIP * a
            p_pre = p_touch + PRESS_ABOVE * Z + PRESS_OUT * out
            q_pre, ok = arms.solve_many(arm, [(torch.tensor(p_pre, dtype=torch.float32), R)], q_now, seeds=seeds)[0]
            if not ok:
                continue
            q, ok1 = arms.follow(arm, torch.tensor(p_touch, dtype=torch.float32), R, q_pre, iters=40)
            q, ok2 = arms.follow(arm, torch.tensor(p_touch - PRESS_DEPTH * Z, dtype=torch.float32), R, q, iters=40)
            if ok1 and ok2:
                return R, p_pre, p_touch, q_pre, phi
    return None


def press(ctx, arm, lever: Lever):
    """Fingers closed, from above and outside down onto the lever's knob (the slanting way in meets the knob's outer top edge
    first), then straight down until it stops (the lever bottoms out) or PRESS_DEPTH. A lever that hardly moved is pressed again a
    few mm further out, leaning further over, harder. The hand leaves sideways, away from the toaster, before it rises (rising
    straight up from below a knob it has slid past lifts the lever again: held-out, 2 of 5).
    -> how far the hand went down on the best try (m)."""
    best = 0.0
    out = hor(lever.out)
    for dx, phi0, v in PRESS_TRIES:
        phis = (phi0,) + tuple(p for p in PRESS_PHI if p != phi0)
        pl = yield from ctx.call(plan_press, ctx.arms, arm, lever, ctx.q[arm], dx, phis, pool="cpu")
        if pl is None:
            ctx.note("no press plan", dx)
            continue
        R, p_pre, p_touch, q_pre, phi = pl
        yield from ctx.run({arm: JointMove(q_pre, 0.0, v=0.12, tol=0.02, cap=90, what="over_lever")}, "over_lever")
        m = Track(ctx.arms, arm, p_touch, R, 0.0, v=0.004, cap=40, stall=8, what="to_lever")
        yield from ctx.run({arm: m}, "to_lever")
        p0 = ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)
        # down until the lever stops the hand, never with the fingertips into the table
        depth = max(0.0, min(PRESS_DEPTH, float(p0[2]) - TIP * math.cos(math.radians(phi)) - (TZ + 0.012)))
        # the hand stops as soon as it makes no headway (two steps): pushing on after the lever has bottomed slides the
        # fingertips off the knob and down past it, and the lever comes up again (held-out). A stop after only a little way may
        # be a stiff lever rather than the bottom: then once more from there, harder.
        m = Track(ctx.arms, arm, p0 - depth * Z, R, 0.0, v=v, tol=0.002, cap=int(depth / v) + 40, stall=2, what="press")
        yield from ctx.run({arm: m}, "press")
        stopped = bool(m.stalled)
        p1 = ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)
        went = float(p0[2] - p1[2])
        if stopped and went < PRESS_SURE and depth - went > 0.005:
            m = Track(ctx.arms, arm, p0 - depth * Z, R, 0.0, v=1.6 * v, tol=0.002, cap=int((depth - went) / v) + 20, stall=3, what="press_harder")
            yield from ctx.run({arm: m}, "press")
            stopped = bool(m.stalled)
        yield from ctx.run({arm: Hold(None, 0.0, n=4)})
        p1 = ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)
        went = float(p0[2] - p1[2])
        ctx.note("pressed", round(dx, 4), round(phi), round(went, 4), "stalled" if stopped else "")
        best = max(best, went)
        m = Track(ctx.arms, arm, p1 + 0.035 * out, R, 0.0, v=0.006, cap=20, stall=6, what="off_lever_out")
        yield from ctx.run({arm: m}, "off_lever")
        p2 = ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)
        m = Track(ctx.arms, arm, np.array([p2[0], p2[1], p_pre[2]]), R, 0.0, v=0.008, cap=30, stall=8, what="off_lever_up")
        yield from ctx.run({arm: m}, "off_lever")
        # pressed: the lever went down a good way AND then stopped the hand (a hand that went all the way down without being
        # stopped has slid off the knob, or missed it)
        if (went >= PRESS_GOOD and stopped) or ctx.t > PRESS_T_MAX:
            break
    return best


# ---------------------------------------------------------------------- handing a slice from one hand to the other (held flat)
#
# When neither hand can both take the slice and put it in (rack and toaster far apart), the hand on the rack's side holds it up flat
# between the arms by its edge and the other hand takes the opposite edge, as in the human demonstrations. Held at one edge's middle
# with the plate level, gravity does not turn it in the fingers (the pinch is a point; level, there is no torque about it).

H_CENTRE = np.array([0.0, -0.165, 1.04])  # the slice's middle at the handover: in front of the head camera's stand, between the arms
GIVE_PHIS = (0.0, 15.0, 30.0, -15.0, 45.0)
TAKE_PHIS = (45.0, 35.0, 55.0, 25.0, 65.0)
TAKE_BACK = 0.09
TAKE_IN = 0.018  # the taking hand's TCP this far inside the free edge


def give_pose(R_held, hang, giver, toward):
    """Where the giving hand must be for the held slice to lie level at H_CENTRE with its free edge towards `toward` (unit x).
    R_held: the hand's rotation while the slice hung straight under it (its centre straight below the pinch). -> list of (p, R)."""
    R_held = np.asarray(R_held, dtype=np.float64)
    e_y = np.array([0.0, 1.0, 0.0])  # the closing axis in the hand frame
    d_hand = R_held.T @ np.array([0.0, 0.0, -1.0])  # pinch -> slice middle, in the hand frame
    d_hand = d_hand - e_y * float(d_hand @ e_y)
    d_hand /= max(np.linalg.norm(d_hand), 1e-9)
    e3 = np.cross(e_y, d_hand)
    t = np.asarray(toward, dtype=np.float64)
    out = []
    for s in (1.0, -1.0):
        M = np.outer(s * Z, e_y) + np.outer(t, d_hand) + np.outer(np.cross(s * Z, t), e3)
        p = H_CENTRE - hang * t
        out.append((p, torch.tensor(M, dtype=torch.float32)))
    return out


def plan_give(arms, arm, R_held, hang, q_now, toward, seeds=24):
    """The giving pose that is the smaller turn away from how the hand holds the hanging slice comes first: turning the slice
    level about one level axis (a quarter turn) keeps it lying in the hand as it hung; the other pose (the hand upside down) is a
    turn during which 'down' wanders through the slice's plane, and the slice, which hangs from the pinch as from a pivot, swings
    round in the fingers (the taker then finds a corner, not the middle of the edge)."""
    Rh = np.asarray(R_held, dtype=np.float64)

    def turn(R):
        c = 0.5 * (float(np.trace(R.cpu().numpy().astype(np.float64) @ Rh.T)) - 1.0)
        return math.acos(max(-1.0, min(1.0, c)))

    for p, R in sorted(give_pose(R_held, hang, arm, toward), key=lambda pr: turn(pr[1])):
        q, ok = arms.solve_many(arm, [(torch.tensor(p, dtype=torch.float32), R)], q_now, seeds=seeds)[0]
        if ok:
            return p, R, q
    return None


def take_poses(half_h, toward, phi, s, flip):
    """The taking hand at the free edge of the level slice (toward: from the giver to the taker): closing axis vertical, approach
    back towards the giver, leaning phi in the slice's plane."""
    t = np.asarray(toward, dtype=np.float64)
    side = np.cross(Z, t)
    a = -math.cos(math.radians(phi)) * t + math.sin(math.radians(phi)) * s * side
    R = hand_R(a, Z, flip)
    p = H_CENTRE + (half_h - TAKE_IN) * t
    return p, R, a


def plan_take(arms, arm, half_h, q_now, toward, slot, bottom_after, seeds=16):
    """A taking pose from which the taker can also reach the slot afterwards. -> (p, R, a, q_pre, phi) or None."""
    for phi in TAKE_PHIS:
        for s in (1.0, -1.0):
            for flip in (False, True):
                p, R, a = take_poses(half_h, toward, phi, s, flip)
                q_pre, ok = arms.solve_many(arm, [(torch.tensor(p - TAKE_BACK * a, dtype=torch.float32), R)], q_now, seeds=seeds)[0]
                if not ok:
                    continue
                q, ok = arms.follow(arm, torch.tensor(p, dtype=torch.float32), R, q_pre, iters=40)
                if not ok:
                    continue
                if slot is not None and plan_place(arms, arm, slot, half_h - TAKE_IN, bottom_after, q) is None:
                    continue
                return p, R, a, q_pre, phi
    return None


TAKEN_MAX = 0.2  # the taker's reading on a slice held level by the other hand (it sags a little in that hand: the pads close askew)


def hand_over(ctx, giver, half_h, hang, slot):
    """The giver holds a slice hanging from the middle of an edge; afterwards the other hand holds it by the opposite edge.
    The slice is level for as short a time as can be: a slice held level by one edge sags in the fingers, a little more every step
    (held-out: after ~150 steps level it lay ~24 deg askew and the taker's pads closed on it at 20 mm instead of 12). So the giver
    carries it to the meeting point still hanging while the taker goes to its waiting pose, and only then turns it level; the
    taker comes in and closes at once.
    -> the taker's hang (TCP to slice middle) or None (the giver still holds it, or it fell)."""
    taker = 1 - giver
    toward = np.array([1.0, 0.0, 0.0]) if taker == 1 else np.array([-1.0, 0.0, 0.0])
    # up first, then let it hang still, and remember how the hand holds it
    p, R = ctx.arms.fk(giver, ctx.q[giver])
    p = p.cpu().numpy().astype(np.float64)
    m = Track(ctx.arms, giver, np.array([p[0], p[1], max(p[2], H_CENTRE[2])]), R, 0.0, v=0.008, cap=50, stall=12, what="give_up")
    yield from ctx.run({giver: m}, "give_up")
    yield from ctx.run({giver: Hold(None, 0.0, n=6)})
    R_held = ctx.arms.fk(giver, ctx.q[giver])[1].cpu().numpy()
    bottom_after = 2.0 * (half_h - TAKE_IN) + 0.02
    pg = yield from ctx.call(plan_give, ctx.arms, giver, R_held, hang, ctx.q[giver], toward, pool="cpu")
    pt = yield from ctx.call(plan_take, ctx.arms, taker, half_h, ctx.shell.q_wide[taker], toward, slot, bottom_after, pool="cpu")
    if pg is None or pt is None:
        ctx.note("no handover plan", pg is None, pt is None)
        return None
    p_g, R_g, q_g = pg
    p_t, R_t, a_t, q_tpre, phi = pt
    ctx.note("handover plan", np.round(p_g, 3).tolist(), np.round(p_t, 3).tolist(), round(phi))
    # to the meeting point, the slice still hanging; the taker to its waiting pose at the same time
    m = Track(ctx.arms, giver, p_g, torch.tensor(R_held, dtype=torch.float32), 0.0, v=0.008, cap=90, stall=20, what="give_carry")
    yield from ctx.run({giver: m, taker: JointMove(q_tpre, 1.0, v=0.12, tol=0.02, cap=90, what="take_pre")}, "give_carry")
    if float(ctx.grip[giver]) < EMPTY:
        ctx.note("slice lost before the handover")
        return None
    # level, quickly; the taker in and closed at once
    m = Track(ctx.arms, giver, p_g, R_g, 0.0, v=0.006, v_rot=0.05, cap=70, stall=15, what="give")
    yield from ctx.run({giver: m}, "give")
    if not m.reached and m.ang > 0.15:  # the tracked turn stopped short: the planned joints
        yield from ctx.run({giver: JointMove(q_g, 0.0, v=0.07, tol=0.02, cap=60, what="give_joints")}, "give")
    yield from ctx.run({giver: Hold(None, 0.0, n=3)})
    m = Track(ctx.arms, taker, p_t, R_t, 1.0, v=0.007, cap=40, stall=8, what="take")
    yield from ctx.run({taker: m}, "take")
    yield from ctx.run({taker: Grip(None, 0.0, min_t=8, cap=12, ramp=0.08, what="take_close")}, "take_close")
    yield from ctx.run({taker: Hold(None, 0.0, n=3)})
    r = float(ctx.grip[taker])
    ctx.note("taker closed", round(r, 3))
    if not (EMPTY <= r <= TAKEN_MAX):
        yield from ctx.run({taker: Grip(None, 1.0, min_t=6, cap=10, ramp=0.1)})
        m = Track(ctx.arms, taker, p_t - TAKE_BACK * a_t, R_t, 1.0, v=0.006, cap=30, stall=8, what="take_back")
        yield from ctx.run({taker: m})
        # the giver turns it back to hanging (the caller puts it back into the rack)
        yield from ctx.run({giver: JointMove(ctx.arms.follow(giver, torch.tensor(p_g, dtype=torch.float32), torch.tensor(R_held, dtype=torch.float32), ctx.q[giver], iters=40)[0],
                                             0.0, v=0.06, tol=0.03, cap=60, what="give_undo")}, "give_undo")
        return None
    # the giver lets go and backs off along its own approach
    yield from ctx.run({giver: Grip(None, 1.0, min_t=8, cap=12, ramp=0.1, what="give_open")}, "give_open")
    pg_now, Rg_now = ctx.arms.fk(giver, ctx.q[giver])
    a_g = Rg_now.cpu().numpy()[:, 0]
    m = Track(ctx.arms, giver, pg_now.cpu().numpy() - TAKE_BACK * a_g, Rg_now, 1.0, v=0.008, cap=30, stall=10, what="give_back")
    yield from ctx.run({giver: m}, "give_back")
    yield from ctx.run({taker: Hold(None, 0.0, n=4)})
    if float(ctx.grip[taker]) < EMPTY:
        ctx.note("slice lost at the handover")
        return None
    return float(half_h - TAKE_IN)
