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

from .. import calib, flat, two_hands as TH, skills as S
from ..kin import frame_from_axes, rotvec_from_matrix
from ..motion import Grip, Hold, JointMove, Line

TZ = calib.TABLE_Z
TIP = calib.TIP
FLIP = torch.diag(torch.tensor([1.0, -1.0, -1.0]))  # half a turn about the approach axis (the two fingers are alike)
Z = np.array([0.0, 0.0, 1.0])


def dev(ctx, tag, **info):
    """Development only (the official evaluation has no hook, so this does nothing there): the harness records the simulator's
    truth at this moment under `tag`."""
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, dict(info, tag=tag))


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


TRACK_PROGRESS = .0005  # [src:hand-set] Existing translational resolution used by the tracking stall detector.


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
        w = rotvec_from_matrix(torch.tensor(self.R_goal @ R.T, dtype=torch.float32)[None])[0].cpu().numpy().astype(np.float64)
        ang = float(np.linalg.norm(w))
        self.left, self.ang = dist, ang
        if dist < self.tol and ang < self.rot_tol:
            self.reached = True
            return q, self.grip, True
        score = dist + 0.05 * ang
        if score < self.best - TRACK_PROGRESS:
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


def plan_pick(arms, arm, sl: Slice, q_now, free_n, phis=PICK_PHIS, seeds=16, axis_pref=0):
    """The first hand lean / wrist option with which `arm` reaches the pre-grasp, the grasp, the lift and the pull-out of this slice.
    free_n: unit normal towards the slice's free side. axis_pref: +1 / -1 try first the wrist option whose closing axis points
    towards / away from the free side (the other one only if the arm cannot); 0 the order as it was. -> PickPlan or None."""
    u_out = sl.u if float(sl.u[1]) < 0 else -sl.u  # in the slice's plane, towards the robot (-y)
    p_grasp = np.array([sl.c[0], sl.c[1], sl.top - TCP_BELOW_TOP]) + PICK_N * free_n
    hang = float(p_grasp[2] - sl.c[2])
    p_short = p_grasp + LIFT_SHORT * Z
    for phi in phis:
        for s in (1.0, -1.0):  # lean towards +u or -u
            a = math.sin(math.radians(phi)) * s * sl.u - math.cos(math.radians(phi)) * Z
            # which finger meets the slice first decides how the fingers end up (training data, taker's close on a level slice:
            # closing-axis side first 25 of 25 closed level with the other finger, the other side first 0 of 29: that finger shoves
            # the slice across and the hold is one-sided). The hand stands PICK_N off the slice towards its free side, so the
            # closing axis should point away from the free side; the other way round only if the arm cannot do that.
            flips = (False, True)
            pref = axis_pref
            if pref and float(hand_R(a, sl.n, False).cpu().numpy()[:, 1] @ np.asarray(free_n, dtype=np.float64)) * pref < 0:
                flips = (True, False)
            for flip in flips:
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
                    return PickPlan(arm, q_pre, p_pre, p_grasp, p_lift, p_pull, R, phi, free_n, hang, p_short)
    return None


G_PICK = 0.33  # [src:hand-set] gripper command before the take and when backing away: fingers open to ~17 mm between the pads
# [src:rl] gripper command of the take itself (how far the fingers open as they come down beside the slice's top edge). Dose curve (fix_o4,
# 2026-11-18: make_toast_rl's restart env, its saved pre-take starts of development seeds 150-151, shards 5-9 of 12, one value per
# episode, the deployed handover constants; outcome = the slice ends in its slot, nothing fell): 0.30 / 0.33 / 0.37 / 0.41 -> 58 / 66 /
# 68 / 65 % of 69 / 77 / 68 / 86 episodes. No value is 2 SE below the best one: the middle of that flat range.
G_TAKE = 0.355
# [src:rl] the take's grasp line shifted this far toward the slice's free side (a placement correction). Dose curve (same env and
# outcome; shards 0-4: -5 / -3.5 / -1.75 / 0 / +1.75 mm -> 55 / 44 / 52 / 55 / 59 % of 76-85 episodes each; shards 10-11: 0 / +1.75 /
# +3.5 / +5.25 mm -> 66 / 67 / 58 / 46 % of 49-67): -3.5 and +5.25 mm are more than 2 SE below the best (+1.75 mm), the range between
# them is flat; its middle.
TAKE_SHIFT = 0.000875
EMPTY = 0.03  # a held slice reads ~0.07-0.1; an empty hand ~0
LOOSE = 0.14  # [src:measured] A reading this wide often indicates an edge pinch that loses the slice on lifting.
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
    gp = G_TAKE
    for dn in tries:
        r = None
        off = (TAKE_SHIFT + dn) * plan.free
        m = Track(ctx.arms, arm, plan.p_pre + off, R, gp, v=0.006, cap=20, stall=8, what="pre")
        yield from ctx.run({arm: m})
        m = Track(ctx.arms, arm, plan.p_grasp + off, R, gp, v=0.004, tol=0.0015, cap=60, stall=8, what="descend")
        yield from ctx.run({arm: m}, "descend")
        landed = m.left > LANDED
        if not landed:
            yield from ctx.run({arm: Grip(None, 0.0, min_t=10, cap=18, ramp=0.05, what="close")}, "close")
            yield from ctx.run({arm: Hold(None, 0.0, n=5)})
            r = float(ctx.grip[arm])
            ctx.note("closed", round(r, 3), dn)
            if EMPTY <= r <= LOOSE:
                # [src:common-sense] While the slice is between its neighbours, extract at the
                # closing orientation. A stalled straight lift already has an in-plane pull below.
                # [src:hand-set] Start the loaded, steep pinch gently before the rest of the lift.
                lift_speed = 0.003 if abs(float(R[2, 0])) < math.sqrt(0.5) else 0.004
                m = Track(ctx.arms, arm, plan.p_lift + off, R, 0.0, v=lift_speed, v_rot=0.02, cap=60, stall=12, what="lift")
                yield from ctx.run({arm: m}, "lift")
                if m.left > 0.015 and float(ctx.grip[arm]) >= EMPTY:
                    # something holds it from above: back down a little and slide it out in its own plane instead
                    ctx.note("lift stopped", round(m.left, 4))
                    m = Track(ctx.arms, arm, plan.p_short + off, R, 0.0, v=0.003, cap=40, stall=12, what="lift_short")
                    yield from ctx.run({arm: m})
                    m = Track(ctx.arms, arm, plan.p_pull + off, R, 0.0, v=0.004, cap=80, stall=15, what="pull")
                    yield from ctx.run({arm: m}, "pull")
                if float(ctx.grip[arm]) >= EMPTY:
                    dev(ctx, "picked", arm=arm, r=r, dn=dn)
                    return True
                ctx.note("slice lost on the way out")
                return False
        ctx.note("miss", dn, "landed" if landed else "empty")
        # [src:common-sense] A wedged or wide pinch is still beside the neighbour. Release only
        # enough to clear what the pads met, then retrace the approach before opening further.
        spread = gp if landed or r > LOOSE else min(gp, float(ctx.grip[arm]) + EMPTY)
        yield from ctx.run({arm: Grip(None, spread, min_t=6, cap=10, ramp=0.06, what="reopen")})
        m = Track(ctx.arms, arm, plan.p_pre + off, R, spread, v=0.006, cap=25, stall=8, what="back")
        yield from ctx.run({arm: m}, "back")
        if landed:
            # The pads met an obstruction during approach. End this take after retreat.
            break
    return False


def clear_failed_take(ctx, plan, measured_top):
    """Lift the fingers clear of the measured row before opening them on the retreat."""
    arm = plan.arm
    p, rot = ctx.arms.fk(arm, ctx.q[arm])
    above = p.cpu().numpy().astype(np.float64)
    # [src:calib] Allow for the finger extension below the TCP and a pad of the same length.
    clearance = measured_top + 2.0 * TIP
    if above[2] < clearance:
        above[2] = clearance
        opening = float(ctx.grip[arm])
        rise = Track(ctx.arms, arm, above, rot, opening, v=0.004, cap=40, stall=10, what="clear_rack")  # [src:hand-set] gentle withdrawal
        yield from ctx.run({arm: rise}, "clear_rack")
    yield from S.retreat(ctx, arm)


# ---------------------------------------------------------------------- putting it into a slot

PLACE_PHIS = (35.0, 45.0, 25.0, 55.0, 15.0, 65.0)
CLEAR = 0.025  # the slice's lowest point this far over the rim on the way in
TIP_OVER_RIM = 0.004  # let go with the fingertips this far over the rim (the slice is then most of the way down the slot)
IN_SLOT = 0.025  # stopped this close to the release height: the slice is in the slot
# S0-T1 [src:measured] the arm's own readings on development inserts (agy, seed 200, sorted by keyframe images, no simulator truth):
# slices that went in stopped the hand at most 2.4 mm short of the release height, slices left sticking out stopped it 5.2-23 mm short
SEATED = 0.004
FLOOR_REPEAT = 0.001  # [src:measured] the same stop twice within 1 mm on a shifted retry = the slot's floor (agy dev: 4.9-5.4 mm on five shifts)
FLOOR_MAX = 0.008  # [src:hand-set] a repeated stop counts as the floor only this close to the release height
CARRY_Z = 1.06
LOOK_FACE = 0.5  # [src:hand-set] the look on the way over the slot only if the slice's face is turned within 60 deg of the head camera
ALONG_MAX = 0.015  # [src:hand-set] a safety range: a look-on-the-way offset this large is taken for a wrong measurement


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


def plan_pick_place(arms, arm, sl: Slice, q_now, free_n, slot: Slot, axis_pref=0):
    """A direct take (this hand takes the slice and puts it into the slot itself): the first hand lean (in the slice's plane) with
    which the hand can both take the slice and hold it over the slot leaning the same way. The slice keeps the turn the take gave
    it in the pinch (development runs, seed 300: the tilt of the slice at the slot followed the difference between the take's and
    the insert's hand lean; inserts whose upright pose was out of reach went in 25-45 deg askew and stuck, against 4.6 deg for
    the reachable ones), so the insert that keeps it upright leans the hand as the take did. If no lean does both: as before,
    any lean for each. -> (PickPlan, place plan or None) or (None, None)."""
    for phi in PICK_PHIS:
        plan = plan_pick(arms, arm, sl, q_now, free_n, phis=(phi,), axis_pref=axis_pref)
        if plan is None:
            continue
        bottom = 2.0 * plan.hang + TCP_BELOW_TOP + 0.005  # the slice's lowest point under the TCP (as make_toast.one_slice)
        pl = plan_place(arms, arm, slot, plan.hang, bottom, plan.q_pre, phis=(phi,))
        if pl is not None:
            return plan, pl
    plan = plan_pick(arms, arm, sl, q_now, free_n, axis_pref=axis_pref)
    if plan is None:
        return None, None
    bottom = 2.0 * plan.hang + TCP_BELOW_TOP + 0.005
    return plan, plan_place(arms, arm, slot, plan.hang, bottom, plan.q_pre)


SHOW_PHIS = (0.0, 15.0, 30.0, 45.0, 60.0)
PLACE_STRAIGHT = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)  # without a look at the held slice: the hand as upright as it can be


def plan_show(arms, arm, p_show, to_cam, q_from, seeds=12):
    """A pose that holds the slice up face-on to the head camera: the closing axis (the slice's normal) along the level direction
    to the camera, the hand leaning in the slice's plane (so that neither hand nor arm stands before the slice). Of the poses the
    arm can take, the one nearest the arm's joints now: the joint move there turns the wrist least (development seed 300, slices
    traced every 2 steps: the slices lost on the way to the toaster were all squeezed out of the pinch during this move, in free
    air, while the wrist turned). -> (R, q) or None."""
    n = hor(to_cam)
    hd = np.cross(Z, n)
    q0 = q_from if isinstance(q_from, torch.Tensor) else torch.tensor(np.asarray(q_from), dtype=torch.float32)
    best = None
    for phi in SHOW_PHIS:
        for s in (1.0, -1.0):
            a = math.sin(math.radians(phi)) * s * hd - math.cos(math.radians(phi)) * Z
            for flip in (False, True):
                R = hand_R(a, n, flip)
                q, ok = arms.solve_many(arm, [(torch.tensor(np.asarray(p_show), dtype=torch.float32), R)], q_from, seeds=seeds)[0]
                if ok:
                    d = float(torch.max(torch.abs(q.to(q0.dtype).reshape(-1)[:q0.numel()] - q0.reshape(-1))))
                    if best is None or d < best[0]:
                        best = (d, R, q)
            if phi == 0.0:
                break
    return None if best is None else (best[1], best[2])


def up_choices(seen: dict, R_show):
    """Prefer the edge that puts the observed slice centre below the fingers.
    Return its upward direction in the hand frame and its measured height.
    Keep the camera's vertical edge as an alternate when those directions differ."""
    R_show = np.asarray(R_show, dtype=np.float64)
    up_h, n_h, c_h = R_show.T @ seen["up"], R_show.T @ R_show[:, 1], R_show.T @ seen["centre"]
    w_h = np.cross(up_h, n_h)
    w_h = w_h / max(float(np.linalg.norm(w_h)), 1e-9)
    tall, wide = float(seen["tall"]), float(seen["wide"])
    ways = [(up_h, tall), (-up_h, tall), (w_h, wide), (-w_h, wide)]
    under = [w for w in ways if float(c_h @ w[0]) < 0.0]  # the slice's middle below the fingers
    if not under:
        return [(up_h, tall)]
    best = min(under, key=lambda w: abs(float(c_h @ np.cross(w[0], n_h))))  # its middle's sideways offset from the fingers
    return [best] if best[0] is up_h else [best, (up_h, tall)]


def insert_poses(slot: Slot, seen: dict, R_show, up_h=None, tall=None):
    """Hand poses over the slot and at the release that put the held slice, as it was seen in the hand (held_slice_job), upright
    (up_h, in the hand's frame: the camera's 'up' if None) with its plane along the slot and its middle over the slot's middle.
    Two ways round (the slice's two faces). -> [(R, p_up, p_down, bottom)]"""
    R_show = np.asarray(R_show, dtype=np.float64)
    n_h, c_h = R_show.T @ R_show[:, 1], R_show.T @ seen["centre"]
    if up_h is None:
        up_h = R_show.T @ seen["up"]
    if tall is None:
        tall = seen["tall"]
    F_h = np.stack((up_h, n_h, np.cross(up_h, n_h)), 1)
    rim = float(slot.c[2])
    out = []
    for sgn in (1.0, -1.0):
        nrm = sgn * np.array([-slot.d[1], slot.d[0], 0.0])
        F_w = np.stack((Z, nrm, np.cross(Z, nrm)), 1)
        R = F_w @ F_h.T
        c_w = R @ c_h  # from the TCP to the slice's middle, at the slot
        # the lower edge of the slice's outline: [src:measured] when the head camera saw the held slice; on the as-gripped way in
        # (carry_and_insert) `tall` is the take's estimate instead ([src:common-sense] a slice is about as tall as wide)
        bottom = float(-c_w[2] + 0.5 * tall)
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
    either case. -> (R, p_up, p_down, q_up, bottom, tilt left in deg, which edge is up: '' / 'edge on top' / 'side up') or None."""
    # the edges in up_choices' order (the fingers' edge on top first): the first one the arm can put in exactly; of its two exact
    # ways round (the slice's two faces), if the arm can do both, the one nearer the joints now (the carry there turns the wrist
    # less, and the slice turns in the pinch when the wrist turns: development seed 300 carry traces)
    q0 = q_from if isinstance(q_from, torch.Tensor) else torch.tensor(np.asarray(q_from), dtype=torch.float32)
    ways = up_choices(seen, R_show)
    for i, (up_w, tall_w) in enumerate(ways):
        exact = []
        for R, p_up, p_down, bottom in insert_poses(slot, seen, R_show, up_w, tall_w):
            q_up, ok = arms.solve_many(arm, [(torch.tensor(p_up, dtype=torch.float32), R)], q_from, seeds=seeds)[0]
            if not ok:
                continue
            q_dn, ok = arms.follow(arm, torch.tensor(p_down, dtype=torch.float32), R, q_up, iters=40)
            if ok:
                d = float(torch.max(torch.abs(q_up.to(q0.dtype).reshape(-1)[:q0.numel()] - q0.reshape(-1))))
                exact.append((d, R, p_up, p_down, q_up, bottom))
        if exact:
            d, R, p_up, p_down, q_up, bottom = min(exact, key=lambda e: e[0])
            return R, p_up, p_down, q_up, bottom, 0.0, ("edge on top" if i == 0 else "side up") if len(ways) > 1 else ""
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
    for tilt, phi, R, Rn in cands:  # every lean the arm may reach, the nearest upright first
        c_w = Rn @ c_h
        t = math.radians(tilt)
        bottom = float(-c_w[2] + 0.5 * seen["tall"] * abs(math.cos(t)) + 0.5 * seen["wide"] * abs(math.sin(t)))  # [src:measured] its lowest corner, turned as it is
        xy = np.asarray(slot.c[:2], dtype=np.float64) - c_w[:2]
        p_up = np.array([xy[0], xy[1], rim + bottom + CLEAR])
        p_down = np.array([xy[0], xy[1], rim + TIP_OVER_RIM + TIP * math.cos(math.radians(phi))])
        q_up, ok = arms.solve_many(arm, [(torch.tensor(p_up, dtype=torch.float32), R)], q_from, seeds=seeds)[0]
        if not ok:
            continue
        q_dn, ok = arms.follow(arm, torch.tensor(p_down, dtype=torch.float32), R, q_up, iters=40)
        if ok:
            return R, p_up, p_down, q_up, bottom, tilt, ""
    return None


def _tcp(ctx, arm):
    return ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)


def loaded_move(ctx, arm, q_goal, name, joint_speed, pace=1.0):
    """Carry along a level-space path when IK tracks the whole way, keeping the wrist
    turn on the shortest rotation between the measured start and destination."""
    q0 = ctx.q[arm].clone()
    p0, r0 = ctx.arms.fk(arm, q0)
    p1, r1 = ctx.arms.fk(arm, q_goal)
    # [src:hand-set] Loaded motion: an eased 9 mm Cartesian step, joint travel capped
    # at the original loaded joint-move speed, with finer sampling near the goal.
    move = yield from ctx.call(Line, ctx.arms, arm, q0, p0, p1, r0, 0.0, v=0.009 * pace, R1=r1,
                               v_end=0.005 * pace, lim=joint_speed * pace, eased=True, what=name, pool="cpu")
    ctx.note("loaded line", name, bool(move.ok))
    if not move.ok:
        move = JointMove(q_goal, 0.0, v=joint_speed * pace, tol=0.02, cap=140, what=name)
    yield from ctx.run({arm: move}, name)
    return float(ctx.grip[arm]) >= EMPTY


def lift_from_rack(arms, arm, q, p, rotation, z, free):
    """A straight lift at the hand's current orientation, or draw the held slice
    out on the open side while gaining height if a straight lift cannot be tracked."""
    rise = z - p[2]
    vertical = np.array([p[0], p[1], z])
    q_end, ok = arms.follow(arm, torch.as_tensor(vertical,dtype=torch.float32), rotation, q, iters=40)
    if ok:
        return None
    base_dir = hor(np.asarray(calib.ARM_BASE_POS[arm]) - p)
    free = hor(free)
    # [src:model] A move towards the arm base shortens the reach. Remove the
    # component towards the standing neighbours before testing the whole line.
    away = hor(base_dir - min(0., float(base_dir @ free))*free)
    # [src:hand-set] Fall back to the free side when the horizontal direction is degenerate.
    if np.linalg.norm(away) < .5:
        away = free
    for factor in (1., 1.5, 2.):  # [src:hand-set] sideways reach in multiples of the required rise
        end = vertical + factor * rise * away
        # [src:hand-set] Ease a loaded extraction; keep the wrist fixed and the same
        # joint increment limit used for ordinary loaded transport.
        motion = Line(arms, arm, q, p, end, rotation, 0., v=.006, v_end=.004,
                      lim=.06, eased=True, what="extract and rise")
        if motion.ok:
            return motion
    return None


def carry_and_insert(ctx, arm, slot: Slot, hang: float, bottom: float, centre=None, look=None, cam_xy=None,
                     shifts=((0.0, 0.0), (0.003, 0.0), (-0.003, 0.0), (0.0, 0.006), (0.0, -0.006)), *, after_transfer=False):
    """Carry the slice above the rim, orient it from its observed grasp and lower
    it into the selected slot. If the edge catches, lift and adjust from the slot.
    Return placed, blocked, noplan or lost from the motion and gripper readings."""
    transferred = ctx.mem.pop("mt_transfer_outline%d" % arm, None)
    R_take = ctx.mem.pop("mt_take_R%d" % arm, None)
    carry_factor = TRANSFER_CARRY_FACTOR if after_transfer else 1.0
    p, R0 = ctx.arms.fk(arm, ctx.q[arm])
    p = p.cpu().numpy().astype(np.float64)
    rim = float(slot.c[2])
    half = max(bottom - hang, 0.0)  # about half the held slice's height (the take's estimate: its middle hangs `hang` under the TCP)
    z_low = max(CARRY_Z, rim + bottom + 0.04)
    z_carry = z_low
    top_in = ctx.mem.get("mt_top_in")  # the highest top of a slice let go into the toaster before (None: none yet)
    if top_in is not None:
        # [src:calib] Clear the top of the previous slice by the held slice's farthest corner radius.
        reach = math.hypot(half, hang + half)
        z_carry = max(z_carry, float(top_in) + reach + CLEAR)
    if p[2] < z_carry - 0.01:
        m = None
        free = ctx.mem.get("mt_slice_free")
        if free is not None and R_take is not None:
            m = yield from ctx.call(lift_from_rack,ctx.arms,arm,ctx.q[arm],p,R0,z_carry,free,pool="cpu")
        if m is None:
            m = Track(ctx.arms, arm, np.array([p[0], p[1], z_carry]), R0, 0.0, v=0.008, cap=50, stall=12, what="carry_up")
        else:
            ctx.note("lift through free side", arm)
        yield from ctx.run({arm: m}, "carry_up")
    if float(ctx.grip[arm]) < EMPTY:
        ctx.note("empty after loaded lift")
        return "lost"
    pl, how = None, ""
    if transferred is not None:
        seen, r_level = transferred
        got = yield from ctx.call(plan_insert, ctx.arms, arm, slot, seen, r_level, ctx.q[arm], pool="cpu")
        # [src:hand-set] Accept an upright placement with predicted slice tilt under one degree.
        if got is not None and got[5] < 1.0:
            pl, how = got[:5], "as transferred"
    if R_take is not None:
        # [src:common-sense] A direct grasp keeps the slice upright in its initial
        # grip frame. Its observed width supplies an initial height prior. At the
        # slot the head camera can replace this with the measured height and offset.
        half_g = hang + TCP_BELOW_TOP
        seen0 = {"up": Z.copy(), "centre": -hang * Z, "tall": 2.0 * half_g, "wide": 2.0 * half_g}
        got = yield from ctx.call(plan_insert, ctx.arms, arm, slot, seen0, np.asarray(R_take, dtype=np.float64), ctx.q[arm], pool="cpu")
        # [src:hand-set] Accept an upright placement with predicted slice tilt under one degree.
        if got is not None and got[5] < 1.0:
            if float(ctx.grip[arm]) < EMPTY:
                ctx.note("slice lost on the way to the toaster")
                return "lost"
            pl = got[:5]
            how = "as gripped"
            ctx.mem.pop("mt_take_phi%d" % arm, None)
    if pl is None and centre is not None and look is not None and cam_xy is not None:
        p_show = np.array([centre[0], centre[1], z_carry])
        to_cam = np.array([cam_xy[0] - centre[0], cam_xy[1] - centre[1], 0.0])
        ps = yield from ctx.call(plan_show, ctx.arms, arm, p_show, to_cam, ctx.q[arm], pool="cpu")
        if ps is None and z_carry > z_low + 0.001:  # the arm cannot hold it up that high: as high as before
            ctx.note("show: not that high", round(z_carry, 3))
            p_show = np.array([centre[0], centre[1], z_low])
            ps = yield from ctx.call(plan_show, ctx.arms, arm, p_show, to_cam, ctx.q[arm], pool="cpu")
        if ps is not None:
            R_show, q_show = ps
            # by the planned joints (the wrist has to turn far: the step-by-step IK of a tracked line runs into a joint's end
            # and stops short; held-out, 6 of 8 carries), at a pace a held slice follows without swinging off
            if not (yield from loaded_move(ctx, arm, q_show, "show", 0.06 * carry_factor)):
                ctx.note("empty after loaded turn")
                return "lost"
            yield from ctx.run({arm: Hold(None, 0.0, n=6)})
            seen = yield from look(ctx, arm)
            dev(ctx, "show", arm=arm, seen=None if seen is None else {k: (np.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in seen.items()},
                r=float(ctx.grip[arm]))
            if seen is None and float(ctx.grip[arm]) < EMPTY:  # not seen, and the fingers have closed on nothing: it fell on the way
                ctx.note("slice lost on the way to the toaster")
                return "lost"
            if seen is not None:
                R_now = ctx.arms.fk(arm, ctx.q[arm])[1].cpu().numpy().astype(np.float64)
                got = yield from ctx.call(plan_insert, ctx.arms, arm, slot, seen, R_now, ctx.q[arm], pool="cpu")
                if got is not None:
                    pl = got[:5]
                    how = ("as seen" if got[5] < 1.0 else "as seen, %d deg short" % round(got[5])) + (", " + got[6] if got[6] else "")
                else:
                    how = "seen, out of reach"
    if pl is not None:
        R, p_up, p_down, q_up, bottom = pl
        phi = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 0])))))
    else:
        # not seen (or out of reach as seen): a directly taken slice sits as the take left it, so the take's lean first
        take_phi = ctx.mem.pop("mt_take_phi%d" % arm, None)
        phis = ((float(take_phi),) if take_phi is not None else ()) + PLACE_STRAIGHT
        got = yield from ctx.call(plan_place, ctx.arms, arm, slot, hang, bottom, ctx.q[arm], phis, pool="cpu")
        if got is None:
            ctx.note("no place plan")
            return "noplan"
        R, p_up, p_down, q_up, phi = got
    z_carry = max(z_carry, float(p_up[2]))
    over_high = np.array([p_up[0], p_up[1], z_carry])
    q_hi, ok = ctx.arms.follow(arm, torch.tensor(over_high, dtype=torch.float32), R, q_up, iters=40)
    # [src:rl] On paired approaches the received pinch retained its slice more often
    # with faster travel. Direct rack grasps use the original loaded approach.
    pace = 1.25 if after_transfer else 1.0
    if not (yield from loaded_move(ctx, arm, q_hi if ok else q_up, "carry_joints", 0.06 * carry_factor, pace=pace)):
        ctx.note("empty after carry")
        return "lost"
    ctx.note("place plan", round(phi), np.round(p_up, 3).tolist(), np.round(p_down, 3).tolist(), how)
    across = np.array([-slot.d[1], slot.d[0], 0.0])
    full = float(p_up[2] - p_down[2])
    left = full
    best, at_low = None, False  # S0-T1: (left, shift index) of the deepest try; whether the hand is at a lowered pose now
    prev_left = None
    k = -1
    while k + 1 < len(shifts):
        k += 1
        da, dc = shifts[k]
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
        if float(ctx.grip[arm]) < EMPTY:
            ctx.note("empty before lowering")
            return "lost"
        if k == 0 and how in ("as gripped", "as transferred") and look is not None and cam_xy is not None:
            # looked at on the way (no extra move: the hand waits here anyway): where along its edge the slice was gripped, if the
            # head camera sees its face well enough from here; the hand goes that much along the slot
            to_cam = hor(np.array([cam_xy[0] - p_up[0], cam_xy[1] - p_up[1], 0.0]))
            if abs(float(across @ to_cam)) > LOOK_FACE:
                seen2 = yield from look(ctx, arm)
                if seen2 is not None:
                    # [src:measured] Current face outline from the stationary head camera.
                    measured_bottom = -float(seen2["centre"][2]) + 0.5 * float(seen2["tall"])
                    half = 0.5 * float(seen2["tall"])
                    bottom = measured_bottom
                    p_up = p_up.copy()
                    p_up[2] = max(p_up[2], rim + measured_bottom + CLEAR)
                    full = float(p_up[2] - p_down[2])
                    err = float((_tcp(ctx, arm) + np.asarray(seen2["centre"], dtype=np.float64) - np.asarray(slot.c, dtype=np.float64)) @ slot.d)
                    ctx.note("look on the way", round(1000.0 * err, 1), seen2.get("lean_deg"))
                    if 0.001 < abs(err) < ALONG_MAX:
                        p_up, p_down = p_up - err * slot.d, p_down - err * slot.d
                        m = Track(ctx.arms, arm, p_up + off, R, 0.0, v=0.003, cap=20, stall=8, what="over_slot")
                        yield from ctx.run({arm: m}, "over_slot")
            else:
                ctx.note("look on the way: edge-on to the head camera")
        dev(ctx, "over_slot", arm=arm, k=k, how=how, phi=float(phi), p_up=np.asarray(p_up + off), p_down=np.asarray(p_down + off), R=R.cpu().numpy())
        m = Track(ctx.arms, arm, p_down + off, R, 0.0, v=0.003, tol=0.002, cap=90, stall=8, what="lower")
        yield from ctx.run({arm: m}, "lower")
        left = m.left
        dev(ctx, "lowered", arm=arm, k=k, left=float(left), full=float(full))
        ctx.note("lowered", round(da, 4), round(dc, 4), round(left, 4), round(full - left, 4))
        at_low = True
        if best is None or left < best[0]:
            best = (left, k)
        if left < SEATED:  # S0-T1: all the way down to the release: it is in the slot
            break
        if k and prev_left is not None and abs(left - prev_left) <= FLOOR_REPEAT:
            if left < FLOOR_MAX:
                ctx.note("seat: repeatable stop = floor", round(left, 4), round(prev_left, 4))  # S0-T1b
                left = min(left, SEATED - 1e-4)  # seated: let go here
            else:
                ctx.note("seat: repeatable rim stop, no more tries", round(left, 4), round(prev_left, 4))  # S0-T1c
            break
        prev_left = left
        if left < IN_SLOT and k + 1 >= len(shifts):  # no more tries: let go here, as upstream
            break
        # stopped high: the slice sits on the rim. Up and try a little to the side.
        m = Track(ctx.arms, arm, p_up + off, R, 0.0, v=0.003, cap=40, stall=10, what="up_again")
        yield from ctx.run({arm: m})
        at_low = False
    if not at_low:
        left = max(left, IN_SLOT)  # the hand is up over the slot now: never let go from there
        if best is not None and best[0] < IN_SLOT:
            # S0-T1: no try seated it, but one went most of the way: back to that one and let go there (upstream's rule)
            da, dc = shifts[best[1]]
            off = da * slot.d + dc * across
            ctx.note("seat: back to the deepest try", best[1], round(best[0], 4))
            m = Track(ctx.arms, arm, p_up + off, R, 0.0, v=0.003, cap=40, stall=10, what="over_slot")
            yield from ctx.run({arm: m}, "over_slot")
            m = Track(ctx.arms, arm, p_down + off, R, 0.0, v=0.003, tol=0.002, cap=90, stall=8, what="lower")
            yield from ctx.run({arm: m}, "lower")
            left = m.left
            ctx.note("lowered", round(da, 4), round(dc, 4), round(left, 4), round(full - left, 4))
    if SEATED <= left < IN_SLOT:
        ctx.note("seat: released short", round(left, 4))
    if left >= IN_SLOT:  # stuck on the way in: let go there and it falls over (held-out: 5 of 10 layouts lost a slice so) -> put it back
        m = Track(ctx.arms, arm, over_high, R, 0.0, v=0.004, cap=60, stall=12, what="up_blocked")
        yield from ctx.run({arm: m})
        return "blocked"
    # the top of the slice let go here: the TCP now plus the part of the slice over it (with its fingers' edge on top: the take's
    # TCP_BELOW_TOP; turned, more); it only goes down from here
    z_top = float(_tcp(ctx, arm)[2]) + max(TCP_BELOW_TOP, 2.0 * half - bottom)
    ctx.mem["mt_top_in"] = max(float(ctx.mem.get("mt_top_in", z_top)), z_top)
    yield from ctx.run({arm: Grip(None, 0.5, min_t=12, cap=15, ramp=0.035, what="let_go")}, "let_go")
    yield from ctx.run({arm: Hold(None, 0.5, n=10)})
    dev(ctx, "let_go", arm=arm)
    p, Rn = ctx.arms.fk(arm, ctx.q[arm])
    p = p.cpu().numpy().astype(np.float64)
    a = Rn.cpu().numpy()[:, 0]
    m = Track(ctx.arms, arm, p - 0.08 * a, Rn, 1.0, v=0.006, cap=40, stall=10, what="back_off")
    yield from ctx.run({arm: m}, "back_off")
    dev(ctx, "backed", arm=arm)
    return "placed"


def lower_to_rack(ctx, arm, release, rotation):
    """Continue a completed tracking segment while the held slice is still moving toward its rack pose."""
    previous = float(np.linalg.norm(_tcp(ctx, arm) - release))
    while True:
        # [src:hand-set] Preserve the existing rack descent speed and per-segment motion limits.
        motion = Track(ctx.arms, arm, release, rotation, 0.0, v=0.002, cap=80, stall=10, what="back_down")
        reason = yield from ctx.run({arm: motion}, "back_down")
        if reason or motion.reached or motion.stalled or motion.t < motion.cap or float(ctx.grip[arm]) < EMPTY:
            return
        left = float(np.linalg.norm(_tcp(ctx, arm) - release))
        if previous - left <= motion.tol or left <= motion.tol:
            return
        ctx.note("continue measured rack descent", round(previous, 4), round(left, 4))
        previous = left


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
    # [src:hand-set] The existing rack release pose is 8 mm above the observed grasp pose.
    release = plan.p_grasp + np.array([0.0, 0.0, 0.008])
    yield from lower_to_rack(ctx, arm, release, R)
    yield from ctx.run({arm: Grip(None, G_PICK, min_t=8, cap=12, ramp=0.04, what="back_open")}, "back_open")
    m = Track(ctx.arms, arm, plan.p_pre, R, G_PICK, v=0.005, cap=40, stall=10, what="back_away")
    yield from ctx.run({arm: m})
    ctx.note("put back", round(m.left, 4))


# ---------------------------------------------------------------------- the lever

PRESS_PHI = (35.0, 50.0, 65.0, 20.0)
PRESS_ABOVE = 0.05
PRESS_OUT = 0.02  # come in from outside: the toaster's body can overhang a lever
# [src:hand-set] the press plan must be able to follow this far straight down from the knob (IK check only); the press itself goes on
# until the lever stops the hand, never with the fingertips into the table (the table plane: calibration)
PRESS_PLAN = 0.09
PRESS_GOOD = 0.02  # [src:hand-set] a try that took the hand this far down on the lever counts as a press (with a stall after it: no more tries)
KNOB_OUT = 0.004
# [src:measured] Hand displacement on attempted presses distinguishes a shallow obstruction from a downward stroke.
PRESS_NONE = 0.002
PRESS_SURE = 0.03  # a first stop after less than this may be a stiff lever, not the bottom: the hand pushes once more, harder
# (along `out`, hand lean): a lever that does not give is pressed again further out and leaning further over (a lever held in a slot
# can bind when pushed near its root)
# (further out along `out`, hand lean, push per step): a lever that does not give is pressed again nearer its outer edge, leaning
# further over and harder (a stiff lever binds when pushed near its root; the hand's push grows with the step it is asked to make).
# Held-out: a plain box toaster's lever only went down on the second of these, every time.
# [src:rl] Press offsets, inclinations and approach speeds selected by press-and-withdraw outcomes.
PRESS_TRIES = ((-0.002, 35.0, 0.004), (0.003, 50.0, 0.005), (0.006, 65.0, 0.006), (0.009, 65.0, 0.007))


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
            q, ok2 = arms.follow(arm, torch.tensor(p_touch - PRESS_PLAN * Z, dtype=torch.float32), R, q, iters=40)
            if ok1 and ok2:
                return R, p_pre, p_touch, q_pre, phi
    return None


def lever_exit_dist(ctx, arm, p1, out, R):
    """Slide the pads clear before turning the wrist upwards. Shorten only if the arm cannot reach."""
    # [src:rl] Compared complete horizontal withdrawals of two, three and four finger pads on saved presses.
    # [src:calib] Robot pad height is the unit. Try shorter reaches in half-pad increments.
    for half_pads in range(8, 1, -1):
        travel = 0.5 * half_pads * calib.PAD_H
        q, ok = ctx.arms.follow(arm, torch.as_tensor(p1 + travel*out, dtype=torch.float32),
                                R, ctx.q[arm], iters=40)
        if ok:
            return float(travel)
    return calib.PAD_H


class PressStroke:
    """Detect a change in a sustained downward stroke from the measured fingertip increments."""

    def __init__(self, initial_tip, face_z):
        self.previous = np.asarray(initial_tip).copy()
        self.face_z = face_z
        self.samples = []

    def update(self, tip):
        tip = np.asarray(tip)
        step = tip - self.previous
        self.previous = tip.copy()
        if tip[2] >= self.face_z:
            self.samples.clear()
            return False
        # [src:calib] Use the recent movement over one finger pad below the observed contact face.
        if self.face_z - tip[2] >= calib.PAD_H and len(self.samples) >= 3:
            recent = np.array(self.samples)
            typical = np.median(recent, axis=0)
            # [src:hand-set] Three median absolute deviations, scaled for a normal observation,
            # with the ordinary tracker resolution as a lower bound on measurable change.
            noise = 3.0 * 1.4826 * np.median(np.linalg.norm(recent - typical, axis=1))
            if -np.sum(recent[:, 2]) >= calib.PAD_H and np.linalg.norm(step - typical) > max(TRACK_PROGRESS, noise):
                return True
        self.samples.append(step)
        while len(self.samples) > 3 and -sum(v[2] for v in self.samples[1:]) >= calib.PAD_H:
            self.samples.pop(0)
        return False


def press(ctx, arm, lever: Lever, prepare=None):
    """Fingers closed, from above and outside down onto the lever's knob (the slanting way in meets the knob's outer top edge
    first), then straight down until it stops (the lever bottoms out) or the fingertips would reach the table. A lever that hardly moved is pressed again a
    few mm further out, leaning further over, harder. The hand leaves sideways, away from the toaster, before it rises (rising
    straight up from below a knob it has slid past lifts the lever again: held-out, 2 of 5).
    -> how far the hand went down on the best try (m)."""
    best = 0.0
    started = False
    out = hor(lever.out)
    for dx, phi0, v in PRESS_TRIES:
        phis = (phi0,) + tuple(p for p in PRESS_PHI if p != phi0)
        pl = yield from ctx.call(plan_press, ctx.arms, arm, lever, ctx.q[arm], dx, phis, pool="cpu")
        if pl is None:
            ctx.note("no press plan", dx)
            continue
        if prepare is not None and not (yield from prepare(ctx, arm, pl)):
            continue
        started = True
        R, p_pre, p_touch, q_pre, phi = pl
        yield from ctx.run({arm: JointMove(q_pre, 0.0, v=0.12, tol=0.02, cap=90, what="over_lever")}, "over_lever")
        m = Track(ctx.arms, arm, p_touch, R, 0.0, v=0.004, cap=40, stall=8, what="to_lever")
        yield from ctx.run({arm: m}, "to_lever")
        p0 = ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)
        # down until the lever stops the hand, never with the fingertips into the table
        depth = max(0.0, float(p0[2]) - TIP * math.cos(math.radians(phi)) - (TZ + 0.012))  # [src:hand-set] down to 12 mm over the table plane (TZ: calibration)
        # the hand stops as soon as it makes no headway (two steps): pushing on after the lever has bottomed slides the
        # fingertips off the knob and down past it, and the lever comes up again (held-out). A stop after only a little way may
        # be a stiff lever rather than the bottom: then once more from there, harder.
        def fingertip():
            tip, attitude = ctx.arms.fk(arm, ctx.q[arm])
            return tip.cpu().numpy() + calib.TIP * attitude[:, 0].cpu().numpy()

        stroke = PressStroke(fingertip(), float(lever.p[2]))

        def contact_changed():
            if stroke.update(fingertip()):
                ctx.note("press motion changed below face")
                return "contact changed"
            return None

        m = Track(ctx.arms, arm, p0 - depth * Z, R, 0.0, v=v, tol=0.002, cap=int(depth / v) + 40, stall=2, what="press")
        departure = yield from ctx.run({arm: m}, "press", until=contact_changed)
        stopped = bool(m.stalled or departure)
        p1 = ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)
        went = float(p0[2] - p1[2])
        if stopped and not departure and went < PRESS_SURE and depth - went > 0.005:
            stroke = PressStroke(fingertip(), float(lever.p[2]))
            m = Track(ctx.arms, arm, p0 - depth * Z, R, 0.0, v=1.6 * v, tol=0.002, cap=int((depth - went) / v) + 20, stall=3, what="press_harder")
            departure = yield from ctx.run({arm: m}, "press", until=contact_changed)
            stopped = bool(m.stalled or departure)
        if not departure:
            yield from ctx.run({arm: Hold(None, 0.0, n=4)})
        p1 = ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)
        went = float(p0[2] - p1[2])
        ctx.note("pressed", round(dx, 4), round(phi), round(went, 4), "stalled" if stopped else "")
        best = max(best, went)
        if stopped and went < PRESS_NONE and (dx, phi0, v) != PRESS_TRIES[-1]:
            # the hand stopped on top before the lever moved at all: nothing under the fingertips to drag up, so no slide-out
            # and rise first; the next try's own approach (over_lever) starts from here
            ctx.note("press: no travel, next try")
            continue
        d_out = lever_exit_dist(ctx, arm, p1, out, R)
        ctx.note("lever exit", round(d_out, 3))
        m = Track(ctx.arms, arm, p1 + d_out * out, R, 0.0, v=0.006, cap=32, stall=6, what="off_lever_out")
        yield from ctx.run({arm: m}, "off_lever")
        p2 = ctx.arms.fk(arm, ctx.q[arm])[0].cpu().numpy().astype(np.float64)
        m = Track(ctx.arms, arm, np.array([p2[0], p2[1], p_pre[2]]), R, 0.0, v=0.008, cap=30, stall=8, what="off_lever_up")
        yield from ctx.run({arm: m}, "off_lever")
        # the lever went down a good way AND then stopped the hand: pressed for sure, no further try (as V4R)
        if went >= PRESS_GOOD and stopped:
            break
    # [src:hand-set] the lever counts as pressed once a try moved the hand down at least PRESS_GOOD on it: the cameras do not show
    # whether the lever caught at the bottom (fix_o4 development, seed 151: tries that went 7.5 cm without a stall did press it,
    # and the slices may or may not sink out of the head camera's view afterwards), so it is not pressed again
    if best >= PRESS_GOOD:
        ctx.mem["mt_pressed"] = True
    return best if started or prepare is None else None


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

# [src:rl] Preserve the old receiving offset; deployed feedback is whether the receiver retains the slice.
RECEIVER_SHIFT = -0.006
# [src:rl] Reaching 20 mm farther into the free edge recovered empty transfer pinches.
RECEIVER_RETRY_IN = 0.020
# [src:rl] Fixed speed setting of the receiving hand after successful transfer.
# Preserve the deployed exponential parameterization of the measured speed ratio.
TRANSFER_CARRY_FACTOR = math.exp(0.35 * 1.5)


def receive_near(actual_p, actual_R, intended_p, intended_R):
    # [src:calib] One fingertip of position error, or its angular equivalent at the finger base.
    angle = math.atan2(TIP, calib.FINGER_LEN)
    return (np.linalg.norm(np.asarray(actual_p) - intended_p) <= TIP and
            float(np.asarray(actual_R)[:, 1] @ np.asarray(intended_R)[:, 1]) >= math.cos(angle))


def receive_frame(arms, giver, q, p_g, R_g, p_t, R_t, approach):
    """Express the receiving grasp in the pose the giving hand actually reached."""
    p, rot = arms.fk(giver, q)
    turn = rot.cpu().numpy() @ R_g.cpu().numpy().T
    position = p.cpu().numpy() + turn @ (np.asarray(p_t) - p_g)
    orientation = turn @ R_t.cpu().numpy()
    if receive_near(position, orientation, p_t, R_t):
        return None
    return position, torch.as_tensor(orientation, dtype=torch.float32), turn @ approach


def receive_path_clear(arms, taker, other, path, p0, p1, orientation, give_read):
    current = path[-1]
    for fraction in (.25, .5, .75, 1.):  # [src:hand-set] Quarter samples of the straight approach and joint samples between them.
        point = torch.as_tensor(p0 + fraction * (p1 - p0), dtype=torch.float32)
        nxt, ok = arms.follow(taker, point, orientation, current)
        if not ok:
            return False
        path.extend(flat.line_samples(current, nxt)[1:])
        current = nxt
    curve = torch.stack(path)
    fixed = other.expand(len(path), -1)
    # [src:calib] The giver is closed on the slice. Allow a finger thickness beyond its measured half gap.
    half = min(calib.OPEN_GAP / 2, calib.gap_of_reading(float(give_read)) / 2 + calib.FINGER_THICK)
    gap = arms.gap(curve, fixed, half=(None, half)) if taker == 0 else arms.gap(fixed, curve, half=(half, None))
    return float(gap.min()) >= TH.MARGIN and bool(arms.clear(taker, curve, table_margin=0., obstacle_margin=0.).all())


def receive_approach(arms, taker, q, position, orientation, approach, give_read):
    """A checked route to the corrected free edge while the giving hand stays still."""
    other = torch.as_tensor(q[1 - taker], dtype=torch.float32)
    here = torch.as_tensor(q[taker], dtype=torch.float32)
    # [src:common-sense] Try the full approach, then half of it if the waiting hand is already close.
    for setback in (TAKE_BACK, TAKE_BACK / 2):
        pre = position - setback * approach
        qpre, ok = arms.solve_many(taker, [(pre, orientation)], here)[0]
        if ok and receive_path_clear(arms, taker, other, flat.line_samples(here, qpre), pre, position, orientation, give_read):
            return qpre, pre
    return None


def transfer_outline_from_giver(seen, held_rotation, giver_pose, receiver_pose):
    """Carry the earlier measured rectangle from the giving hand into the receiving hand at contact."""
    pg, rg = giver_pose
    pt, rt = receiver_pose
    turn = rg.cpu().numpy() @ np.asarray(held_rotation).T
    to_hand = rt.cpu().numpy().T
    c = to_hand @ (pg.cpu().numpy() + turn @ np.asarray(seen["centre"]) - pt.cpu().numpy())
    up = to_hand @ turn @ np.asarray(seen["up"])
    # [src:model] The receiving fingers close normal to the held face.
    up[1] = 0.0
    length = np.linalg.norm(up)
    if length < 0.5 or abs(c[1]) > calib.PAD_H:  # [src:calib] Require an in-plane axis and a centre within one pad of the pinch plane.
        return None
    up /= length
    if c @ up > 0:
        up = -up
    return dict(centre=c, up=up, wide=float(seen["wide"]), tall=float(seen["tall"]))


def undo_transfer(ctx, giver, R_held):
    """Clear the empty hand, then bring the held slice back to its hanging orientation for put-back."""
    yield from S.retreat(ctx, 1-giver)
    if float(ctx.grip[giver]) >= EMPTY:
        p, _ = ctx.arms.fk(giver, ctx.q[giver])
        m = Track(ctx.arms, giver, p.cpu().numpy(), R_held, 0.0, what="give_undo")
        yield from ctx.run({giver:m}, "give_undo")


def hand_over(ctx, giver, half_h, hang, slot, look=None):
    """The giver holds a slice hanging from the middle of an edge; afterwards the other hand holds it by the opposite edge.
    The slice is level for as short a time as can be: a slice held level by one edge sags in the fingers, a little more every step
    (held-out: after ~150 steps level it lay ~24 deg askew and the taker's pads closed on it at 20 mm instead of 12). So the giver
    carries it to the meeting point still hanging while the taker goes to its waiting pose, and only then turns it level; the
    taker comes in and closes at once.
    look(ctx, arm): generator -> the held slice as the head camera sees it (or None): once it hangs still, its lower edge gives the
    slice's height (its top is TCP_BELOW_TOP over the TCP, where the fingers took it) in place of the estimate the take was planned with.
    -> the taker's hang (TCP to slice middle) or None (the giver still holds it, or it fell)."""
    taker = 1 - giver
    toward = np.array([1.0, 0.0, 0.0]) if taker == 1 else np.array([-1.0, 0.0, 0.0])
    # up first, then let it hang still, and remember how the hand holds it
    p, R = ctx.arms.fk(giver, ctx.q[giver])
    p = p.cpu().numpy().astype(np.float64)
    m = Track(ctx.arms, giver, np.array([p[0], p[1], max(p[2], H_CENTRE[2])]), R, 0.0, v=0.008, cap=50, stall=12, what="give_up")
    yield from ctx.run({giver: m}, "give_up")
    yield from ctx.run({giver: Hold(None, 0.0, n=6)})
    measured_outline = None
    ctx.mem.pop("mt_giver_outline%d" % taker, None)
    if look is not None:
        seen = yield from look(ctx, giver)
        if seen is not None:
            h_meas = TCP_BELOW_TOP + float(-seen["centre"][2] + 0.5 * seen["tall"])  # [src:measured] top by touch, lower edge as seen
            ctx.note("held slice height", round(h_meas, 4), "estimate was", round(2.0 * half_h, 4))
            if 0.03 < h_meas < 0.30:  # [src:hand-set] a safety range: only a broken measurement falls outside it
                measured_outline = seen
                half_h, hang = 0.5 * h_meas, 0.5 * h_meas - TCP_BELOW_TOP
    R_held = ctx.arms.fk(giver, ctx.q[giver])[1].cpu().numpy()
    dev(ctx, "ho_hang", giver=giver, half_h=half_h, hang=hang)
    bottom_after = 2.0 * (half_h - TAKE_IN) + 0.02
    pg = yield from ctx.call(plan_give, ctx.arms, giver, R_held, hang, ctx.q[giver], toward, pool="cpu")
    pt = yield from ctx.call(plan_take, ctx.arms, taker, half_h, ctx.shell.q_wide[taker], toward, slot, bottom_after, pool="cpu")
    if pg is None or pt is None:
        ctx.note("no handover plan", pg is None, pt is None)
        return None
    p_g, R_g, q_g = pg
    p_t, R_t, a_t, q_tpre, phi = pt
    ctx.note("handover plan", np.round(p_g, 3).tolist(), np.round(p_t, 3).tolist(), round(phi))
    closing_axis = R_t.cpu().numpy().astype(np.float64)[:, 1]
    p_t = np.asarray(p_t, dtype=np.float64) + RECEIVER_SHIFT * closing_axis
    ctx.note("receiving pinch point", np.round(p_t, 3).tolist())
    # to the meeting point, the slice still hanging; the taker to its waiting pose at the same time
    m = Track(ctx.arms, giver, p_g, torch.tensor(R_held, dtype=torch.float32), 0.0, v=0.008, cap=90, stall=20, what="give_carry")
    yield from ctx.run({giver: m, taker: JointMove(q_tpre, 1.0, v=0.12, tol=0.02, cap=90, what="take_pre")}, "give_carry")
    dev(ctx, "ho_meet", giver=giver)
    if float(ctx.grip[giver]) < EMPTY:
        ctx.note("slice lost before the handover")
        return None
    # level, quickly; the taker in and closed at once
    m = Track(ctx.arms, giver, p_g, R_g, 0.0, v=0.006, v_rot=0.05, cap=70, stall=15, what="give")
    yield from ctx.run({giver: m}, "give")
    if not m.reached and m.ang > 0.15:  # the tracked turn stopped short: the planned joints
        yield from ctx.run({giver: JointMove(q_g, 0.0, v=0.07, tol=0.02, cap=60, what="give_joints")}, "give")
    yield from ctx.run({giver: Hold(None, 0.0, n=3)})
    dev(ctx, "ho_level", giver=giver, p_g=np.asarray(p_g), R_g=R_g.cpu().numpy(), p_t=np.asarray(p_t), R_t=R_t.cpu().numpy(), a_t=np.asarray(a_t), phi=float(phi),
        R_held=np.asarray(R_held), toward=toward, half_h=half_h, hang=hang)
    revised = receive_frame(ctx.arms, giver, ctx.q[giver], p_g, R_g, p_t, R_t, a_t)
    if revised is not None:
        p_t, R_t, a_t = revised
        route = yield from ctx.call(receive_approach, ctx.arms, taker, list(ctx.q), p_t, R_t, a_t, float(ctx.grip[giver]), pool="cpu")
        if route is None:
            ctx.note("receive pose has no clear approach")
            yield from undo_transfer(ctx, giver, R_held)
            return None
        q_pre, pre = route
        ctx.note("receive pose follows giver", np.round(p_t, 4).tolist())
        yield from ctx.run({taker: JointMove(q_pre, 1.0, what="receive_pre")}, "receive_pre")
        if not receive_near(*ctx.arms.fk(taker, ctx.q[taker]), pre, R_t):
            yield from undo_transfer(ctx, giver, R_held)
            return None
        # [src:model] Carry the original receiving direction into the reached giving frame for a short-edge retry.
        _, now = ctx.arms.fk(giver, ctx.q[giver])
        toward = now.cpu().numpy() @ R_g.cpu().numpy().T @ toward
    m = Track(ctx.arms, taker, p_t, R_t, 1.0, v=0.007, cap=40, stall=8, what="take")
    yield from ctx.run({taker: m}, "take")
    dev(ctx, "ho_in", giver=giver, left=float(m.left), ang=float(m.ang))
    if revised is not None:
        if not receive_near(*ctx.arms.fk(taker, ctx.q[taker]), p_t, R_t):
            ctx.note("receive approach stopped short")
            yield from undo_transfer(ctx, giver, R_held)
            return None

    yield from ctx.run({taker: Grip(None, 0.0, min_t=8, cap=12, ramp=0.08, what="take_close")}, "take_close")
    yield from ctx.run({taker: Hold(None, 0.0, n=3)})
    r = float(ctx.grip[taker])
    ctx.note("taker closed", round(r, 3))
    dev(ctx, "ho_closed", giver=giver, r=r)
    deeper = 0.0
    if r < EMPTY:  # met nothing: the slice's free edge is short of where it was thought to be (it sits deeper in the giver's fingers)
        deeper = RECEIVER_RETRY_IN
        yield from ctx.run({taker: Grip(None, 1.0, min_t=6, cap=10, ramp=0.1, what="take_reopen")}, "take_reopen")
        p_t = np.asarray(p_t, dtype=np.float64) - deeper * toward
        if revised is not None:
            here, _ = ctx.arms.fk(taker, ctx.q[taker])
            clear = yield from ctx.call(receive_path_clear, ctx.arms, taker, ctx.q[giver], [ctx.q[taker]],
                                        here.cpu().numpy(), p_t, R_t, float(ctx.grip[giver]), pool="cpu")
            if not clear:
                yield from undo_transfer(ctx, giver, R_held)
                return None
        m = Track(ctx.arms, taker, p_t, R_t, 1.0, v=0.007, cap=30, stall=8, what="take_deeper")
        yield from ctx.run({taker: m}, "take_deeper")
        if revised is not None and not receive_near(*ctx.arms.fk(taker, ctx.q[taker]), p_t, R_t):
            yield from undo_transfer(ctx, giver, R_held)
            return None
        yield from ctx.run({taker: Grip(None, 0.0, min_t=8, cap=12, ramp=0.08, what="take_close")}, "take_close")
        yield from ctx.run({taker: Hold(None, 0.0, n=3)})
        r = float(ctx.grip[taker])
        ctx.note("taker closed again", round(r, 3), round(deeper, 3))
        dev(ctx, "ho_closed", giver=giver, r=r, again=True)
    if not (EMPTY <= r <= TAKEN_MAX):
        yield from ctx.run({taker: Grip(None, 1.0, min_t=6, cap=10, ramp=0.1)})
        m = Track(ctx.arms, taker, p_t - TAKE_BACK * a_t, R_t, 1.0, v=0.006, cap=30, stall=8, what="take_back")
        yield from ctx.run({taker: m})
        # the giver turns it back to hanging (the caller puts it back into the rack)
        yield from ctx.run({giver: JointMove(ctx.arms.follow(giver, torch.tensor(p_g, dtype=torch.float32), torch.tensor(R_held, dtype=torch.float32), ctx.q[giver], iters=40)[0],
                                             0.0, v=0.06, tol=0.03, cap=60, what="give_undo")}, "give_undo")
        return None
    prior = None
    if measured_outline is not None:
        prior = transfer_outline_from_giver(measured_outline, R_held, ctx.arms.fk(giver, ctx.q[giver]),
                                            ctx.arms.fk(taker, ctx.q[taker]))
    # the giver lets go and backs off along its own approach
    yield from ctx.run({giver: Grip(None, 1.0, min_t=8, cap=12, ramp=0.1, what="give_open")}, "give_open")
    pg_now, Rg_now = ctx.arms.fk(giver, ctx.q[giver])
    a_g = Rg_now.cpu().numpy()[:, 0]
    m = Track(ctx.arms, giver, pg_now.cpu().numpy() - TAKE_BACK * a_g, Rg_now, 1.0, v=0.008, cap=30, stall=10, what="give_back")
    yield from ctx.run({giver: m}, "give_back")
    yield from ctx.run({taker: Hold(None, 0.0, n=4)})
    dev(ctx, "ho_done", giver=giver, r=float(ctx.grip[taker]))
    if float(ctx.grip[taker]) < EMPTY:
        ctx.note("slice lost at the handover")
        return None
    if prior is not None:
        ctx.mem["mt_giver_outline%d" % taker] = prior
    return float(half_h - TAKE_IN - deeper)


# S1 v3 (SuperMimic-native execution layer): the Cartesian servo above is executed natively when RDSK_NATIVE=1 (pre-planned free
# moves with a lookahead, upstream's law for contact moves; same constructor and results), and is this very class otherwise.
from ..s1_native import nativize as _nativize  # noqa: E402

Track = _nativize(Track)
