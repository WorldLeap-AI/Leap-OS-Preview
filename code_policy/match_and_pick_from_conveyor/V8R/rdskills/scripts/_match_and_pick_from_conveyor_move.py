"""Grasping a thing while it rides a moving surface (a conveyor belt): choose the arm and the place where the hand meets it, then
a time-indexed joint path in which the TCP moves with the belt the whole time (relative to the thing the hand only goes down,
closes and goes up, so neighbours on the belt never run into the fingers).

Inputs: the thing's estimate (objects.Estimate, world frame at step t_ref), the belt velocity measured from the head tracks
(m/step), the joints, the robot model. The arm trails its joint command by a step or two: the command runs LEAD steps ahead.
Written for match_and_pick_from_conveyor (proposed as a shared skill, requests/).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math

import numpy as np
import torch

from .. import calib, grasp as G
from ..kin import hand_rot, side_rot
from ..motion import JointMove, slerp_R

TIP = calib.TIP
TZ = calib.TABLE_Z


LEAD = int(1)  # steps the TCP command runs ahead of the time it is meant for (arm lag; held-out s111: with 2 the hand ran 3.4 mm ahead)
N_PRE = int(8)  # from PRE_UP above the hover pose down onto it
PRE_UP = 0.05  # pre-hover: further back along the approach
N_HOVER = int(4)
N_DESC = int(14)
N_CLOSE = int(7)
N_LIFT = int(16)
OPEN_EXTRA = 0.012  # open the fingers this much wider (each side) than the grasp search asked: the shape is a few mm off
LIFT = 0.16
LIFTS = (LIFT, 0.125)  # a lower lift where the higher one is out of reach (tall things)
LIFT_X = int(6)  # steps the lifting hand still moves with the belt
CLEAR = 0.035  # fingertips this far above the thing's top at the hover pose
SLACK = int(6)  # steps between arriving at the start pose and starting to follow the belt
V_MOVE = 0.12  # rad / step for the free move to the start pose
# where the hand meets the thing, x on the belt (world), per arm, in order of preference: in front of the arm's own base
# (arm bases at x = -/+0.3 from the robot model), a little to the inside
TILTS = tuple(math.radians(d) for d in (0.0, 25.0, -25.0, 45.0, -45.0))
ALONG_COST = 0.03
SIDE_SPREAD = 40.0  # deg: side grasps come from the robot's side within this of the +y direction
SIDE_PITCH = (0.0, math.radians(15.0))
SIDE_BACK = 0.08  # side grasps: the hover pose this far back along the approach
SIDE_COST = 0.03
WIDE = 0.075  # m: a footprint narrower side above this is too wide to span with the 8.9 cm opening and a margin
RIM_COST = -0.02  # rim pinches are preferred for such things
RIM_MAX_H = 0.036  # [src:measured] ... and only for flat, round things (p_match c4: 0.065 -> 0.036. First-plan measured heights, V2R / V3Rc1 held-out +
# V3R s300, 80 dish-like catches: flat dishes were lifted (75 of 77; the two measured tallest failed); a lying headset and a camera seen square
# were rim-pinched and blocked / empty: both now go to the wide-thing top grasps below); V1R used 0.08, no roundness test, and
RIM_MAX_ASPECT = 1.25  # pinched the "rim" of cameras, cups and phones (held-out s112: 2 of the 5 failures)
LOWLEAN_MIN_H = 0.06
LOWLEAN_FRAC = 0.25
LOWLEAN_TILTS = tuple(math.radians(d) for d in (65.0, -65.0, 55.0, -55.0))
LOWLEAN_BACK = 0.07
LOWLEAN_COST = -0.01  # wins over top grasps only when those are poor (off the centre of a too-wide thing)
CENTRE_W = 1.5  # cost per metre a top grasp's centre lies beyond 1 cm from the outline's centre (held-out s111: grasps 3-6 cm off the
# centre of an over-wide hull closed on nothing)
MEET = {0: (-0.26, -0.22, -0.30, -0.18, -0.34, -0.14, -0.38), 1: (0.24, 0.20, 0.28, 0.16, 0.32, 0.36, 0.12, 0.40, 0.44)}


def move_steps(q0, q1, v=V_MOVE, acc=JointMove.ACC):
    """Steps a JointMove takes over the largest joint distance (trapezoid), plus a few to settle."""
    d = float((torch.as_tensor(q1) - torch.as_tensor(q0)).abs().max())
    return int(math.ceil(d / v + v / acc)) + 4


def smooth(s):
    s = min(1.0, max(0.0, s))
    return s * s * (3.0 - 2.0 * s)


@dataclass
class Catch:
    arm: int
    g: G.Grasp
    R: np.ndarray  # hand rotation (columns: approach, closing axis, third)
    tcp_ref: np.ndarray  # TCP at the grasp, world frame at step t_ref
    v: np.ndarray  # belt velocity (x, y) m/step
    t_ref: int
    t_g: int  # the step the fingers start to close
    back: float  # hover pose: backed off this far along the approach from the grasp
    x_meet: float
    open_cmd: float
    tilt: float = 0.0
    lift: float = 0.16  # [src:hand-set] how high the hand rises after closing: well clear of the belt (tall things reach less high)
    n_pre: int = N_PRE
    n_hover: int = N_HOVER
    n_desc: int = N_DESC
    R_from: np.ndarray | None = None  # a re-aimed catch turns the hand from this rotation to R by step blend_end
    blend_end: int = 0
    q_start: torch.Tensor | None = None
    t_start: int = 0
    traj: list = field(default_factory=list)  # joint targets for steps t_start .. t_end (+LEAD)
    ok: bool = True
    info: dict = field(default_factory=dict)

    @property
    def a(self):
        return self.R[:, 0]

    @property
    def t_hover(self):
        return self.t_g - self.n_desc - self.n_hover

    @property
    def t_pre(self):
        return self.t_hover - self.n_pre

    @property
    def t_close(self):
        return self.t_g + N_CLOSE

    @property
    def t_end(self):
        return self.t_close + N_LIFT

    def grasp_at(self, t):
        p = self.tcp_ref.copy()
        p[:2] += self.v * (t - self.t_ref)
        return p

    def pose_at(self, t):
        """TCP position at step t along the whole catch (pre-hover -> hover -> along the approach -> close -> lift), moving with the
        belt; during the lift it moves with the belt only for the first LIFT_X steps (the thing is off the belt after that)."""
        if t > self.t_close:
            p = self.grasp_at(min(t, self.t_close + LIFT_X))
            s = smooth((t - self.t_close) / max(1, N_LIFT))
            return p + np.array([0.0, 0.0, self.lift * s])
        p = self.grasp_at(t)
        a = self.a
        if t <= self.t_hover:
            return p - a * (self.back + PRE_UP * smooth((self.t_hover - t) / max(1, self.n_pre)))
        if t <= self.t_hover + self.n_hover:
            return p - a * self.back
        if t <= self.t_g:
            s = smooth((t - self.t_hover - self.n_hover) / max(1, self.n_desc))
            return p - a * (self.back * (1.0 - s))
        return p

    def grip_at(self, t):
        if t < self.t_g:
            return self.open_cmd
        return max(0.0, self.open_cmd * (1.0 - (t - self.t_g) / 3.0))

    def target(self, t):
        """Joint target and gripper command for control step t."""
        k = min(len(self.traj) - 1, max(0, t + LEAD - self.t_start))
        return self.traj[k], self.grip_at(t)


QUICK = (4, 1, 9)  # pre-hover, hover and descent steps of a quick second try


def _tried(g, avoid):
    """A grasp like one already tried (same place and closing direction)."""
    for pos, ang in avoid:
        d = abs((g.ang - ang + math.pi / 2) % math.pi - math.pi / 2)
        if np.linalg.norm(g.pos[:2] - np.asarray(pos)[:2]) < 0.015 and d < math.radians(25):
            return True
    return False


def neighbour_cost(g, est):
    projected = [G.clutter(g, cam, mask) for cam, mask in est.info.get("neighbours", [])]
    return 0.30 * float(np.mean(projected)) if projected else 0.0  # [src:hand-set] penalty for projected finger overlap

def grasp_cost(g, v):
    """Search cost plus a charge for closing along the belt's direction (neighbours ride in front and behind; the hand's cross beam is
    18 cm long along its closing axis and 6 cm across it)."""
    d = v / max(1e-9, np.linalg.norm(v))
    along = abs(math.cos(g.ang) * d[0] + math.sin(g.ang) * d[1])
    return g.cost + ALONG_COST * along


def pad_section(est, g, rotation):
    """Place the inner pad faces around continuous material in the actual inclined hand frame."""
    desired = g.pos - np.array([0.0, 0.0, TIP])
    nearby = est.points - desired
    radius = calib.OPEN_GAP + calib.PAD_H
    nearby = nearby[(np.abs(nearby) <= radius).all(axis=1)]
    if len(nearby) < 8:  # [src:hand-set] minimum occupied samples around the proposed contact
        return None
    projected = nearby @ rotation
    axis_z, closing, side = projected.T
    options = []
    for dy in (0., -0.5 * calib.PAD_H, 0.5 * calib.PAD_H):
        near = (np.abs(side - dy) <= 0.5 * calib.PAD_H)
        spans = []
        for at in (-0.30 * calib.PAD_H, 0.30 * calib.PAD_H):  # [src:hand-set] sample two interior bands on each calibrated pad
            across = closing[near & (np.abs(axis_z - at) <= 1.5 * est.res)]  # [src:hand-set] resolve each band on the voxel grid
            if len(across) < 6:  # [src:hand-set] a visible band on both contact surfaces
                break
            spans.append(np.percentile(across, [4, 96]))  # [src:hand-set] ignore isolated outline voxels
        if len(spans) != 2:
            continue
        spans = np.asarray(spans)
        widths = spans[:, 1] - spans[:, 0] + est.res
        if widths.min() < 2 * est.res or widths.max() > calib.OPEN_GAP - est.res:
            continue
        mid = float(spans.mean())
        if abs(mid) > 0.5 * calib.OPEN_GAP:
            continue
        irregularity = float(np.abs(spans[0] - spans[1]).sum())
        options.append((irregularity + abs(dy) + abs(mid), mid, dy, float(widths.max())))
    if not options:
        return None
    _, mid, dy, width = min(options)
    centre = desired + mid * rotation[:, 1] + dy * rotation[:, 2]
    tcp = centre - rotation[:, 0] * (TIP - 0.5 * calib.PAD_H)
    return tcp, width


def _catches(g, arm, est, v, t_ref, x_meet, tilts, flips):
    """Catch candidates of one grasp at one meeting place. A top grasp: the fingertip point kept, the hand straight down or leaning
    (about its closing axis) so that it comes from the robot's side, never from beyond the belt. A side grasp (tall things): the hand
    level or pitched down a little, coming from the robot's side across the belt (neighbours ride in front and behind)."""
    top = float(est.top)
    out = []
    if v[0] == 0:
        return out
    if g.side:
        if math.sin(g.ang) < math.cos(math.radians(SIDE_SPREAD)):  # the approach within SIDE_SPREAD of 'away from the robot'
            return out
        for flip in (False, True):
            for pitch in SIDE_PITCH:
                R = side_rot(g.ang, pitch, flip).numpy().astype(np.float64)
                pos = g.pos.copy()
                t_g = t_ref + int(round((x_meet - pos[0]) / v[0]))
                c = Catch(arm, g, R, pos, np.asarray(v, dtype=np.float64), t_ref, t_g, SIDE_BACK, x_meet, G.open_cmd(min(0.5 * calib.OPEN_GAP, g.half + OPEN_EXTRA)), pitch)
                c.info["side"] = True
                out.append(c)
        return out
    tip = g.pos - np.array([0.0, 0.0, TIP])  # fingertip centre of the straight-down grasp
    for flip in flips:
        for tilt in (g.tilts or tilts):
            R = hand_rot(g.ang + flip, tilt).numpy().astype(np.float64)
            a = R[:, 0]
            if a[1] < -0.2:  # leaning back over the robot
                continue
            pos = tip - a * TIP
            section = pad_section(est, g, R) if g.kind == "supported" else None
            half = g.half
            if section is not None:
                pos, width = section
                half = max(half, 0.5 * width)
            low = (pos + a * TIP)[2] - 0.011 * abs(math.sin(tilt))
            need = TZ + min(0.003, max(0.0015, g.zt))
            if low < need:
                pos = pos + np.array([0.0, 0.0, need - low])
            t_g = t_ref + int(round((x_meet - pos[0]) / v[0]))
            back = max((top + CLEAR - (pos[2] - TIP * max(0.3, -a[2]))) / max(0.35, -a[2]), 0.05)
            if g.kind == "lowlean":  # the fingers pass beside the thing's lower body, under its wider top: no need to clear the top
                back = LOWLEAN_BACK
            c = Catch(arm, g, R, pos, np.asarray(v, dtype=np.float64), t_ref, t_g, back, x_meet, G.open_cmd(min(0.5 * calib.OPEN_GAP, half + OPEN_EXTRA)), tilt)
            if section is not None:
                c.info["pad_width"] = round(width, 4)
            out.append(c)
    return out


def rim_like(est):
    """Too wide for the hand to span, round and flat: a dish. Its rim is pinched, one finger inside, one outside (held-out s112:
    plates 13.6 x 12.8 cm, outline ratio 1.06-1.08, 1.6-2.4 cm high; the cameras and cups that V1R also pinched by the 'rim' were
    1.4-1.7 : 1 and 5.6-8.4 cm high)."""
    lo, sh = float(est.size[0]), float(est.size[1])
    return sh > WIDE and lo / max(sh, 1e-6) < RIM_MAX_ASPECT and float(est.height) < RIM_MAX_H


def lowlean_like(est):
    """Tall and wider than the hand can span: a straight-down pinch cannot reach below its top (a cup wider at the rim
    than the hand opening: V1R closed on a chord at its edge and missed or let it slip, held-out s112/s113 1 of 6)."""
    return float(est.height) >= LOWLEAN_MIN_H and float(est.size[1]) > WIDE


def lowlean_cands(est):
    """Pinches of its lower body from the robot's side with the hand leaning far forward (55-65 deg): the fingertips a quarter of the
    height up, the closing axis along the belt through the outline's centre (+-20 deg), the fingers passing under the wide top.
    The way the earlier mesh-based expert took the cup (70 deg forward, at its foot); here from the measured outline only."""
    h = float(est.height)
    zt = max(0.012, LOWLEAN_FRAC * h)
    cx, cy = est.centre
    out = []
    for k, ang in enumerate((0.0, math.radians(20.0), math.radians(-20.0))):
        g = G.Grasp(np.array([cx, cy, est.table_z + zt + TIP]), ang, 0.5 * calib.OPEN_GAP - 0.001, float(est.size[1]), LOWLEAN_COST + 0.01 * k, zt,
                    False, "lowlean", LOWLEAN_TILTS)
        out.append(g)
    return out


def rim_cands(est):
    rim = G.rim_grasps(est, depth=min(0.018, 0.6 * float(est.height)))
    for g in rim:
        g.cost += RIM_COST
    return rim


def plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=(1, 0), meets=None, cands=None, n_cands=6, flips=(0.0, math.pi), tilts=None,
               min_t=None, n_try=4, quick=False, avoid=(), require_pad=False):
    """The first feasible (arm, meeting place, grasp, hand lean and flip) in order of preference: every pose of the catch reachable
    (pre-hover, hover, grasp, closed, lifted), the free move to the pre-hover pose done in time, and the whole time-indexed path
    followed by the IK on one branch. -> Catch (with its path) or None."""
    v = np.asarray(v, dtype=np.float64)
    if float(np.linalg.norm(v)) < 1e-5 or abs(v[0]) < 1e-5:
        return None
    if cands is None:
        cands = G.candidates(est, side=True)
        if rim_like(est):
            # wider than the hand can span: pinch its rim, one finger inside and one outside (like a bowl's; a plate on the belt)
            cands = list(cands) + rim_cands(est)
        if lowlean_like(est):
            cands = list(cands) + lowlean_cands(est)
    for g in cands:
        g.cost += neighbour_cost(g, est)
    ctr = np.asarray(est.centre, dtype=np.float64)
    off = lambda g: CENTRE_W * max(0.0, float(np.linalg.norm(g.pos[:2] - ctr)) - 0.01)  # noqa: E731
    off = lambda g: 0.0 if g.kind == "rim" else CENTRE_W * max(0.0, float(np.linalg.norm(g.pos[:2] - ctr)) - 0.01)  # noqa: E731
    tops = sorted([g for g in cands if not g.side], key=lambda g: grasp_cost(g, v) + off(g))[:n_cands]
    sides = sorted([g for g in cands if g.side], key=lambda g: g.cost)[:n_cands]
    cands = sorted(tops + sides, key=lambda g: grasp_cost(g, v) + (0.0 if g.side else off(g)) + (SIDE_COST if g.side else 0.0) + (0.05 if _tried(g, avoid) else 0.0))
    if not cands:
        return None
    tilts = TILTS if tilts is None else tilts
    table = MEET if meets is None else meets
    for arm in arms_order:
        for x_meet in table.get(arm, ()):
            combos, poses = [], []
            for rank, g in enumerate(cands):
                for c0 in _catches(g, arm, est, v, t_ref, x_meet, tilts, flips):
                    if require_pad and "pad_width" not in c0.info:
                        continue
                    if quick:  # a second try from close by: a shorter way in
                        c0.n_pre, c0.n_hover, c0.n_desc = QUICK
                    if c0.t_pre - SLACK - 8 < t_now or (min_t is not None and c0.t_g < min_t):
                        continue
                    for lift in LIFTS:
                        c = copy.copy(c0)
                        c.info = dict(c0.info, rank=rank)
                        c.lift = lift
                        k0 = len(poses)
                        for tt in (c.t_pre, c.t_hover, c.t_g, c.t_close, c.t_end):
                            poses.append((c.pose_at(tt), torch.tensor(c.R, dtype=torch.float32)))
                        combos.append((c, k0))
            if not combos:
                continue
            sol = arms.solve_many(arm, poses, q_now[arm], seeds=10, iters=40)
            ok = []
            for c, k0 in combos:
                qs = [sol[k0 + j] for j in range(5)]
                if not all(o for _, o in qs):
                    continue
                n = move_steps(q_now[arm], qs[0][0])
                if t_now + n + SLACK > c.t_pre:
                    continue
                c.q_start, c.t_start = qs[0][0], c.t_pre
                c.info.update(move=n)
                ok.append(c)
            # straight hands and good grasps first
            ok.sort(key=lambda c: (c.info["rank"] * 0.5 + (0.0 if c.g.kind == "lowlean" else abs(math.degrees(c.tilt)) / 15.0) + (LIFTS[0] - c.lift) * 30.0))
            for c in ok[:n_try]:
                build_path(arms, c)
                if c.ok:
                    c.info.update({"arm": arm, "x_meet": x_meet, "t_g": c.t_g, "t_pre": c.t_pre, "ang_deg": round(math.degrees(c.g.ang), 1),
                                   "tilt_deg": round(math.degrees(c.tilt), 1), "half": round(c.g.half, 4), "cw": round(c.g.cw, 4), "zt": round(c.g.zt, 4),
                                   "back": round(c.back, 3), "lift": c.lift, "side": bool(c.g.side), "kind": c.g.kind, "tcp_ref": np.round(c.tcp_ref, 4).tolist()})
                    return c
    return None


def build_path(arms, c: Catch, iters=25):
    """Joint targets for every step of the catch, each IK from the previous solution (one branch). c.ok False if the IK lost the pose."""
    q = c.q_start.clone()
    traj, bad = [], 0
    for t in range(c.t_start, c.t_end + LEAD + 2):
        p = c.pose_at(t)
        R = c.R
        if c.R_from is not None and t < c.blend_end:
            R = slerp_R(c.R_from, c.R, (t - c.t_start + 1) / max(1, c.blend_end - c.t_start))
        Rt = torch.tensor(np.asarray(R, dtype=np.float64), dtype=torch.float32)
        qn, ok = arms.follow(c.arm, tuple(float(x) for x in p), Rt, q, iters=iters)
        if not ok:
            qn, ok = arms.follow(c.arm, tuple(float(x) for x in p), Rt, q, iters=80)
        if not ok or float((qn - q).abs().max()) > 0.25:
            bad += 1
            qn = q
        traj.append(qn)
        q = qn
    c.traj = traj
    c.ok = bad <= 2
    c.info["ik_bad"] = bad
    return c


def refine_catch(arms, c: Catch, est, t_now, q_now, max_turn=math.radians(35), max_shift=0.05, n_try=3, budget=6.0):
    """The same catch (arm, meeting time, hand lean) re-aimed at a better estimate of the thing (made at the hover pose with a look
    from above): the best top grasp of `est` whose closing direction is within max_turn of the planned one and whose grasp point
    moved at most max_shift, the hand flip nearest the current one, the rest of the path rebuilt from the joints now.
    -> Catch (path from t_now) or None (keep the old one)."""
    if c.g.side or c.g.kind == "lowlean" or est is None or not est.ok:
        return None
    v = c.v
    ctr = np.asarray(est.centre, dtype=np.float64)
    rim = c.g.kind == "rim"
    if rim and not rim_like(est):
        return None
    import time

    t0 = time.time()
    rows = []
    for g in (rim_cands(est) if rim else G.candidates(est, side=False)):
        if g.side:
            continue
        turn = abs((g.ang - c.g.ang + math.pi / 2) % math.pi - math.pi / 2)
        if turn > max_turn:
            continue
        cost = neighbour_cost(g, est) + grasp_cost(g, v) + (0.0 if rim else CENTRE_W * max(0.0, float(np.linalg.norm(g.pos[:2] - ctr)) - 0.01)) + 0.002 * math.degrees(turn)
        rows.append((cost, g))
    rows.sort(key=lambda r: r[0])
    for _, g in rows[:n_try]:
        if time.time() - t0 > budget:  # the thing does not wait: keep the old plan
            break
        best = None
        for c2 in _catches(g, c.arm, est, v, c.t_ref, c.x_meet, (c.tilt,) if not rim else (g.tilts or (c.tilt,)), (0.0, math.pi)):
            d = float(np.abs(c2.R - c.R).sum())
            if best is None or d < best[0]:
                best = (d, c2)
        if best is None:
            continue
        c2 = best[1]
        shift = float(np.linalg.norm(c2.tcp_ref - c.tcp_ref))
        if shift > max_shift:
            continue
        c2.t_g, c2.lift = c.t_g, c.lift
        c2.n_pre, c2.n_hover, c2.n_desc = c.n_pre, c.n_hover, c.n_desc
        c2.q_start, c2.t_start = torch.as_tensor(q_now, dtype=torch.float32).clone(), int(t_now)
        c2.R_from, c2.blend_end = c.R.copy(), int(t_now) + 4
        build_path(arms, c2)
        if not c2.ok:
            continue
        c2.info = dict(c.info, refined={"shift_mm": round(1000 * shift, 1), "ang_deg": round(math.degrees(g.ang), 1), "cw": round(g.cw, 4),
                                        "zt": round(g.zt, 4), "half": round(g.half, 4), "tcp_ref": np.round(c2.tcp_ref, 4).tolist()})
        return c2
    return None


TALL_H = 0.16  # [src:rl] m: measured height from which a thing is pinched low (conveyor_rl dev replays, set 910: bottles read <= 0.128, a figure on its base 0.19-0.22)
WIDE_SHORT = 0.12  # [src:measured] m: footprint short side above which a thing that is no dish keeps the library's own choice
WIDE_MIN_H = 0.03  # [src:measured] (conveyor_rl set 910: camera short side 0.138-0.158, 0.056-0.072 high; ice cream 0.100 at most; plates and headsets are dishes)
TILT25 = (math.radians(25.0), math.radians(-25.0))  # [src:rl] conveyor_rl dev replays: plain top grasps leaning 25 deg held better (puppet 100 % vs 76 % upright)
TILT45 = (math.radians(45.0), math.radians(-45.0))  # [src:rl] p_match c4: wide non-dish things (a camera standing, lens out; a lying headset) by
# top grasps leaning 45 deg, re-aimed from a look from above at the hover pose (camera-only dev layouts seed 303: 2/10 -> 6/10, lowlean / rim before)


def shape_kind(est):
    """'tall', 'wide', 'plain' or None (the library's own choice) from the measured shape alone (p_match c1 = conveyor_rl V3Rc1 without its
    45 deg top grasp for wide things: that one lifted 2 of 12 in whole episodes, so wide things keep V3R's choice). Dev set 910, replays
    of the first catch from saved starts (2 tries of every kind per start): a 24 cm figure on its own round base, low leaning pinch 56 %
    against 31 % for the library's choice (top grasps close on nothing above its thin top)."""
    if est is None or not getattr(est, "ok", True):
        return None
    h, sh = float(est.height), float(est.size[1])
    if h >= TALL_H:
        return "tall"
    if sh > WIDE_SHORT and h >= WIDE_MIN_H and not rim_like(est):
        return "wide"  # wide and no dish (a camera standing with its lens out, a lying headset): top grasps at 45 deg, re-aimed from above
    if not rim_like(est) and not lowlean_like(est):
        return "plain"  # a top grasp, the hand leaning 25 deg (dev replays: puppet 100 % against 76 % upright; bottles, phones as before)
    return None


def middle_grasps(est):
    """Measure both sides of a short strip at the pads instead of using the widest part of the outline."""
    long_side, short_side = est.size
    if long_side < 1.6 * short_side or est.height >= short_side:  # [src:hand-set] low elongated outlines
        return []
    pts = est.local()
    result = []
    for offset in (0.0, 0.14, -0.14):  # [src:hand-set] centre, then a short distance either side
        anchor = offset * long_side * np.array([math.cos(est.yaw), math.sin(est.yaw)])
        for delta in (0, 15, -15):  # [src:hand-set] opposed faces near the transverse direction
            ang = est.yaw + math.radians(90 + delta)
            u = np.array([math.cos(ang), math.sin(ang)])
            across = np.array([-u[1], u[0]])
            loc = pts[:, :2] - anchor
            for fraction in (0.26, 0.43):  # [src:hand-set] two sections below the observed midline
                z = max(est.res, fraction * est.height)
                pad = (np.abs(loc @ across) <= 0.012) & (np.abs(pts[:, 2] - z - 0.011) <= 0.012)  # [src:calib] sample the contact band around the centre of the finger pad
                if np.count_nonzero(pad) < 12:  # [src:hand-set] reject sparse sections
                    continue
                lo, hi = np.quantile(loc[pad] @ u, [0.03, 0.97])  # [src:hand-set] reject isolated hull voxels
                width = hi - lo + est.res
                if not (2 * est.res < width <= calib.OPEN_GAP):
                    continue
                xy = np.asarray(est.centre) + anchor + 0.5 * (lo + hi) * u
                half = min(0.5 * calib.OPEN_GAP, 0.5 * width + est.res)
                cost = abs(offset) * long_side + 0.001 * abs(delta)  # [src:hand-set] prefer a centred transverse contact
                result.append(G.Grasp(np.r_[xy, est.table_z + z + TIP], ang, half, width, cost, z, False, "middle"))
    return result


def stem_grasps(est):
    """Aim at the centre of a graspable lower-body section in a tall, asymmetric shape."""
    points = est.points
    result = []
    for frac in (0.28, 0.38, 0.48):  # [src:hand-set] below the larger upper part, above a standing base
        z = frac * est.height
        band = points[np.abs(points[:, 2] - (est.table_z + z)) <= 0.012, :2]  # [src:calib] half the finger-pad contact height with voxel allowance
        if len(band) < 12:  # [src:hand-set] distinct hull samples
            continue
        for angle in (0, 20, -20):  # [src:hand-set] approach across the belt
            ang = math.radians(angle)
            u = np.array([math.cos(ang), math.sin(ang)])
            side = np.array([-u[1], u[0]])
            lo, hi = np.percentile(band @ u, [5, 95])  # [src:hand-set] remove isolated hull voxels
            width = hi - lo + est.res
            if not 2 * est.res < width <= calib.OPEN_GAP:
                continue
            xy = 0.5 * (lo + hi) * u + np.median(band @ side) * side
            cost = LOWLEAN_COST + abs(frac - LOWLEAN_FRAC) * 0.1 + abs(angle) * 0.0003  # [src:hand-set] favour low and frontal
            result.append(G.Grasp(np.r_[xy, est.table_z + z + TIP], ang, 0.5 * calib.OPEN_GAP, width, cost,
                                  z, False, "lowlean", LOWLEAN_TILTS))
    return result


def middle_body_grasps(est):
    """Choose a vertically continuous middle section so a tall load hangs below the pads."""
    points = est.local()
    candidates = []
    for frac in (0.58, 0.68, 0.50):  # [src:hand-set] several contact heights about the object's middle
        height = frac * est.height
        bands = [points[np.abs(points[:, 2] - height - dz) <= 1.5 * est.res, :2]
                 for dz in (-0.5 * calib.PAD_H, 0.0, 0.5 * calib.PAD_H)]
        if min(map(len, bands)) < 8:  # [src:hand-set] minimum support across the pad
            continue
        for angle in (est.yaw, est.yaw + np.pi / 2, 0.0, math.radians(25), -math.radians(25)):
            axis = np.array([math.cos(angle), math.sin(angle)])
            side = np.array([-axis[1], axis[0]])
            edges = np.array([np.percentile(band @ axis, [7, 93]) for band in bands])  # [src:hand-set] robust opposing surfaces
            width = float(np.max(edges[:, 1] - edges[:, 0]) + est.res)
            if width + 2 * est.res >= calib.OPEN_GAP or np.min(edges[:, 1] - edges[:, 0]) < 2 * est.res:
                continue
            contact = np.median(edges.mean(axis=1)) * axis + np.median(bands[1] @ side) * side
            width_change = np.ptp(edges, axis=0).sum()
            cost = width_change + abs(frac - 0.60) * calib.PAD_H  # [src:hand-set] prefer parallel contact through the pad height
            tilts = tuple(math.radians(a) for a in (50, -50, 65, -65))  # [src:hand-set] oblique approaches for a raised pinch
            xyz = np.r_[np.asarray(est.centre) + contact, est.table_z + height + TIP]
            candidates.append(G.Grasp(xyz, angle, min(0.5 * calib.OPEN_GAP, 0.5 * width + est.res),
                                      width, cost, height, False, "lowlean", tilts))
    return candidates


def supported_grasps(est):
    """Find a substantial, graspable protrusion in the observed hull of a broad object."""
    long_side = float(max(est.size))
    pts = est.local()
    along = np.array([math.cos(est.yaw), math.sin(est.yaw)])
    options = []
    for fraction in (0.0, -0.20, 0.20, -0.36, 0.36):  # [src:hand-set] test body and protrusions on either end
        anchor = fraction * long_side * along
        for turn in (0, 20, -20, 90):  # [src:hand-set] opposed contacts about the main and transverse axes
            ang = est.yaw + math.radians(90 + turn)
            u = np.array([math.cos(ang), math.sin(ang)])
            side = np.array([-u[1], u[0]])
            delta = pts[:, :2] - anchor
            for height in (0.30, 0.48):  # [src:hand-set] engage below the top surface
                z = max(est.res, height * est.height)
                which = (np.abs(delta @ side) < 0.012) & (np.abs(pts[:, 2] - z - 0.011) <= 0.012)  # [src:calib] include a voxel allowance around the finger-pad contact area
                if np.count_nonzero(which) < 16:  # [src:hand-set] reject sparsely supported sections
                    continue
                lo, hi = np.percentile(delta[which] @ u, [2, 98])  # [src:hand-set] suppress isolated silhouette voxels
                width = hi - lo + est.res
                if not 0.35 * calib.OPEN_GAP <= width <= calib.OPEN_GAP - est.res:  # [src:hand-set] substantial contact with approach clearance
                    continue
                xy = np.asarray(est.centre) + anchor + 0.5 * (hi + lo) * u
                pick = np.r_[xy, est.table_z + z + TIP]
                cost = 0.25 * abs(fraction) * long_side + abs(width - 0.70 * calib.OPEN_GAP)  # [src:hand-set] favour broad, central support
                options.append(G.Grasp(pick, ang, 0.5 * width + 0.5 * est.res, width, cost, z, False, "supported"))
    return options


def shoulder_grasps(est):
    """Pinch the narrower, still-supported material beside a measurable change of cross-section."""
    points = est.local()
    options = []
    for heading in (est.yaw, est.yaw + math.pi / 2):
        axis = np.array([math.cos(heading), math.sin(heading)])
        close = np.array([-axis[1], axis[0]])
        along = points[:, :2] @ axis
        across = points[:, :2] @ close
        lo, hi = np.percentile(along, (2, 98))  # [src:hand-set] remove isolated outline voxels
        spacing = calib.PAD_H
        if hi - lo < 3 * spacing:  # [src:calib] room to measure material on both sides of the pads
            continue
        for fraction in (0.33, 0.50, 0.67):  # [src:hand-set] separate contact bands through the observed profile
            height = fraction * est.height
            level = np.abs(points[:, 2] - height) <= 0.5 * calib.PAD_H
            for position in np.arange(lo + spacing, hi - spacing, 1.5 * est.res):  # [src:hand-set] overlap adjacent sampled strips
                spans = []
                for offset in (-spacing, 0.0, spacing):
                    section = across[level & (np.abs(along - position - offset) <= 0.35 * calib.PAD_H)]  # [src:hand-set] local neighbourhood of a pad
                    if len(section) < 8:  # [src:hand-set] require reliable occupied strips on each side
                        break
                    spans.append(np.percentile(section, (5, 95)))  # [src:hand-set] robust boundaries of each strip
                if len(spans) != 3:
                    continue
                bounds = np.asarray(spans)
                width = bounds[:, 1] - bounds[:, 0] + est.res
                centres = bounds.mean(axis=1)
                here = width[1]
                if here <= 3 * est.res or here + 2 * est.res >= calib.OPEN_GAP:  # [src:hand-set] require resolved material and opening clearance
                    continue
                shoulder = max(width[0], width[2]) - here
                if shoulder < max(2 * est.res, 0.18 * here):  # [src:hand-set] a resolved enlargement, clear of mask noise
                    continue
                if min(width[0], width[2]) < 0.55 * here or np.max(np.abs(centres - centres[1])) > 0.65 * here:  # [src:hand-set] require continuous support
                    continue
                xy = position * axis + centres[1] * close
                cost = np.linalg.norm(xy) - 0.35 * min(shoulder, here)  # [src:hand-set] near the load centre with an axial shoulder
                xyz = np.r_[np.asarray(est.centre) + xy, est.table_z + height + TIP]
                options.append(G.Grasp(xyz, heading + math.pi / 2, min(0.5 * calib.OPEN_GAP, 0.5 * here + est.res),
                                       here, cost, height, False, "supported"))
    return options


SHOULDER_SLACK = 0.012  # [src:rl] o_ttt: the head-view outline is wider than the thing by about a voxel and the mask edge on each side;
# a thing whose measured short side exceeds the opening by less than this may still be spanned, so it keeps the previous grasp choice
# (the script's own outlines in c42 dev runs: things read 0.097-0.098 across were sent to the shoulder pinch and lost 2 of 2; those read 0.108-0.170 across were lifted)
TALL_HEAD_FIRST = False  # [src:hand-set] o_ttt: a tall thing is first taken at its top from above (the fingers come down past nothing)
HEAD_DEPTHS = (0.035, 0.05, 0.025)  # [src:hand-set] fingertips this far below the measured top, in order of preference
HEAD_TILTS = tuple(math.radians(d) for d in (0.0, 25.0, -25.0))  # [src:hand-set] a hand straight down or leaning a little


def head_grasps(est):
    """Top grasps of a tall thing's uppermost part: the fingertips a few cm below the measured top, the closing direction across the
    narrowest width of that top band (the head of a figure, the cap of a standing bottle). Nothing is above it, so the fingers come
    straight down past nothing; held there, the rest of the thing hangs under the hand. Widths are read from the measured outline."""
    pts = est.local()
    H = float(est.height)
    out = []
    for k, depth in enumerate(HEAD_DEPTHS):
        z = H - depth
        if z < 0.5 * H:
            continue
        band = pts[(pts[:, 2] >= z - est.res) & (pts[:, 2] <= z + calib.PAD_H), :2]  # the part between the pads (fingertip up to the pad top)
        if len(band) < 8:  # [src:hand-set] too few outline samples to read a width
            continue
        for deg in range(0, 180, 15):  # [src:hand-set] closing directions every 15 deg
            ang = math.radians(deg)
            u = np.array([math.cos(ang), math.sin(ang)])
            side = np.array([-u[1], u[0]])
            lo, hi = np.percentile(band @ u, [4, 96])  # [src:hand-set] ignore isolated outline voxels
            width = float(hi - lo + est.res)
            if width + 2 * est.res >= calib.OPEN_GAP or width < 2 * est.res:
                continue
            xy = np.asarray(est.centre) + 0.5 * (lo + hi) * u + float(np.median(band @ side)) * side
            cost = width + 0.01 * k  # [src:hand-set] the narrowest closing, then the preferred depth
            out.append(G.Grasp(np.r_[xy, est.table_z + z + TIP], ang, 0.5 * calib.OPEN_GAP - 0.001, width, cost, z, False, "head",
                               HEAD_TILTS))
    return out


def plan_job(arms, est, v, t_ref, t_now, q_now, arms_order=(1, 0), meets=None, min_t=None, quick=False, avoid=()):
    kind = shape_kind(est)
    if est.size[1] > calib.OPEN_GAP + SHOULDER_SLACK and est.height < est.size[1] and not rim_like(est):
        patches = shoulder_grasps(est)
        if patches:
            tilts = (0.0, *TILT25, *TILT45)
            contact = plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=arms_order, meets=meets,
                                 cands=patches, tilts=tilts, min_t=min_t, quick=quick, avoid=avoid, require_pad=True)
            if contact is not None and contact.ok:
                contact.info["shape_kind"] = "supported_shoulder"
                return contact
    if kind == "plain":
        options = middle_grasps(est)
        if options:
            tilts = tuple(math.radians(a) for a in (0, 25, -25, 40, -40))  # [src:hand-set] permit a reachable approach about the closing axis
            c = plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=arms_order, meets=meets, cands=options,
                           tilts=tilts, min_t=min_t, quick=quick, avoid=avoid)
            if c is not None and c.ok:
                c.info["shape_kind"] = "middle"
                return c
    if kind == "tall" and TALL_HEAD_FIRST:
        options = head_grasps(est)
        if options:
            head = plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=arms_order, meets=meets, cands=options, n_cands=8,
                              min_t=min_t, quick=quick, avoid=avoid)
            if head is not None and head.ok:
                head.info["shape_kind"] = "head"
                return head
    if kind == "tall":
        options = middle_body_grasps(est)
        if options:
            trunk = plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=arms_order, meets=meets,
                               cands=options, min_t=min_t, quick=quick, avoid=avoid)
            if trunk is not None and trunk.ok:
                trunk.info["shape_kind"] = "middle_body"
                return trunk
    if kind == "wide":
        options = supported_grasps(est)
        if options:
            tilts = tuple(math.radians(a) for a in (0, 25, -25, 45, -45))  # [src:hand-set] choose a reachable wrist inclination
            wide = plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=arms_order, meets=meets, cands=options,
                              tilts=tilts, min_t=min_t, quick=quick, avoid=avoid)
            if wide is not None and wide.ok:
                wide.info["shape_kind"] = "supported"
                return wide
    if kind is not None:
        if kind == "tall":
            cands, tilts = stem_grasps(est) or lowlean_cands(est), None
        elif kind == "wide":
            cands, tilts = [g for g in G.candidates(est, side=True) if not g.side], TILT45
        else:
            cands, tilts = [g for g in G.candidates(est, side=True) if not g.side], TILT25
        if cands:
            c = plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=arms_order, meets=meets, cands=cands, tilts=tilts, min_t=min_t, quick=quick,
                           avoid=avoid)
            if c is not None and c.ok:
                c.info["shape_kind"] = kind
                return c
    return plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=arms_order, meets=meets, min_t=min_t, quick=quick, avoid=avoid)


class Follow:
    """Motion primitive: the catch's time-indexed joint path (reads the control step from ctx), done after its last step."""

    def __init__(self, ctx, c: Catch, until_t=None, what="catch"):
        self.ctx, self.c, self.what = ctx, c, what
        self.until_t = c.t_end if until_t is None else until_t

    def step(self, q, grip):
        t = self.ctx.t
        target, cmd = self.c.target(t)
        return target, cmd, t >= self.until_t
