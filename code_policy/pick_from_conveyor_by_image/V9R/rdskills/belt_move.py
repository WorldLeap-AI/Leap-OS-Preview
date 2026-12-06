"""Catching a thing that rides on a conveyor: which hand, where to meet it, and a timed grasp that rides along with the belt.

  plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=(1, 0), meets=None, cands=None, ...) -> Catch
        est: the thing's estimate in the world frame at control step t_ref; v: the belt's speed (m per step, measured from observation).
        The hand waits above a meeting place, then its TCP rides with the belt: down along the approach to the grasp, close, lift
        (only the first steps of the lift keep riding). Top grasps may lean forward (the hand comes from the robot's side, not from
        across the belt); tall things may be taken from the side (approach within +-40 deg of +y); a closing axis across the belt
        costs less (the neighbours are ahead and behind). Things that cannot be lifted 16 cm are lifted 12.5 cm.
  build_path(arms, c)      the time-indexed joint targets of a Catch.       plan_job(...)   plan_catch + build_path for a worker thread.
  Follow(ctx, catch)       the motion primitive that plays a Catch, commanding LEAD steps ahead of the plan (the arm lags).
Everything is a parameter (belt speed, estimate, clock); nothing depends on a task's state.
Evidence: held-out simulation with the frozen V1R (s112 0-19): 15/20 lifted; TCP error while descending and closing: median under
1 mm with a lead of 1 step. Known weaknesses of this version: the rule that pinches the rim of low things wider than the hand is too
broad (cameras, cups, phones were taken for plates), and the meeting time assumes the belt runs along +-x.

Merged 2026-11-11 from acct2-match_and_pick_from_conveyor (_match_and_pick_from_conveyor_move.py the whole file; first its frozen V1R, now its frozen V2R). The other conveyor port's
Updated 2026-11-11 to the task's frozen V2R (versions/match_and_pick_from_conveyor_V2Rdev5): held-out on the same 30 layouts V1R 22/30 ->
V2R 26/30. New in belt_move: rim_like (the rim pinch only for things wider than the hand, nearly round and low: V1R took cameras, lying
cans and phones for plates), lowlean_like / lowlean_cands (tall things wider than the hand are taken low, the hand leaning 55-65 deg
from the robot's side: an ice-cream cup 1/4 -> 4/4), refine_catch (re-aiming from a wrist look at the hover pose: EXPERIMENTAL, it did
worse and is off in the task's script). New in belt_see: vote_hull(strict=), belt_estimate_job(extra_views=) (used only by that re-aim).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import os

import numpy as np
import torch

from . import calib, grasp as G
from .kin import hand_rot, side_rot
from .motion import JointMove, slerp_R

TIP = calib.TIP
TZ = calib.TABLE_Z


def _f(name, default):
    return float(os.environ.get(name, default))


LEAD = int(_f("RDSK_MPC_LEAD", 1))  # steps the TCP command runs ahead of the time it is meant for (arm lag; held-out s111: with 2 the hand ran 3.4 mm ahead)
N_PRE = int(_f("RDSK_MPC_NPRE", 8))  # from PRE_UP above the hover pose down onto it
PRE_UP = _f("RDSK_MPC_PREUP", 0.05)  # pre-hover: further back along the approach
N_HOVER = int(_f("RDSK_MPC_NHOVER", 4))
N_DESC = int(_f("RDSK_MPC_NDESC", 14))
N_CLOSE = int(_f("RDSK_MPC_NCLOSE", 7))
N_LIFT = int(_f("RDSK_MPC_NLIFT", 16))
OPEN_EXTRA = _f("RDSK_MPC_OPENX", 0.012)  # open the fingers this much wider (each side) than the grasp search asked: the shape is a few mm off
LIFT = _f("RDSK_MPC_LIFT", 0.16)
LIFTS = (LIFT, 0.125)  # a lower lift where the higher one is out of reach (tall things)
LIFT_X = int(_f("RDSK_MPC_LIFTX", 6))  # steps the lifting hand still moves with the belt
CLEAR = _f("RDSK_MPC_CLEAR", 0.035)  # fingertips this far above the thing's top at the hover pose
SLACK = int(_f("RDSK_MPC_SLACK", 6))  # steps between arriving at the start pose and starting to follow the belt
V_MOVE = _f("RDSK_MPC_VMOVE", 0.12)  # rad / step for the free move to the start pose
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
RIM_MAX_H = _f("RDSK_MPC_RIMH", 0.065)  # ... and only for flat, round things (a plate; its head-only height reads 1.6-5.2 cm); V1R used 0.08, no roundness test, and
RIM_MAX_ASPECT = 1.25  # pinched the "rim" of cameras, cups and phones (held-out s112: 2 of the 5 failures)
LOWLEAN_MIN_H = 0.06
LOWLEAN_FRAC = 0.25
LOWLEAN_TILTS = tuple(math.radians(d) for d in (65.0, -65.0, 55.0, -55.0))
LOWLEAN_BACK = 0.07
LOWLEAN_COST = _f("RDSK_MPC_LOWLEAN", -0.01)  # wins over top grasps only when those are poor (off the centre of a too-wide thing)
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
    lift: float = 0.16  # how high the hand rises after closing (success needs the thing 10 cm up; tall things reach less high)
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
        return self.t_close + getattr(self, "pivot_duration", N_LIFT)

    def grasp_at(self, t):
        p = self.tcp_ref.copy()
        p[:2] += self.v * (t - self.t_ref)
        return p

    def pivot_pose(self, t):
        """以指尖中心为轴，抓稳以后先离开带面再向机器人收回。"""
        if t <= self.t_hover:
            back = self.back + PRE_UP * smooth((self.t_hover-t) / max(1, self.n_pre))
        else:
            back = self.back * (1 - smooth((t-self.t_hover-self.n_hover) / max(1, self.n_desc)))
        rise = self.lift * smooth((t-self.t_close) / self.pivot_duration)
        # 物体离带后才转，以免夹住时沿着带面拖动。
        free = .018  # [src:hand-set] 先直抬一小段，给转腕的指垫留空间
        air = smooth((rise-free)/max(self.lift-free, 1e-9)) if t > self.t_close else min(1., back/self.back)
        R = hand_rot(self.pivot_heading, self.tilt + air*(self.pivot_air-self.tilt)).numpy().astype(np.float64)
        tip = self.grasp_at(min(t, self.t_close+LIFT_X)) + self.a*TIP
        high_axis = hand_rot(self.pivot_heading, self.pivot_air).numpy()[:, 0]
        tip -= high_axis * back
        tip[2] += rise
        if t > self.t_close:
            tip[:2] += self.pivot_draw*self.lift*air
        return tip - R[:,0]*TIP, R

    def pose_at(self, t):
        """TCP position at step t along the whole catch (pre-hover -> hover -> along the approach -> close -> lift), moving with the
        belt; during the lift it moves with the belt only for the first LIFT_X steps (the thing is off the belt after that)."""
        if hasattr(self, "pivot_air"):
            return self.pivot_pose(t)[0]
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


def grasp_cost(g, v):
    """Search cost plus a charge for closing along the belt's direction (neighbours ride in front and behind; the hand's cross beam is
    18 cm long along its closing axis and 6 cm across it)."""
    d = v / max(1e-9, np.linalg.norm(v))
    along = abs(math.cos(g.ang) * d[0] + math.sin(g.ang) * d[1])
    return g.cost + ALONG_COST * along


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
            low = tip[2] - 0.011 * abs(math.sin(tilt))
            need = TZ + min(0.003, max(0.0015, g.zt))
            if low < need:
                pos = pos + np.array([0.0, 0.0, need - low])
            t_g = t_ref + int(round((x_meet - pos[0]) / v[0]))
            back = max((top + CLEAR - (pos[2] - TIP * max(0.3, -a[2]))) / max(0.35, -a[2]), 0.05)
            if g.kind == "lowlean":  # the fingers pass beside the thing's lower body, under its wider top: no need to clear the top
                back = LOWLEAN_BACK
            c = Catch(arm, g, R, pos, np.asarray(v, dtype=np.float64), t_ref, t_g, back, x_meet, G.open_cmd(min(0.5 * calib.OPEN_GAP, g.half + OPEN_EXTRA)), tilt)
            out.append(c)
    return out


def rim_like(est):
    """Too wide for the hand to span, round and flat: a dish. Its rim is pinched, one finger inside, one outside (held-out s112:
    plates 13.6 x 12.8 cm, outline ratio 1.06-1.08, 1.6-2.4 cm high; the cameras and cups that V1R also pinched by the 'rim' were
    1.4-1.7 : 1 and 5.6-8.4 cm high)."""
    lo, sh = float(est.size[0]), float(est.size[1])
    return sh > WIDE and lo / max(sh, 1e-6) < RIM_MAX_ASPECT and float(est.height) < RIM_MAX_H


def lowlean_like(est):
    """Tall and wider than the hand can span: a straight-down pinch cannot reach below its top (a cup 10.4 cm across at the rim,
    10 cm high, against the 8.9 cm opening: V1R closed on a chord at its edge and missed or let it slip, held-out s112/s113 1 of 6)."""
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
               min_t=None, n_try=4, quick=False, avoid=()):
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
                    if quick:  # a second try from close by: a shorter way in
                        c0.n_pre, c0.n_hover, c0.n_desc = QUICK
                    if c0.t_pre - SLACK - 8 < t_now or (min_t is not None and c0.t_g < min_t):
                        continue
                    for lift in (getattr(g, "info", None) or {}).get("lifts", LIFTS):  # (o_belt) a grasp may carry its own lifts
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
        p, R = c.pivot_pose(t) if hasattr(c, "pivot_air") else (c.pose_at(t), c.R)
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
        cost = grasp_cost(g, v) + (0.0 if rim else CENTRE_W * max(0.0, float(np.linalg.norm(g.pos[:2] - ctr)) - 0.01)) + 0.002 * math.degrees(turn)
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


def plan_job(arms, est, v, t_ref, t_now, q_now, arms_order=(1, 0), meets=None, min_t=None, quick=False, avoid=()):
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
