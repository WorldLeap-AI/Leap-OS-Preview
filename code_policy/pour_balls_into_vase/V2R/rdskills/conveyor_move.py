"""Grasping things that ride on a conveyor: meeting time, an approach that rides along with the belt, closing and lifting while following.

  Follow(arms, arm, clock, pos_fn, R, grip_fn, k_end, q0, lead)
        a motion primitive: at every control step the hand is sent to pos_fn(k + lead) by IK on one branch (lead: steps the command runs
        ahead of the arm's lag; 1 step leaves ~0.5 mm between the commanded and the real TCP at the closing instant, 3 steps overshoot 8 mm).
  path_ok(arms, arm, pos_fn, R, q0, k0, k1)       the whole time-indexed path is followable (checked every few steps).
  plan_target(arms, q_now2, k_now, k_free, est, anchor0, anchor_at, v, ...) -> TargetPlan, target_fns(...)
        a loose thing on the belt: grasps from grasp.candidates / grasp.plan_pick searched at the meeting place (leaning 0-60 deg),
        the hand waits behind the meeting point, rides with the belt for a few steps, goes in along the approach, closes, and lifts while
        still riding. If the plan comes late, the meeting time jumps on by the steps lost (else the budget is spent on times already missed).
  plan_basket(...) -> BasketPlan, basket_fns(...), choose_hold, ready_pose, plan_drop
        the same for a thin horizontal bar (a basket's handle): reach in under it while riding along, close, lift; and where to hold a
        basket so that the other hand can drop things into it.
Lessons from the held-out runs: closing across the belt is steadier than closing along it (the arm's lag then becomes a finger hitting
the thing); reaching beyond x = -0.42 the left hand ends 2.5-4 cm above its command although the IK has a solution.
Evidence: CPU planning check 23/24 (four shapes x 3 lateral places x 2 headings); held-out simulation: the bar grasp while riding 17/20;
loose things are missed about half the time, for reasons of shape estimate and grasp choice, not of the following.

Merged 2026-11-11 from acct2-pick_from_conveyor_by_image (_pick_from_conveyor_by_image_move.py, the whole file; identical to its frozen V2R). It was the first of the
two conveyor ports to validate this on held-out layouts, so its names stand; the other port's variants are merged next to it later.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import calib
from . import grasp as G
from .kin import frame_from_axes, hand_rot
from .motion import JointMove

LEFT, RIGHT = 0, 1
TIP = calib.TIP


def est_steps(q0, q1, v=0.13, acc=JointMove.ACC):
    d = float((torch.as_tensor(q1) - torch.as_tensor(q0)).abs().max())
    return int(math.ceil(d / v + v / acc)) + 4


def bar_R(beta_deg, down=False):
    """Hand level, approach at azimuth beta (deg), closing axis vertical: the pads lie flat on the top and bottom of a bar that runs
    across the approach (the bar's flat faces between flat pads: the basket cannot roll in the hand)."""
    b = math.radians(beta_deg)
    R = frame_from_axes((math.cos(b), math.sin(b), 0.0), (0.0, 0.0, -1.0 if down else 1.0))
    return R.numpy().astype(np.float64)


class Follow:
    """The TCP follows pos_fn(k) (k = control step) with rotation R; IK from the previous solution every step (one branch); the
    gripper command is grip_fn(k); done at step k_end. The arm trails its joint targets: the target is taken `lead` steps ahead along
    pos_fn (held-out s101: with 3 steps ahead the hand ran 8 mm ahead of the bar along the belt, i.e. it trails by about one step)."""

    def __init__(self, arms, arm, clock, pos_fn, R, grip_fn, k_end, q0, lead=1, what="follow"):
        self.arms, self.arm, self.clock, self.pos_fn, self.grip_fn, self.k_end, self.what = arms, arm, clock, pos_fn, grip_fn, k_end, what
        self.R = torch.as_tensor(np.asarray(R), dtype=torch.float32)
        self.q = torch.as_tensor(q0, dtype=torch.float32).clone()
        self.lead = lead
        self.misses = 0

    def step(self, q, grip):
        k = self.clock()
        p = np.asarray(self.pos_fn(min(k + self.lead, self.k_end + self.lead)), dtype=np.float64)
        qn, ok = self.arms.follow(self.arm, tuple(float(x) for x in p), self.R, self.q, iters=25)
        if not ok:
            qn, ok = self.arms.follow(self.arm, tuple(float(x) for x in p), self.R, self.q, iters=80)
        if ok and float((qn - self.q).abs().max()) < 0.25:
            self.q = qn
        else:
            self.misses += 1
        return self.q, float(self.grip_fn(k)), k >= self.k_end

    @property
    def goal_q(self):
        return self.q


def path_ok(arms, arm, pos_fn, R, q0, k0, k1, every=2, max_jump=0.2):
    """Every `every` steps from k0 to k1 the pose pos_fn(k) has an IK solution on the branch of q0."""
    Rt = torch.as_tensor(np.asarray(R), dtype=torch.float32)
    q = torch.as_tensor(q0, dtype=torch.float32)
    for k in list(range(k0, k1, every)) + [k1]:
        qn, ok = arms.follow(arm, tuple(float(x) for x in pos_fn(k)), Rt, q, iters=40)
        if not ok or float((qn - q).abs().max()) > max_jump:
            return False
        q = qn
    return True


# -------------------------------------------------------------------------------------------------------------- the basket


class BasketPlan:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def plan_basket(arms, q_now, k_now, bar_at, v, back=0.10, n_ride=8, n_in=14, n_close=12, n_lift=12, lift=0.06, x_range=(-0.08, 0.40),
                betas=(90, 100, 80, 110, 70), budget=10.0, settle=0.0):
    """When and how the right hand meets the handle's top bar: the first meeting step from which, coming from where the hand is now,
    it can be `back` behind the bar (along the approach) `n_ride` steps before going in, and from there ride along, go in, close and lift
    with an IK solution every three steps. bar_at(k) -> bar centre at step k. -> BasketPlan or None.
    A meeting the hand cannot make in time is skipped by as many steps as it is late (the hand pose changes little over a few cm)."""
    t0 = time.time()
    k_meet = k_now + n_in + n_ride + 6
    while k_meet < k_now + 400 and time.time() - t0 < budget:
        p = bar_at(k_meet)
        if p is None:
            return None
        if p[0] < x_range[0]:
            k_meet += 3
            continue
        if p[0] > x_range[1]:
            break
        k_in, k_close = k_meet - n_in, k_meet + n_close
        k_ride, k_lift = k_in - n_ride, k_close + n_lift
        min_late = None
        for beta in betas:
            R = bar_R(beta)
            Rt = torch.as_tensor(R, dtype=torch.float32)
            q_ride, ok = arms.solve(RIGHT, tuple(bar_at(k_ride) - R[:, 0] * back), Rt, q_now, seeds=10, iters=40)
            if not ok:
                continue
            late = k_now + est_steps(q_now, q_ride) - k_ride
            if late > 0:
                min_late = late if min_late is None else min(min_late, late)
                continue
            fns = basket_fns(bar_at, R, k_in, k_meet, k_close, k_lift, back, lift, v, settle=settle)
            if not path_ok(arms, RIGHT, fns["path"], R, q_ride, k_ride, k_lift + 3, every=3):
                continue
            return BasketPlan(R=R, beta=beta, q_ride=q_ride, k_ride=k_ride, k_in=k_in, k_meet=k_meet, k_close=k_close, k_lift=k_lift,
                              back=back, lift=lift, fns=fns, x_meet=float(p[0]))
        k_meet += max(3, min_late + 1) if min_late is not None else 6
    return None


def ready_pose(arms, q_now, z, y=-0.20, xs=(0.15, 0.22, 0.08), beta=90):
    """Where the right hand waits for the basket: level, closing axis vertical (the handle grasp's hand), in front of the robot at
    height z (the caller passes the coarse estimate of the handle's height, so that the wrist camera looks at it level); the joint move
    from there to any meeting is short."""
    R = torch.as_tensor(bar_R(beta), dtype=torch.float32)
    for x in xs:
        q, ok = arms.solve(RIGHT, (x, y, z), R, q_now, seeds=24, iters=60)
        if ok:
            return q
    return None


def basket_fns(bar_at, R, k_in, k_meet, k_close, k_lift, back, lift, v, settle=0.0, n_settle=3):
    """TCP paths: ride (back from the bar, moving with it), in (to the bar along the approach), close (on the bar), lift (up while
    still drifting with the belt, slowing down)."""
    d = np.asarray(R)[:, 0]
    vv = np.array([v[0], v[1], 0.0]) if v is not None else np.zeros(3)
    held = {}

    def ride(k):
        return bar_at(k) - d * back

    def go_in(k):
        s = min(1.0, max(0.0, (k_meet - k) / max(1, k_meet - k_in)))
        return bar_at(k) - d * back * s

    def close(k):
        # past the rim: down by `settle` over n_settle steps, onto the bar's middle, before the fingers close (closing from above the
        # middle the lower finger would have to lift the whole basket, which the gripper cannot: the bar then only hangs on that finger
        # and the basket swings about it; held-out s101/s102: tilted 15-74 deg in the hand, things dropped out)
        s_ = min(1.0, max(0.0, (k - k_meet) / max(1, n_settle)))
        return bar_at(min(k, k_close)) - np.array([0.0, 0.0, settle * s_])

    def up(k):
        if "p" not in held:
            held["p"] = close(k_close)
        s = min(1.0, max(0.0, (k - k_close) / max(1, k_lift - k_close)))
        n = max(0, k - k_close)
        return held["p"] + vv * n * (1.0 - 0.5 * s) + np.array([0.0, 0.0, lift * s])

    def path(k):
        if k <= k_in:
            return ride(k)
        if k <= k_meet:
            return go_in(k)
        if k <= k_close:
            return close(k)
        return up(k)

    return {"ride": ride, "in": go_in, "close": close, "up": up, "path": path}


_HOLD = {}


def choose_hold(arms, q_home_r, q_home_l, rim_drop, half, lift_above, bar_z0):
    """Where the right hand holds the basket: turned a quarter turn (the hand comes from +x, the free half towards -x), high enough that
    the floor is `lift_above` over the belt height it started at, in front of the robot; and the left hand must reach over the free
    half. -> (H (3,), beta, q_hold) or None. Cached per (rounded) request."""
    rim_drop = 0.06 if rim_drop is None else rim_drop  # not measured: only for choosing where to hold (a handle stands above its rim)
    key = (round(rim_drop, 2), round(half, 2), round(lift_above, 2), round(bar_z0, 2))
    if key in _HOLD:
        return _HOLD[key]
    z = bar_z0 + lift_above
    best = None
    for hy in (-0.15, -0.12, -0.18, -0.09):
        for hx in (0.03, 0.06, 0.0, 0.09):
            for beta in (180, 165, 195, 150):
                H = np.array([hx, hy, z])
                q, ok = arms.solve(RIGHT, tuple(H), torch.as_tensor(bar_R(beta), dtype=torch.float32), q_home_r, seeds=24, iters=60)
                if not ok:
                    continue
                drop = np.array([hx - half, hy, z - rim_drop + 0.14])  # a held thing ~10 cm under the hand, 3-4 cm over the rim
                okl = False
                for ang in (0.0, 0.5, -0.5, 1.0):
                    for tilt in (0.6, 0.8, 0.4, 1.0, 0.2):
                        _, okl = arms.solve(LEFT, tuple(drop), hand_rot(ang, tilt), q_home_l, seeds=12, iters=50)
                        if okl:
                            break
                    if okl:
                        break
                if okl:
                    best = (H, beta, q)
                    break
            if best:
                break
        if best:
            break
    _HOLD[key] = best
    return best


# -------------------------------------------------------------------------------------------------------------- the target


class TargetPlan:
    def __init__(self, **kw):
        self.__dict__.update(kw)


TARGET_TILTS = tuple(math.radians(t) for t in (0, 30, 45, 60, 15))
ALONG_COST = 0.25


def target_candidates(est, n=6):
    """Grasp candidates for a target estimate (grasp.candidates on its shape), top grasps first; computed once per estimate."""
    c = G.candidates(est, n=n)
    return [g for g in c if not g.side][: 2 * n] or c[: 2 * n]


def plan_target(arms, q_now2, k_now, k_free, est, anchor0, anchor_at, v, back=0.07, n_ride=6, n_down=16, n_close=11, n_lift=10, lift=0.06,
                x_range=(-0.40, -0.12), budget=10.0, n_cands=5, k_lead=40, cands=None):
    """When and how the left hand meets the target: est is its shape (hull points) when its contact point was anchor0; anchor_at(k) the
    contact point predicted for step k. Tries meeting steps from the earliest the hand can be there (and not before k_free), grasp
    candidates from the perceived shape (grasp.candidates) moved to the meeting place, hand leans and flips (grasp.plan_pick), and
    checks the whole ride / down / close / lift path. -> TargetPlan or None.
    x_range: where along the belt the left hand meets things. Further left than -0.40 the arm is at full stretch and stayed 2.5-4 cm
    above the commanded grasp (held-out s101 / s102) although the IK solved."""
    t0 = time.time()
    cands0 = [G.Grasp(g.pos.copy(), g.ang, g.half, g.cw, g.cost, g.zt, g.side, g.kind, g.tilts, dict(g.info), g.tilt_pref, g.roll)
              for g in (cands if cands is not None else target_candidates(est))]
    if not cands0:
        return None, "no grasp candidates"
    head = math.atan2(v[1], v[0]) if v is not None and np.linalg.norm(v) > 1e-4 else 0.0
    for g in cands0:
        g.tilts = TARGET_TILTS  # leans about the closing axis; the hand's half-turn flip gives the other sign
        # fingers closing along the belt's motion turn any lag of the hand into a finger running into the thing (held-out s101: a toy
        # car pushed out of the closing hand); across the motion the thing only slides a little between the pads
        g.cost += ALONG_COST * abs(math.cos(g.ang - head))
    why = "no meeting place"
    k_meet = max(k_now + k_lead, k_free + 14)  # the hand needs ~20 steps to get anywhere, plus the ride and the way down
    n_tried = 0
    while k_meet < k_now + 420:
        if time.time() - t0 > budget:
            why = f"out of planning time ({n_tried} meetings tried; last: {why})"
            break
        a = anchor_at(k_meet)
        shift = np.array([a[0] - anchor0[0], a[1] - anchor0[1], 0.0])
        cx = est.centre[0] + shift[0]
        if cx < x_range[0]:
            k_meet += 2
            continue
        if cx > x_range[1]:
            break
        n_tried += 1
        cands = []
        for g in cands0:
            g2 = G.Grasp(g.pos + shift, g.ang, g.half, g.cw, g.cost, g.zt, g.side, g.kind, g.tilts, dict(g.info), g.tilt_pref, g.roll)
            cands.append(g2)
        plan = G.plan_pick(arms, cands, q_now2, arms_order=(LEFT,), pre_d=back, lift=lift, compare_arms=False, n_cands=n_cands)
        if plan is None:
            why = f"no reachable grasp at x {cx:.2f}"
            k_meet += 6
            continue
        R = plan.R.numpy().astype(np.float64)
        rel = plan.pos - np.array([a[0], a[1], 0.0])  # the grasp TCP relative to the contact point (z absolute)
        k_down, k_close = k_meet - n_down, k_meet + n_close
        k_ride, k_lift = k_down - n_ride, k_close + n_lift
        fns = target_fns(anchor_at, rel, R, k_down, k_meet, k_close, k_lift, back, lift, v)
        q_ride, ok = arms.solve(LEFT, tuple(fns["path"](k_ride)), plan.R, plan.q_pre, seeds=12, iters=50)
        if not ok:
            why = "ride pose unreachable"
            k_meet += 4
            continue
        late = k_now + est_steps(q_now2[LEFT], q_ride) - k_ride
        if late > 0:  # this hand pose needs `late` more steps: a later meeting (the pose changes little over a few cm of belt)
            why = f"too late by {late} steps"
            k_meet += max(4, late + 2)
            continue
        if not path_ok(arms, LEFT, fns["path"], R, q_ride, k_ride, k_lift + 3, every=3):
            why = "path breaks"
            k_meet += 4
            continue
        return TargetPlan(R=R, plan=plan, q_ride=q_ride, k_ride=k_ride, k_down=k_down, k_meet=k_meet, k_close=k_close, k_lift=k_lift, rel=rel,
                          fns=fns, gap_cmd=G.open_cmd(plan.g.half), x_meet=float(cx), back=back, lift=lift, shift=shift), "ok"
    return None, why


def target_fns(anchor_at, rel, R, k_down, k_meet, k_close, k_lift, back, lift, v):
    d = np.asarray(R)[:, 0]
    vv = np.array([v[0], v[1], 0.0]) if v is not None else np.zeros(3)
    held = {}

    def tcp(k):
        a = anchor_at(k)
        return np.array([a[0] + rel[0], a[1] + rel[1], rel[2]])

    def down(k):
        s = min(1.0, max(0.0, (k_meet - k) / max(1, k_meet - k_down)))
        return tcp(k) - d * back * s

    def close(k):
        return tcp(min(k, k_close))

    def up(k):
        if "p" not in held:
            held["p"] = tcp(k_close)
        s = min(1.0, max(0.0, (k - k_close) / max(1, k_lift - k_close)))
        n = max(0, k - k_close)
        return held["p"] + vv * n * (1.0 - 0.5 * s) + np.array([0.0, 0.0, lift * s])

    def path(k):
        if k <= k_down:
            return tcp(k) - d * back
        if k <= k_meet:
            return down(k)
        if k <= k_close:
            return close(k)
        return up(k)

    return {"tcp": tcp, "down": down, "close": close, "up": up, "path": path, "freeze": held}


def plan_drop(arms, q_now, R_grasp, P_rel, drop_xy, rim_z, clears=(0.03, 0.06, 0.09), tilts=(None, 0.3, 0.5, 0.7, 0.9, 0.15, 0.0),
              angs=(0.0, 0.4, -0.4, 0.8, -0.8, 1.2, -1.2, 1.57), nudges=((0.0, 0.0), (0.0, -0.03), (-0.03, 0.0), (0.03, 0.0), (0.0, 0.03))):
    """Where the left hand lets the held thing go over the basket's free half: the thing's points relative to the TCP (P_rel, world
    axes at the grasp rotation) keep their offsets while the hand only translates; if the grasp rotation cannot reach, other leans and
    headings are tried with the points turned along. The thing's footprint centre goes over drop_xy (or a few cm off it), its lowest
    point `clear` above the rim (a little higher if the arm cannot reach lower). -> (tcp (3,), R (3, 3), q) or None."""
    Rg = np.asarray(R_grasp)
    combos = []
    for tilt in tilts:
        for ang in (angs if tilt is not None else (None,)):
            R = Rg if tilt is None else hand_rot(ang, tilt).numpy().astype(np.float64)
            P = P_rel @ (R @ Rg.T).T
            combos.append((R, P[:, :2].mean(0), float(P[:, 2].min())))
    for clear in clears:
        for nx, ny in nudges:
            poses = []
            for R, c, zmin in combos:
                tcp = np.array([drop_xy[0] + nx - c[0], drop_xy[1] + ny - c[1], rim_z + clear - zmin])
                poses.append((tcp, torch.as_tensor(R, dtype=torch.float32)))
            sol = arms.solve_many(LEFT, poses, q_now, seeds=8, iters=45)
            for (tcp, Rt), (q, ok) in zip(poses, sol):
                if ok:
                    return tcp, Rt.numpy().astype(np.float64), q
    return None
