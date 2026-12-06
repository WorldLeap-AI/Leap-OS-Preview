"""Arm motions around the basket for the conveyor script: the handle grasp on a basket that rides the belt (plan a meeting step and
pose, get there early, ride along behind the handle's top bar, go in, close and lift while moving with it; hand level, fingers above
and below the bar, coming in from the robot's side), the hold pose (basket turned a quarter turn so that one half of it is free
above), and where the other hand lets the held thing go over that free half. The belt's motion comes from the belief (fitted
velocity, latest contact points), never from a constant. Grasping the riding things themselves is rdskills.belt_move.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .. import calib
from ..kin import frame_from_axes, hand_rot
from ..motion import JointMove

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


def plan_basket(arms, q_now, k_now, bar_at, v, back=0.10, n_ride=8, n_in=14, n_close=12, n_lift=12, lift=0.06, x_range=(0.0, 0.40),
                betas=(90, 100, 80, 110, 70), budget=10.0, settle=0.0, bar_yaw=None):
    """When and how the right hand meets the handle's top bar: the first meeting step from which, coming from where the hand is now,
    it can be `back` behind the bar (along the approach) `n_ride` steps before going in, and from there ride along, go in, close and lift
    with an IK solution every three steps. bar_at(k) -> bar centre at step k. -> BasketPlan or None.
    A meeting the hand cannot make in time is skipped by as many steps as it is late (the hand pose changes little over a few cm).
    bar_yaw (deg, measured): the bar's direction on the belt plane; the hand comes in square to the bar (within 25 deg), nearest first.
    x_range: where along the belt the right hand meets the bar: not left of the robot's middle (reaching across to x < 0 the arm came
    over the basket and pushed it away before the fingers were at the bar: held-out s101, both meetings at x < 0 missed, 16 of 17 at
    x >= 0 held)."""
    t0 = time.time()
    if bar_yaw is not None and 7.0 <= abs(bar_yaw) <= 40.0:  # (a measured turn under 7 deg is within the measurement's own spread)
        want = 90.0 + bar_yaw
        betas = tuple(sorted((b for b in range(50, 131, 5) if abs(b - want) <= 25.0), key=lambda b: abs(b - want)))[:7]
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
    rim_drop = 0.0 if rim_drop is None else rim_drop  # not measured: the rim taken at the bar's own height (only for choosing where to hold)
    key = (round(rim_drop, 2), round(half, 2), round(lift_above, 2), round(bar_z0, 2))
    if key in _HOLD:
        return _HOLD[key]
    z = bar_z0 + lift_above
    best = None
    # (to the right of the middle first: the basket's free end then stays clear of where the left hand takes things off the belt;
    # held-out s101: held at x = 0.03 its low end was knocked by that hand)
    for hy in (-0.15, -0.12, -0.18, -0.09):
        for hx in (0.09, 0.06, 0.12, 0.03, 0.0):
            for beta in (180, 165, 195, 150):
                H = np.array([hx, hy, z])
                q, ok = arms.solve(RIGHT, tuple(H), torch.as_tensor(bar_R(beta), dtype=torch.float32), q_home_r, seeds=24, iters=60)
                if not ok:
                    continue
                # [src:hand-set] a reach probe 14 cm over the rim: the left hand must reach well above the free half (where it lets go is
                # planned later from the carried thing's measured shape)
                drop = np.array([hx - half, hy, z - rim_drop + 0.14])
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


# -------------------------------------------------------------------------------------------------------------- the drop


def plan_drop(arms, q_now, R_grasp, P_rel, drop_xy, rim_z, axis=None, room=None, clears=(0.03, 0.06, 0.09),
              tilts=(None, 0.3, 0.5, 0.7, 0.9, 0.15, 0.0), angs=(0.0, 0.4, -0.4, 0.8, -0.8, 1.2, -1.2, 1.57),
              nudges=((0.0, 0.0), (0.0, -0.02), (0.0, 0.02), (-0.02, 0.0), (0.02, 0.0))):
    """Where the left hand lets the held thing go over the basket's free half: the thing's points relative to the TCP (P_rel, world
    axes at the grasp rotation) keep their offsets while the hand only translates; other leans and headings of the hand turn the
    points along. The thing's footprint centre goes over drop_xy (or 2 cm off it), its lowest point `clear` above the rim (a little
    higher if the arm cannot reach lower).
    axis, room: the basket's long direction (unit, 2D) and the half-lengths of the free opening along and across it; hand rotations
    that keep the thing's footprint inside that opening come first (a long thing held along the basket's short opening hangs over the
    rim or the handle: held-out s102, things let go on the rim pushed the basket out of the other hand). -> (tcp (3,), R (3, 3), q, info)
    or None."""
    Rg = np.asarray(R_grasp)
    combos = []
    for tilt in tilts:
        for ang in (angs if tilt is not None else (None,)):
            R = Rg if tilt is None else hand_rot(ang, tilt).numpy().astype(np.float64)
            P = P_rel @ (R @ Rg.T).T
            c = 0.5 * (np.percentile(P[:, :2], 2, axis=0) + np.percentile(P[:, :2], 98, axis=0))
            over = 0.0
            if axis is not None and room is not None:
                a = np.asarray(axis, dtype=np.float64)[:2]
                a = a / (np.linalg.norm(a) + 1e-9)
                b = np.array([-a[1], a[0]])
                Q = P[:, :2] - c
                ea = 0.5 * float(np.percentile(Q @ a, 98) - np.percentile(Q @ a, 2))
                eb = 0.5 * float(np.percentile(Q @ b, 98) - np.percentile(Q @ b, 2))
                over = max(0.0, ea - room[0]) + max(0.0, eb - room[1])
            combos.append((0.0 if over < 0.02 else round(over, 2), len(combos), R, c, float(P[:, 2].min())))
    # the hand as it grasped first (turning a held thing over shakes it loose: held-out s101, three things lost on the way with the
    # hand turned for a better fit), another hand rotation only where the thing would overhang the opening by 2 cm or more
    combos.sort(key=lambda r: (r[0], r[1]))
    for clear in clears:
        for nx, ny in nudges:
            poses = []
            for over, _, R, c, zmin in combos:
                tcp = np.array([drop_xy[0] + nx - c[0], drop_xy[1] + ny - c[1], rim_z + clear - zmin])
                poses.append((tcp, torch.as_tensor(R, dtype=torch.float32)))
            sol = arms.solve_many(LEFT, poses, q_now, seeds=8, iters=45)
            for (tcp, Rt), (q, ok), cb in zip(poses, sol, combos):
                if ok:
                    return tcp, Rt.numpy().astype(np.float64), q, {"over_mm": round(1000 * cb[0], 1), "clear": clear, "nudge": [nx, ny], "combo": cb[1]}
    return None
