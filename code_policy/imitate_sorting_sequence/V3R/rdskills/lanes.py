"""One-arm skills for two hands working at once, kept apart by declared lanes.

Every generator here commands only the arm it is given, so two of them can run side by side under ctx.parallel. `Lanes` keeps the two
hands' work areas apart: before a hand goes down to the table it declares the stretch of table it will sweep (hand now -> object ->
destination) and starts only when that stays clear of the other hand's declared stretch.
Inputs: images, joints, calibration. No meshes, no layout facts.

  Lanes, poly_dist                 the declared stretches (xy polylines) and when two of them are compatible
  wait_lane(ctx, arm, lanes, pts)  hold (stepping aside if this hand blocks the other) until the stretch can be declared. -> bool
  step_aside, leads_away, hand_xy, hand_pts
  other_arm_mask, wrist_img, look  a close wrist look at a thing with one arm only, the other arm masked out of the image
  reachable(arms, arm, xy)         a quick feasibility test for a hand pointing down
  carry(ctx, held, target_xy, ...) skills.transport whose legs give up 10 steps after their path ends (lowering into a container stalls
                                   when the thing or a finger rests on a wall)
Other ways to keep two arms apart: jobs.py (ordered effects), zones.py (a frontier along a row), skills.claim (named station locks).

Merged 2026-11-11 from acct2-classify_objects_by_language's `_classify_objects_by_language_arm.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: frozen V1R, held-out s101 layouts 0-19:
10/20 (score 63.5); the lanes ran in every one of them.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from . import calib, objects as O, skills as S
from .hull import View
from .motion import safe_joint_move
from . import kinds as P

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES


# ---------------------------------------------------------------------------------------------------------------- lanes


def _seg_dist(a, b, c, d):
    """Smallest distance between the 2D segments ab and cd."""
    def pt_seg(p, s0, s1):
        v = s1 - s0
        L = float(v @ v)
        t = 0.0 if L < 1e-12 else min(1.0, max(0.0, float((p - s0) @ v) / L))
        return float(np.linalg.norm(p - (s0 + t * v)))
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    if (cross(a, b, c) * cross(a, b, d) < 0) and (cross(c, d, a) * cross(c, d, b) < 0):
        return 0.0
    return min(pt_seg(a, c, d), pt_seg(b, c, d), pt_seg(c, a, b), pt_seg(d, a, b))


def poly_dist(p, q):
    p, q = [np.asarray(x, dtype=np.float64).reshape(-1, 2) for x in (p, q)]
    if len(p) == 1:
        p = np.repeat(p, 2, 0)
    if len(q) == 1:
        q = np.repeat(q, 2, 0)
    return min(_seg_dist(p[i], p[i + 1], q[j], q[j + 1]) for i in range(len(p) - 1) for j in range(len(q) - 1))


class Lanes:
    """Declared work stretches of the two hands (xy polylines). Two stretches are compatible when the left hand's lies left of the right
    hand's by `gap` in x (the arms then never cross: each arm's links stay between its base and its hand), or when they are `dist` apart
    everywhere and the left one still lies left of the right one. Checking and declaring happen in one control step of one arm (the
    two arms' scripts advance one after the other), so the two never both take the same place. A hand out of the way (retreated, high)
    declares nothing. An arm that has waited longer gets the next turn where both want conflicting stretches."""

    def __init__(self, gap=0.18, dist=0.20, side=0.04):
        self.gap, self.dist, self.side = gap, dist, side
        self.lane = {0: None, 1: None}
        self.want = {0: None, 1: None}
        self.since = {0: None, 1: None}

    def fits(self, arm, poly, other):
        if other is None:
            return True
        L, R = (poly, other) if arm == 0 else (other, poly)
        L, R = np.asarray(L).reshape(-1, 2), np.asarray(R).reshape(-1, 2)
        sep = float(R[:, 0].min() - L[:, 0].max())
        if sep >= self.gap:
            return True
        return sep >= self.side and poly_dist(L, R) >= self.dist

    def take(self, arm, poly, t, priority=False):
        """Declare `poly` for `arm` if it fits the other's declared stretch (and, if the other is waiting longer for a stretch that
        conflicts with this one, only after it; a hand holding something has priority: it cannot step aside). -> bool."""
        o = 1 - arm
        if self.want[arm] is None:
            self.since[arm] = t - (10 ** 6 if priority else 0)
        self.want[arm] = poly
        if not self.fits(arm, poly, self.lane[o]):
            return False
        if (not priority and self.want[o] is not None and self.since[o] is not None and self.since[o] < self.since[arm]
                and not self.fits(arm, poly, self.want[o])):
            return False
        self.lane[arm] = poly
        self.want[arm], self.since[arm] = None, None
        return True

    def set(self, arm, poly):
        self.lane[arm] = poly

    def drop(self, arm):
        self.lane[arm] = None

    def blocks(self, arm, xy):
        """Whether the hand of `arm` standing at xy is in the way of what the other arm waits for or holds."""
        o = 1 - arm
        return any(p is not None and not self.fits(arm, [xy], p) for p in (self.want[o], self.lane[o]))


def hand_xy(ctx, arm):
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64)[:2]


HIGH_Z = TZ + 0.28  # a hand this high is above everything the other hand does at the table


def hand_pts(ctx, arm):
    """The hand's present place for a lane: nothing when it is high above the table (it comes down inside its own stretch)."""
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    return [] if p[2] > HIGH_Z else [p[:2]]


def leads_away(ctx, arm, pts, slack=0.02):
    """Whether the stretch pts lies on this arm's side of its hand (the hand moves away from the other arm to get there)."""
    h = hand_pts(ctx, arm)
    if not h:
        return True
    xs = [float(p[0]) for p in pts]
    return h[0][0] >= max(xs) - slack if arm == 0 else h[0][0] <= min(xs) + slack


def wait_lane(ctx, arm, lanes, pts, max_steps=400, holding=False):
    """Hold (stepping out of the way if this hand blocks the other) until the stretch hand-now -> pts can be declared (the hand's
    present place is left out when the stretch leads away from the other arm). -> bool."""
    retreated = False
    t0 = ctx.t
    pts = [np.asarray(p, dtype=np.float64)[:2] for p in pts]
    hp = hand_pts(ctx, arm)  # while it waits this hand only stands where it is (a stretch left declared would block the other)
    if holding:
        hp = [hand_xy(ctx, arm)]
    if hp:
        lanes.set(arm, hp)
    else:
        lanes.drop(arm)
    for k in range(max_steps):
        here = [hand_xy(ctx, arm)] if holding else hand_pts(ctx, arm)
        if lanes.take(arm, (pts if (not holding and leads_away(ctx, arm, pts)) else here + pts), ctx.t, priority=holding):
            if ctx.t - t0 > 2:
                ctx.note("waited", arm, ctx.t - t0, "holding" if holding else "")
            return True
        if not holding and not retreated and hand_pts(ctx, arm) and lanes.blocks(arm, hand_xy(ctx, arm)):
            yield from step_aside(ctx, arm, lanes)
            retreated = True
            continue
        yield
    lanes.want[arm], lanes.since[arm] = None, None
    return False


def step_aside(ctx, arm, lanes, v=0.18):
    """Back to the observation pose (hand high, on its own side): out of the other hand's way. The hand is empty: a quick move."""
    from .motion import JointMove

    lanes.set(arm, [hand_xy(ctx, arm)])
    ctx.note("step aside", arm)
    yield from ctx.run({arm: JointMove(ctx.shell.q_wide[arm], 1.0, v=v, tol=0.03, cap=50, what="retreat")}, "retreat")
    lanes.drop(arm)


# ---------------------------------------------------------------------------------------------------------------- images


def other_arm_mask(ctx, cam, arm, grow=1.3):
    """Pixels of `cam` that the OTHER arm's body covers (robot model at the present joints)."""
    o = 1 - arm
    m = np.zeros((cam.H, cam.W), np.uint8)
    Pb, rad = ctx.arms.body(o, ctx.q[o])
    Pb, rad = Pb[0].cpu().numpy(), rad.cpu().numpy()
    chain = np.concatenate((np.asarray(calib.ARM_BASE_POS[o], dtype=np.float64)[None], ctx.arms.joint_points(o, ctx.q[o]).cpu().numpy()))
    u, v, d = cam.project(chain)
    for k in range(len(chain) - 1):
        if d[k] > 0.05 and d[k + 1] > 0.05:
            r = 0.045 * cam.K[0] / max(0.5 * (d[k] + d[k + 1]), 0.05) * grow
            cv2.line(m, (int(np.clip(u[k], -1e4, 1e4)), int(np.clip(v[k], -1e4, 1e4))), (int(np.clip(u[k + 1], -1e4, 1e4)), int(np.clip(v[k + 1], -1e4, 1e4))), 1, max(1, int(2 * r)))
    u, v, d = cam.project(Pb)
    for k in range(len(Pb)):
        if d[k] > 0.05:
            cv2.circle(m, (int(np.clip(u[k], -1e4, 1e4)), int(np.clip(v[k], -1e4, 1e4))), max(1, int(rad[k] * cam.K[0] / d[k] * grow) + 2), 1, -1)
    return m.astype(bool)


def wrist_img(ctx, arm, max_area=150000):
    cam = ctx.wrist_cam(arm)
    excl = S.wrist_self_mask(ctx, arm) | other_arm_mask(ctx, cam, arm)
    return P.Img(WR[arm], cam, ctx.rgb(WR[arm]).copy(), excl, max_area)


# ---------------------------------------------------------------------------------------------------------------- look


def _hull(views, guess_height=0.05):
    return O.from_views(views, res=0.0025, zmax=0.2, guess_height=guess_height)


def look(ctx, arm, est, kinds, base_views=(), kinds_order=("top",), obstacles=None, v=0.14):
    """Close wrist look(s) at the thing whose present estimate is `est`, with `arm` only. Each look's mask is found through the projection
    of the estimate; the new views are carved together with `base_views` (earlier views of the thing where it has not moved since).
    If that hull is empty (the thing moved), the hull of the new views alone is used; with only one new view a second, low look is
    added. -> (Estimate or None, (K,) kind scores of the new views, info)."""
    new, ks, info = [], np.zeros(len(kinds)), {"looks": []}
    order = list(kinds_order)
    k = 0
    while k < len(order):
        kind = order[k]
        k += 1
        target = np.array([est.centre[0], est.centre[1], TZ + min(0.05, 0.5 * max(est.height, 0.01))])
        plan = None
        if kind == "top":
            plan = ctx.rig.plan_top_look(arm, target, ctx.q[arm], obstacles=obstacles)
        else:
            plan = ctx.rig.plan_look(arm, target, ctx.q[arm], obstacles=obstacles)
        if plan is None:
            info["looks"].append({"kind": kind, "plan": None})
            continue
        yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], float(ctx.tg[arm]), via=ctx.shell.q_wide[arm], v=v, tol=0.015, cap=45,
                                                 what=f"look_{kind}", obstacles=obstacles)}, f"look_{kind}")
        yield from ctx.steps(2)
        img = wrist_img(ctx, arm)
        region_pts = est.points
        mask, sc, li = yield from ctx.call(P.kind_scores_in, img, region_pts, kinds)
        others = li.pop("others", [])
        li.update(kind=kind, arm=arm, scores=[round(float(x), 3) for x in sc])
        info["looks"].append(li)
        view = None
        if mask is not None:
            unk = O.occluders(img.cam, others, mask, img.exclude)
            view = View(img.cam, mask, unk, dilate=2, name=f"look_{kind}", unknown_near=0.07, truncated=P._truncated(mask))
            new.append(view)
            ks = ks + sc
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": img.rgb, "cam": img.cam, "view": view, "kind": kind, "arm": arm})
        if k == len(order) and not base_views and len(new) == 1 and len(order) < 3:
            order.append("top" if "low" in order else "low")  # one wrist view alone bounds nothing in depth
    if not new:
        return None, ks, info
    est2 = None
    if base_views:
        est2 = yield from ctx.call(_hull, list(base_views) + new, est.height)
        if est2 is not None and (not est2.ok or np.hypot(est2.centre[0] - est.centre[0], est2.centre[1] - est.centre[1]) > 0.04):
            info["base_rejected"] = True
            est2 = None
    if est2 is None and (len(new) >= 2 or not base_views):
        est2 = yield from ctx.call(_hull, new, max(est.height, 0.02))
    if est2 is None and base_views:  # the thing moved and there is only one new view: a low look, then those two
        got = yield from look(ctx, arm, est, kinds, (), ("top",) if "low" in kinds_order else ("low",), obstacles, v)
        if got[0] is not None and len(new):
            est2 = yield from ctx.call(_hull, new + list(got[0].views), max(est.height, 0.02))
        ks = ks + got[1]
    if est2 is None or not est2.ok:
        return None, ks, info
    est2.views = list(base_views) + new
    info.update(source=est2.source, height=round(est2.height, 4), rect=[round(est2.centre[0], 4), round(est2.centre[1], 4), round(est2.size[0], 4),
                round(est2.size[1], 4), round(math.degrees(est2.yaw), 1)])
    if ctx.shell.hook:
        ctx.shell.hook("estimate", ctx, {"est": est2, "found": None})
    return est2, ks, info


# ---------------------------------------------------------------------------------------------------------------- reach


def reachable(arms, arm, xy, z=TZ + 0.03):
    """Whether `arm` reaches the table point xy with a hand pointing down (any heading, lean up to 45 deg): a quick feasibility test."""
    from .kin import hand_rot

    poses = [((float(xy[0]), float(xy[1]), z + calib.TIP), hand_rot(a, t)) for a in np.radians([0, 45, 90, 135]) for t in np.radians([0, 30, -30, 45, -45])]
    sol = arms.solve_many(arm, poses, torch.zeros(6))
    return sum(ok for _, ok in sol)


# ---------------------------------------------------------------------------------------------------------------- carry


def carry(ctx, held, target_xy, carry_bottom, release_bottom, ref_xy=None, v=0.012, v_down=0.008, lim=0.035, settle=2, rise=0.06, dyaw=0.0):
    """skills.transport with legs that give up 10 steps after their path ends instead of waiting up to 200 steps to settle (lowering
    into a container stalls when the thing or a finger rests on a wall: held-out col_h2a layout 3 lost 200 steps there).
    Watches the gripper reading on the way like skills.transport: out of the hand = slipped. -> 'placed', 'slipped' or 'slipped_low'
    (it left the hand while being lowered into the container)."""
    from .motion import Grip, JointMove, Line

    a, R, arms = held.arm, held.plan.R, ctx.arms
    thin = held.plan.g.cw <= 0.012
    had = float(ctx.grip[a]) >= (S.EMPTY_READ if thin else S.SLIP_READ)

    def slipped():
        return "slipped" if had and float(ctx.grip[a]) < (S.EMPTY_READ if thin else 0.5 * S.SLIP_READ) else None

    R1 = None
    if abs(dyaw) > 1e-4:
        c, s_ = math.cos(dyaw), math.sin(dyaw)
        Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        R1 = torch.tensor(Rz @ np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64), dtype=torch.float32)
    Rt = R if R1 is None else R1
    p0, _ = arms.fk(a, ctx.q[a])
    p0 = p0.numpy().astype(np.float64)
    over = S.tcp_for(held, target_xy, carry_bottom, ref_xy, dyaw=dyaw)
    up = np.array([p0[0], p0[1], max(p0[2], over[2])])
    over[2] = up[2]
    rel = S.tcp_for(held, target_xy, release_bottom, ref_xy, dyaw=dyaw)
    for name, pa, pb, vv, Ra, Rb in (("carry_up", p0, up, v, R, None), ("carry", up, over, v, R, R1), ("lower", over, rel, v_down, Rt, None)):
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        m = Line(arms, a, ctx.q[a], pa, pb, Ra, 0.0, v=vv, R1=Rb, lim=lim, eased=name == "carry", cap=0, what=name)
        if not m.ok:
            qf, _ = arms.solve(a, tuple(pb), Rt if name != "carry_up" else R, ctx.q[a], seeds=24, iters=60)
            m = JointMove(qf, 0.0, v=lim, tol=0.02, cap=60, what=name + "_joint")
        why = yield from ctx.run({a: m}, name, until=slipped)
        if why:
            ctx.note("carry: slipped during", name, round(float(ctx.grip[a]), 3))
            yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
            return "slipped_low" if name == "lower" else "slipped"
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(settle)
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, rise]), Rt, 1.0, 0.012, cap=0, what="rise")}, "rise")
    return "placed"
