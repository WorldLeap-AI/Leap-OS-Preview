"""One-arm skills for two hands working at once (helper module of classify_objects_by_language.py).

Every generator here commands only the arm it is given, so two of them can run side by side under ctx.parallel. `Lanes` keeps the two
hands' work areas apart: before a hand goes down to the table it declares the stretch of table it will sweep (hand now -> object ->
destination) and starts only when that stays clear of the other hand's declared stretch.
Inputs: images, joints, calibration. No meshes, no layout facts."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from .. import calib, objects as O, skills as S
from ..hull import View
from ..motion import safe_joint_move
from . import _classify_objects_by_language_percept as P
from . import _classify_objects_by_language_rl as K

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
    from ..motion import JointMove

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


def _hull(views, guess_height=P.ZMAX_THING):  # [src:hand-set] an unbounded top is cut at the search bound (not a size; height_seen 0)
    return O.from_views(views, res=0.0025, zmax=P.ZMAX_THING, guess_height=guess_height)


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
        try:
            mask, sc, li = yield from ctx.call(P.kind_scores_in, img, region_pts, kinds)
        except Exception as e:  # noqa: BLE001  (a worker error: this look gives nothing, the estimate stays as it was)
            ctx.note("look failed", repr(e)[:120])
            mask, sc, li = None, np.zeros(len(kinds)), {}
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
    from ..kin import hand_rot

    poses = [((float(xy[0]), float(xy[1]), z + calib.TIP), hand_rot(a, t)) for a in np.radians([0, 45, 90, 135]) for t in np.radians([0, 30, -30, 45, -45])]
    sol = arms.solve_many(arm, poses, torch.zeros(6))
    return sum(ok for _, ok in sol)


# ---------------------------------------------------------------------------------------------------------------- carry


def carry(ctx, held, target_xy, carry_bottom, release_bottom, ref_xy=None, v=0.012, v_down=0.008, lim=0.035, settle=2, rise=0.06, dyaw=0.0):
    """skills.transport with legs that give up 10 steps after their path ends instead of waiting up to 200 steps to settle (lowering
    into a container stalls when the thing or a finger rests on a wall: held-out col_h2a layout 3 lost 200 steps there).
    Watches the gripper reading on the way like skills.transport: out of the hand = slipped. -> 'placed', 'slipped' or 'slipped_low'
    (it left the hand while being lowered into the container).
    The constants of _classify_objects_by_language_rl apply: carry and lowering speed, a hand that already reads empty at the start,
    and how the hand lets go (how far it opens inside the container, how low, how fast)."""
    from ..motion import Grip, JointMove, Line

    a, R, arms = held.arm, held.plan.R, ctx.arms
    thin = is_thin(ctx, held)
    had = float(ctx.grip[a]) >= (S.EMPTY_READ if thin else S.SLIP_READ)
    if not had and K.par(ctx, "empty_check"):
        ctx.note("carry: nothing in the hand", round(float(ctx.grip[a]), 3))
        yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
        return "slipped"
    fast = float(K.par(ctx, "v_carry")) * (float(K.par(ctx, "v_wide")) if float(ctx.grip[a]) > K.WIDE_READ else 1.0)
    v, lim = v * fast, lim * fast
    v_down = v_down * float(K.par(ctx, "v_down"))
    release_bottom = release_bottom + float(K.par(ctx, "rel_dz"))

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
        # lowering ends once its path is run: the release does not need the last millimetres (it waited up to 10 steps to settle)
        m = Line(arms, a, ctx.q[a], pa, pb, Ra, 0.0, v=vv, R1=Rb, lim=lim, eased=name == "carry", cap=0, what=name,
                 settle_tol=0.03 if name == "lower" else 0.012)
        if not m.ok:
            qf, _ = arms.solve(a, tuple(pb), Rt if name != "carry_up" else R, ctx.q[a], seeds=24, iters=60)
            m = JointMove(qf, 0.0, v=lim, tol=0.02, cap=60, what=name + "_joint")
        why = yield from ctx.run({a: m}, name, until=slipped)
        if why:
            ctx.note("carry: slipped during", name, round(float(ctx.grip[a]), 3))
            yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
            return "slipped_low" if name == "lower" else "slipped"
    # let go: fully, or only a little wider than the hold while the hand is inside the container (an opening finger then neither
    # strikes a wall nor squeezes the thing against it); the next motion opens the hand the rest of the way
    cmd = 1.0
    more = float(K.par(ctx, "rel_open"))
    if more > 0.0:
        cmd = float(min(1.0, calib.open_cmd(0.5 * (calib.gap_of_reading(float(ctx.grip[a])) + more))))
    yield from ctx.run({a: Grip(None, cmd, min_t=3, cap=8, ramp=float(K.par(ctx, "rel_ramp")), what="let_go")}, "let_go")
    yield from ctx.steps(int(K.par(ctx, "rel_settle")))
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, rise]), Rt, cmd, 0.012, cap=0, what="rise")}, "rise")
    return "placed"


def clear_of(conts, shrink=0.01):
    """A filter for grasp.plan_pick: False for a top grasp whose open fingers would come down inside the footprint of one of `conts`
    (the measured footprints, shrunk by `shrink`: the head view over-sizes them by 1-4 cm). A finger on a rim stops the hand above
    the thing, and the fingers then close on nothing."""
    from .. import grasp as G

    conts = [c for c in conts if c is not None]

    def accept(g, R):
        if g.side or not conts:
            return True
        pts = G.finger_points(g)[::3]
        return not any(c.contains(p, margin=-shrink) for c in conts for p in pts)

    return accept


def is_thin(ctx, held):
    """Whether the hold is a thin one (a sheet, a strap, a wall between the pads): planned so, or read so when it was lifted."""
    return held.plan.g.cw <= 0.012 or (float(K.par(ctx, "thin_read")) < S.SLIP_READ and float(held.reading) < S.SLIP_READ)


def hand_empty(ctx, held):
    """Whether the gripper reading says that what `held` describes is no longer between the fingers."""
    return float(ctx.grip[held.arm]) < (S.EMPTY_READ if is_thin(ctx, held) else S.SLIP_READ)


def open_hand(ctx, arm):
    from ..motion import Grip

    yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")


# ---------------------------------------------------------------------------------------------------------------- pick


def _moved_plan(arms, plan, d):
    """The plan with its grasp point (and the pre-grasp and lift points) moved by d (m, env frame); None if the arm cannot follow."""
    out = {}
    for name, p, q0 in (("pos", plan.pos, plan.q), ("pre", plan.pre, plan.q_pre), ("lift", plan.lift, plan.q_lift)):
        p2 = np.asarray(p, dtype=np.float64) + d
        q2, ok = arms.follow(plan.arm, torch.tensor(p2, dtype=torch.float32), plan.R, q0, iters=60)
        if not ok or float((q2 - q0).abs().max()) > 0.5:
            return None
        out[name] = (p2, q2)
    (plan.pos, plan.q), (plan.pre, plan.q_pre), (plan.lift, plan.q_lift) = out["pos"], out["pre"], out["lift"]
    return plan


def pick(ctx, est, arm, lift=0.15, retries=1, cands=None, other_mask=None, obstacles=None, reach=None, v_move=0.13, v_down=0.012, v_end=0.005,
         v_lift=0.010, lim_empty=0.08, lim_held=0.05, pre_d=0.08, avoid=(), failed=None, accept=None):
    """skills.pick for one arm (the part this script uses: top or side grasp from the perceived shape, straight down, close, squeeze,
    straight up; the gripper reading falling to ~0 = missed or slipped: open, back up, another grasp), with the constants of
    _classify_objects_by_language_rl: where the fingers close relative to the planned grasp point, how fast they close, how the hand
    lifts. avoid: grasps [(position, heading)] not to plan again; failed: a list that receives the grasps that missed or slipped here;
    accept(grasp, hand rotation) -> bool: the planner's filter. -> skills.Held or None."""
    from ..motion import Grip, Hold, Line, line_or_move
    from .. import grasp as G

    arms = ctx.arms
    used, tries = list(avoid), 0
    while True:
        plan = yield from ctx.call(G.plan_pick, arms, cands, ctx.q.clone(), (arm,), tuple(used), lift=lift, cam=ctx.head, other_mask=other_mask, obstacles=obstacles,
                                   reach=reach, pre_d=pre_d, flips=(0.0, math.pi), tilt_cost=float(K.par(ctx, "tilt_cost")), accept=accept, pool="cpu")
        if plan is None:
            ctx.note("pick: no reachable grasp", len(cands), "candidates")
            return None
        a, g = plan.arm, plan.g
        used.append((g.pos.copy(), g.ang))
        tries += 1
        ctx.note("pick plan", plan.info)
        if not g.side:
            Rn = plan.R.numpy().astype(np.float64)
            d = Rn[:, 1] * float(K.par(ctx, "dy")) + Rn[:, 2] * float(K.par(ctx, "ds")) + np.array([0.0, 0.0, float(K.par(ctx, "dz"))])
            if float(np.linalg.norm(d)) > 1e-6:
                moved = yield from ctx.call(_moved_plan, arms, plan, d, pool="cpu")
                if moved is not None:
                    plan = moved
        oc = G.open_cmd(g.half)
        way = obstacles
        if g.side:
            own = est.points[:: max(1, len(est.points) // 400)]
            way = own if obstacles is None or not len(obstacles) else np.concatenate((np.asarray(obstacles, dtype=np.float64).reshape(-1, 3), own))
        if plan.q_hover is not None:
            yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], plan.q_hover, oc, via=ctx.shell.q_wide[a], v=v_move, tol=0.02, cap=70, what="to_hover", obstacles=way, obstacle_margin=0.01)},
                               "to_hover")
            yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.hover, plan.pre, plan.R, oc, plan.q_pre, v=v_down, lim=lim_empty, cap=30, what="hover_down")}, "hover_down")
        else:
            yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], plan.q_pre, oc, via=ctx.shell.q_wide[a], v=v_move, tol=0.02, cap=70, what="to_pre", obstacles=way, obstacle_margin=0.01)},
                               "to_pre")
        yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pre, plan.pos, plan.R, oc, plan.q, v=v_down, lim=lim_empty, v_end=v_end, end_len=0.02,
                                            settle_tol=0.01, cap=40, what="down")}, "down")
        yield from ctx.run({a: Grip(None, 0.0, min_t=3, cap=14, ramp=float(K.par(ctx, "close_ramp")), what="close")}, "close")
        yield from ctx.run({a: Hold(None, 0.0, n=int(K.par(ctx, "squeeze")), what="squeeze")}, "squeeze")
        ref = float(ctx.grip[a])
        why = None
        thin = g.cw <= 0.012 or float(K.par(ctx, "thin_read")) <= ref < S.SLIP_READ  # planned thin, or the pads stopped on something thin
        if ref < (S.EMPTY_READ if thin else S.SLIP_READ):
            why = "missed"
        else:
            def slipped(ref=ref, a=a, thin=thin):
                r = float(ctx.grip[a])
                if thin:
                    return "slipped" if r < S.EMPTY_READ else None
                return "slipped" if ref > S.HELD_READ and r < S.SLIP_READ else None

            why = yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=v_lift * float(K.par(ctx, "v_lift")), lim=lim_held,
                                                      cap=60, eased=bool(K.par(ctx, "lift_ease")), what="lift")}, "lift", until=slipped)
        if not why:
            ctx.note("pick: holding", round(float(ctx.grip[a]), 3), "tries", tries)
            return S.Held(a, plan, est, float(ctx.grip[a]), tries)
        ctx.note("pick:", why, round(float(ctx.grip[a]), 3))
        if failed is not None:
            failed.append((np.asarray(g.pos, dtype=np.float64).copy(), float(g.ang)))
        p, R = arms.fk(a, ctx.q[a])
        p = p.numpy().astype(np.float64)
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.012, cap=12, what="up")}, "up")
        if tries > retries:
            return None
