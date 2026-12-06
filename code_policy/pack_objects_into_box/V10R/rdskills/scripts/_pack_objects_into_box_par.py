"""Both hands at once for scripts/pack_objects_into_box.py (p_pack, 2026-12-01).

Why: one after the other, a pick-and-place takes ~270 control steps (dev, V7R: looks 32, reach 33, grasp and lift 17, carry 83,
release 23, way out and back to the observation pose 66), most of it away from the box. Here one hand takes the next thing while the
other is putting one in, the looks of the round are taken by both hands at once, and a
hand that has let go goes straight to its next thing instead of back to the observation pose first.

What the two hands share (plain Python state, one control step at a time, so a check and a take never interleave):
- the box: only one hand at a time goes into the box region (lock); a thing lying near the box is taken only with the box to itself;
- the order: things go into the box in the script's own order (wide ones first: things in a box may lie on each other); a hand may
  take its next thing early and hold it over where it lay until its turn;
- room: a hand starts a move only when its goal is far enough from where the other hand is and where it is going (a hand waiting too
  long moves up and back out of the way: the observation pose, from which it is in nobody's way).
No wait here reads the episode's step counter: each wait counts only its own steps (PARK_AFTER, HOLD_RELAX: local limits)."""

import math

import numpy as np
import torch

from . import _pack_objects_into_box_rise as RISE
from . import _pack_objects_into_box_pad_arrival as ARRIVAL
from .. import calib, grasp as G, skills as S
from ..motion import Grip, Hold, JointMove, Line
from . import _pack_objects_into_box_lib as P
from . import _pack_objects_into_box_clear as CLR
from ._pack_objects_into_box_rl import gain

TZ = calib.TABLE_Z
# [src:hand-set] two hands' places of work are kept at least this far apart (3-D, between hand points; the hand's cross beam is
# 17.4 cm wide, skills.hands_apart uses 16 cm between the TCPs)
D_ARM = 0.26
# [src:hand-set] a thing whose outline comes this near the box's outline is taken only by a hand that has the box to itself (its
# fingers and the carry start next to the walls the other hand goes over)
D_BOX = 0.12
# [src:hand-set] a hand that has waited this many control steps for room moves up and back to the observation pose (out of the way)
PARK_AFTER = 12
# [src:hand-set] a hand holding a thing that has waited this long for room goes when the other hand stands still at least HANDS_APART
# from where it goes (skills.hands_apart's 16 cm between the TCPs, and 2 cm)
HOLD_RELAX = 40
HANDS_APART = 0.18


class Shared:
    """What the two hands' sub-scripts share in one round."""

    def __init__(self, box, order):
        self.box = box
        self.order = list(order)  # thing indices in the order they go into the box
        self.finished = set()
        self.goal = {0: None, 1: None}  # 3-D point each hand is working at or going to (None: parked or nothing)
        self.lock = None  # the hand that has the box
        self.waiting = {0: False, 1: False}  # a hand inside one of the waits below holds still
        self.abort = False  # the box was pushed far: no more things in parallel (the caller measures it again)
        self.put_back = []  # things a hand put back down where they lay (no way in with that grasp any more)
        self.held = set()  # (w2b) things a hand holds now (lifted, not yet finished)
        self.done = {0: False, 1: False}  # (w3a) a hand's sub-script has finished its own work

    def my_turn(self, k):
        i = self.order.index(k)
        return all(j in self.finished for j in self.order[:i])


# (p_fill) control steps between letting go and the hand's way out (cand7: 4); the let_go grip itself already waits until the fingers
# have opened (min_t 3)
LET_GO_WAIT = 1  # [src:hand-set]


def hand_pt(ctx, arm):
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64)


def parked(ctx, arm, tol=0.06):
    return float((ctx.q[arm] - ctx.shell.q_wide[arm]).abs().max()) < tol


def room_for(ctx, arm, sh, pt):
    """Whether hand `arm` may start towards pt (3-D): the other hand is parked, or both where it is and where it is going are at
    least D_ARM from pt."""
    o = 1 - arm
    if parked(ctx, o) and sh.goal[o] is None:
        return True
    pt = np.asarray(pt, dtype=np.float64)
    if float(np.linalg.norm(hand_pt(ctx, o) - pt)) < D_ARM:
        return False
    g = sh.goal[o]
    return g is None or float(np.linalg.norm(np.asarray(g) - pt)) >= D_ARM


def wait_room(ctx, arm, sh, pt, why="", holding=False):
    """Hold until hand `arm` has room to go to pt; an empty hand waits at the observation pose after PARK_AFTER steps of waiting (a
    hand that holds a thing keeps it where it is). A hand that holds a thing and has waited HOLD_RELAX steps goes when the other hand
    stands still at least HANDS_APART from pt (the other hand is then itself waiting, holding its thing over where it lay)."""
    n = 0
    sh.waiting[arm] = True
    while not room_for(ctx, arm, sh, pt):
        n += 1
        if holding and n >= HOLD_RELAX and sh.waiting[1 - arm] \
                and float(np.linalg.norm(hand_pt(ctx, 1 - arm) - np.asarray(pt, dtype=np.float64))) >= HANDS_APART:
            ctx.note("par: room taken (the other hand stands still)", n, "steps", arm, why)
            break
        if n == PARK_AFTER and not holding and not parked(ctx, arm):
            sh.goal[arm] = None
            ctx.note("par: waiting for room, parking", arm, why)
            sh.waiting[arm] = False
            yield from S.retreat(ctx, arm)
            sh.waiting[arm] = True
            continue
        yield
    sh.waiting[arm] = False
    if n:
        ctx.note("par: room after", n, "steps", arm, why)


def wait_turn(ctx, arm, sh, k, also=None):
    """Hold until every thing before k in the shared order is finished. also (w3g): a further 'may go now' test of the caller."""
    n = 0
    sh.waiting[arm] = True
    while not sh.my_turn(k) and not sh.abort:
        if also is not None and also(k):
            ctx.note("par: before its turn, its place in the box apart", arm, k, n)
            break
        n += 1
        yield
    sh.waiting[arm] = False
    if n:
        ctx.note("par: turn after", n, "steps", arm, k)


def take_box(ctx, arm, sh):
    n = 0
    sh.waiting[arm] = True
    while sh.lock not in (None, arm):
        n += 1
        yield
    sh.waiting[arm] = False
    sh.lock = arm
    if n:
        ctx.note("par: box after", n, "steps", arm)


def take_box_parked(ctx, arm, sh, holding=False):
    """(w3g) take_box, where an empty hand that waits PARK_AFTER steps for the box moves up and back to the observation pose (with
    things going before their turn, the hand that has the box may need room where this one waits)."""
    n = 0
    sh.waiting[arm] = True
    while sh.lock not in (None, arm) and not sh.abort:
        n += 1
        if n == PARK_AFTER and not holding and not parked(ctx, arm):
            sh.goal[arm] = None
            sh.waiting[arm] = False
            yield from S.retreat(ctx, arm)
            sh.waiting[arm] = True
            continue
        yield
    sh.waiting[arm] = False
    if not sh.abort:
        sh.lock = arm
    if n:
        ctx.note("par: box after", n, "steps", arm)


def free_box(sh, arm):
    if sh.lock == arm:
        sh.lock = None


def front_point(box):
    """Where a hand works when it puts a thing in: in front of the near wall's middle, a little above the wall (env, 3-D).
    [src:hand-set] 6 cm out from the near wall, 5 cm above it (where the carries' last waypoint before the entry lies)."""
    return np.r_[box.env(0.0, -0.5 * box.width - 0.06), TZ + box.wall_h + 0.05]


def blocks_front(box, pt):
    """A hand held over pt (a thing taken early) would be in the way of the other hand coming to the box.
    [src:hand-set] D_ARM and 8 cm more: the other hand comes to front_point from above and behind it."""
    return float(np.linalg.norm(np.asarray(pt, dtype=np.float64) - front_point(box))) < D_ARM + 0.08


def walls_now(box):
    """The box walls and the top faces of what is in it (the hand's clearance on its way to a grasp)."""
    walls = box.wall_points()
    cont = P.contents_points(box)
    return np.concatenate((walls, cont)) if len(cont) else walls


def away_line(ctx, arm, box, kn=None):
    """The first part of the script's _away: the hand straight back towards the robot (away from the near wall) and a little up. The
    hand then goes on to its next thing (or to the observation pose) from there."""
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    _, et = P.axes(box.yaw)
    q1 = p + np.r_[-0.07 * et, 0.03]
    fe = gain(kn, "v_exit", 0.5)
    m = Line(ctx.arms, arm, ctx.q[arm], p, q1, R, 1.0, v=0.015 * fe, lim=min(0.09, 0.06 * fe), cap=30, what="away")
    if m.ok:
        yield from ctx.run({arm: m}, "away")


def near_box(box, est, margin=D_BOX):
    """Whether the thing's outline (its rectangle) comes within margin of the box's body outline (box frame, rectangles)."""
    c = np.asarray(est.centre[:2], dtype=np.float64)
    L, W, yaw = float(est.size[0]), float(est.size[1]), float(est.yaw)
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    pts = np.array([c + a * 0.5 * L * u + b * 0.5 * W * v for a in (-1, 0, 1) for b in (-1, 0, 1)])
    f = box.frame(pts)
    hs = P.box_reach_s(box)
    ds = np.maximum(np.abs(f[:, 0]) - hs, 0.0)
    dt = np.maximum(np.abs(f[:, 1]) - 0.5 * box.width, 0.0)
    return float(np.min(np.hypot(ds, dt))) < margin


def grasp_and_lift(ctx, plan, est, kn, sh, relook=None, replan=None, retries=2, high=None):
    """pick_place's grasp half for ONE hand inside ctx.parallel: to the pre-grasp (the other hand is not parked), down, close, check,
    lift, straight up to the carry height over where the thing lay (the plan's first waypoint). A miss: open, up, look again where
    it is and the next grasp (replan(est, used) -> plan or None). -> (held: bool, plan, why, the slip check for the rest of the carry).
    high (w2h): a height (env z) the hand first goes to straight above the pre-grasp, then down to it (a thing beside the box)."""
    arms = ctx.arms
    used, tries = [], 0
    while True:
        a, g = plan.arm, plan.g
        used.append((g.pos, g.ang))
        tries += 1
        ctx.note("place plan", plan.info, "tries", tries, "par")
        oc = G.open_cmd(g.half)
        fa = gain(kn, "v_app", 0.4)
        walls = sh.walls
        obst = walls if walls is not None and len(walls) else None
        q_hi = None
        if high is not None and float(plan.pre[2]) < high - 0.01:
            # (w2h) beside the box the straight joint move to the pre-grasp swept the arm over the box's edge (dev hd3 / hd4: 20 of 24
            # box pushes at 'to_pre' were on the way to a thing next to the box, all on moves the path check had passed): over the
            # pre-grasp at the box's height first, then straight down to it
            p_hi = np.array([float(plan.pre[0]), float(plan.pre[1]), float(high)])
            q_hi, ok_hi = arms.solve(a, tuple(p_hi), plan.R, plan.q_pre)
            if not ok_hi:
                q_hi = None
            elif obst is not None:
                # (w2i) the straight way down from there to the pre-grasp, checked against the box model at a third and two thirds
                qs = [q_hi]
                for f_ in (1.0 / 3.0, 2.0 / 3.0):
                    q_f, ok_f = arms.solve(a, tuple(p_hi + f_ * (np.asarray(plan.pre, dtype=np.float64) - p_hi)), plan.R, q_hi)
                    if ok_f:
                        qs.append(q_f)
                qs.append(torch.as_tensor(plan.q_pre, dtype=torch.float32))
                if not bool(arms.clear(a, torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in qs]), obstacles=obst, obstacle_margin=0.006).all()):
                    ctx.note("par: way down from above meets the box model, direct", a)
                    q_hi = None
        if q_hi is not None:
            m_hi, r_info = CLR.checked_move(ctx, a, q_hi, oc, ctx.shell.q_wide[a], obst, 0.01, min(0.19, 0.16 * gain(kn, "v_app", 0.3)), 0.02, 70, "to_high")
            ctx.note("to_high route", a, r_info)
            yield from ctx.run({a: m_hi}, "to_high")
            p_now, _ = arms.fk(a, ctx.q[a])
            yield from ctx.run({a: P._line(arms, a, ctx.q[a], p_now.numpy().astype(np.float64), plan.pre, plan.R, oc, plan.q_pre, v=0.016, what="to_pre")}, "to_pre")
        else:
            m_pre, r_info = CLR.checked_move(ctx, a, plan.q_pre, oc, ctx.shell.q_wide[a], obst, 0.01, min(0.19, 0.16 * gain(kn, "v_app", 0.3)), 0.02, 70, "to_pre")
            ctx.note("to_pre route", a, r_info)
            yield from ctx.run({a: m_pre}, "to_pre")
        descent = P._line(arms, a, ctx.q[a], plan.pre, plan.pos, plan.R, oc, plan.q, v=0.012 * fa, v_end=0.005 * fa, end_len=0.02, what="down")
        reason = yield from ctx.run({a: descent}, "down", until=ARRIVAL.guard(ctx, a, descent, plan, est, P._stall(ctx, a)))
        blocked = reason and reason != "pads at grasp"
        if blocked:
            ctx.note("place: blocked on the way down")
            p, R = arms.fk(a, ctx.q[a])
            p = p.numpy().astype(np.float64)
            yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.06]), R, oc, 0.014, cap=14, what="up")}, "up")
            if tries > retries or replan is None:
                return False, plan, "blocked", None
            nxt = yield from replan(est, used)
            if nxt is None:
                return False, plan, "blocked", None
            plan = nxt
            continue
        yield from ctx.run({a: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
        yield from ctx.run({a: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
        ref = float(ctx.grip[a])
        thin = g.cw <= 0.012
        why = None
        if ref < (S.EMPTY_READ if thin else S.SLIP_READ):
            why = "missed"
        else:
            slipped = slip_check(ctx, a, ref, thin)
            why = yield from ctx.run({a: P._line(arms, a, ctx.q[a], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=0.007, what="lift")}, "lift", until=slipped)
            if not why:
                name, p, R, q = plan.way[0]  # "up": straight up over where it lay, to the carry height
                fc = P.carry_gain(kn, plan, name)
                lc = min(0.09, 0.05 * fc)
                p0, _ = arms.fk(a, ctx.q[a])
                m = P._line(arms, a, ctx.q[a], p0.numpy().astype(np.float64), p, plan.R, 0.0, q, v=0.013 * fc, what=name, lim=lc)
                why = yield from ctx.run({a: m}, name, until=slipped)
                if not why:
                    return True, plan, None, slipped
        ctx.note("place:", why, round(float(ctx.grip[a]), 3))
        p, R = arms.fk(a, ctx.q[a])
        p = p.numpy().astype(np.float64)
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.012, cap=12, what="up")}, "up")
        if why != "missed" or tries > retries:
            return False, plan, why, None
        if relook is not None:  # the fingers closed on nothing: where is it really (it may have been nudged)?
            prompts = relook
            est2, rinfo = yield from S.track_estimate(ctx, est, a, prompts)
            if rinfo.get("moved_mm") is not None:
                est2.info.setdefault("front_rule", (est.info or {}).get("front_rule"))  # (w4a) the recognized kind stays
                est = est2
                used = []
        if replan is None:
            return False, plan, why, None
        nxt = yield from replan(est, used)
        if nxt is None:
            return False, plan, why, None
        plan = nxt


def put_back(ctx, plan):
    """The thing held over where it was picked up goes straight back down there (the grasp pose, 3 mm higher), the fingers open, the
    hand rises."""
    a = plan.arm
    p0, _ = ctx.arms.fk(a, ctx.q[a])
    p0 = p0.numpy().astype(np.float64)
    # [src:hand-set] 3 mm over the grasp pose (as REL_UP); down at 1 cm/step, the last 3 cm at 5 mm/step (as the grasp's own 'down')
    goal = np.asarray(plan.pos, dtype=np.float64) + np.array([0.0, 0.0, 0.003])
    yield from ctx.run({a: P._line(ctx.arms, a, ctx.q[a], p0, goal, plan.R, 0.0, plan.q, v=0.01, v_end=0.005, end_len=0.03, what="put_back")}, "put_back",
                       until=P._stall(ctx, a))
    yield from open_up(ctx, a)


def open_up(ctx, a):
    p, R = ctx.arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
    yield from ctx.run({a: Line(ctx.arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.012, cap=12, what="up")}, "up")


def slip_check(ctx, a, ref, thin):
    def slipped():
        r = float(ctx.grip[a])
        if thin:
            return "slipped" if r < S.EMPTY_READ else None
        return "slipped" if ref > S.HELD_READ and r < S.SLIP_READ else None

    return slipped


def free_part(plan, box):
    """How many of the carry's waypoints after the first (plan.way[1:]) a hand may go through before it has the box: those before the
    pose in front of the box that stay at least D_ARM (horizontally) from where the other hand works when it puts a thing in. The
    turn of the thing is among them on the ways that turn away from the box ('clear', 'back', 'slide', 'side'); on the 'near' way the
    turn ends in front of the box and is not."""
    fp = front_point(box)
    n = 0
    for name, p, R, q in plan.way[1:]:
        if name in ("front", "frontup", "entry", "release", "release_safe", "over"):
            break
        if name == "turned" and plan.info.get("way") == "near":
            break
        if float(np.linalg.norm(np.asarray(p[:2], dtype=np.float64) - fp[:2])) < D_ARM:
            break
        n += 1
    return n


def carry_part(ctx, plan, slipped, kn, i0, i1):
    """plan.way[i0:i1] (lines; the turn as in lib._carry), from where the hand is. -> None or why it stopped."""
    arms, a = ctx.arms, plan.arm
    fc = gain(kn, "v_carry", 0.4)
    lc = min(0.09, 0.05 * fc)
    prev_p, _ = arms.fk(a, ctx.q[a])
    prev_p = prev_p.numpy().astype(np.float64)
    prev_R = plan.way[i0 - 1][2] if i0 > 1 else plan.R
    for name, p, R, q in plan.way[i0:i1]:
        fc = P.carry_gain(kn, plan, name)
        lc = min(0.09, 0.05 * fc)
        if name == "turned":
            m = P.capped(Line(arms, a, ctx.q[a], prev_p, p, prev_R, 0.0, v=0.015 * fc, R1=R, lim=lc, eased=True, cap=200, what="turned"))
            if not m.ok:
                m = JointMove(q, 0.0, v=min(0.19, 0.08 * fc), tol=0.02, cap=120, what="turn")
        else:
            same = np.allclose(R.numpy(), prev_R.numpy() if hasattr(prev_R, "numpy") else prev_R, atol=1e-4)
            m = P._line(arms, a, ctx.q[a], prev_p, p, prev_R, 0.0, q, v=0.013 * fc, eased=name in ("front", "over"), R1=None if same else R, what=name, lim=lc)
        why = yield from ctx.run({a: m}, name, until=slipped)
        if why:
            return why
        prev_p, prev_R = p, R
    return None


def carry_rest(ctx, plan, slipped, kn=None, start=1):
    """The rest of lib._carry from the carry height over where the thing was picked up (plan.way[start:]; start > 1 when the first
    part was done before the hand had the box): to the front of the box, over the near wall, down, let go, rise, back out the way it
    came in, open. -> None or why it stopped ('slipped')."""
    arms, a = ctx.arms, plan.arm
    fc, fe = gain(kn, "v_carry", 0.4), gain(kn, "v_exit", 0.5)
    lc, le = min(0.09, 0.05 * fc), min(0.09, 0.05 * fe)
    prev_p, _ = arms.fk(a, ctx.q[a])
    prev_p = prev_p.numpy().astype(np.float64)
    prev_R = plan.way[start - 1][2] if start > 1 else plan.R
    descent = []
    box_delivery = any(w[0] == 'entry' for w in plan.way)
    for name, p, R, q in plan.way[start:]:
        fc = P.carry_gain(kn, plan, name)
        lc = min(0.09, 0.05 * fc)
        if name == "turned":
            m = P.capped(Line(arms, a, ctx.q[a], prev_p, p, prev_R, 0.0, v=0.015 * fc, R1=R, lim=lc, eased=True, cap=200, what="turned"))
            if not m.ok:
                m = JointMove(q, 0.0, v=min(0.19, 0.08 * fc), tol=0.02, cap=120, what="turn")
        else:
            v = 0.013 * fc
            same = np.allclose(R.numpy(), prev_R.numpy() if hasattr(prev_R, "numpy") else prev_R, atol=1e-4)
            m = P._line(arms, a, ctx.q[a], prev_p, p, prev_R, 0.0, q, v=v, v_end=0.006 if name == "release" else None, eased=name in ("front", "over"),
                        R1=None if same else R, what=name, lim=lc)
        guard = P._stall(ctx, a, also=slipped) if name == "release" else slipped
        if box_delivery and name == "release":
            guard = RISE.recording(guard, descent, ctx, a)
        why = yield from ctx.run({a: m}, name, until=guard)
        if why == "blocked":
            ctx.note("carry: release blocked, letting go here")
            break
        if why:
            return why
        prev_p, prev_R = p, R
    half = 0.5 * calib.gap_of_reading(float(ctx.grip[a])) + 0.008
    yield from ctx.run({a: Grip(None, G.open_cmd(half), min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(LET_GO_WAIT)
    names = ("entry", "front", "over") if any(w[0] == "front" for w in plan.way) else ("entry", "turned", "over")
    back = [w for w in plan.way if w[0] in names]
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    if back:
        top = np.array([p[0], p[1], max(p[2] + 0.03, back[0][1][2])])
        rise = P._line(arms, a, ctx.q[a], p, top, plan.R1, G.open_cmd(half), back[0][3], v=0.014 * fe, what="rise", lim=le)
        if box_delivery:
            rise = RISE.checked_rise(ctx,a,rise,p,top,G.open_cmd(half),0.014*fe,le,descent)
        yield from ctx.run({a: rise}, "rise")
        outs = list(reversed(back))
        for k, (name, pw, Rw, qw) in enumerate(outs):
            p, _ = arms.fk(a, ctx.q[a])
            p = p.numpy().astype(np.float64)
            pw = np.array([pw[0], pw[1], max(pw[2], p[2])])
            # (p_fill) the last way out ends outside the near wall (or over the box at the carry height): the fingers open fully on it
            # instead of in a separate 'open' after it (the step ledger of cand7: ~6 steps a thing)
            gc = 1.0 if k == len(outs) - 1 else G.open_cmd(half)
            yield from ctx.run({a: P._line(arms, a, ctx.q[a], p, pw, plan.R1, gc, qw, v=0.016 * fe, what="out_" + name, lim=le)}, "out")
    else:
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.05]), plan.R1, G.open_cmd(half), 0.014 * fe, lim=min(0.09, 0.06 * fe), cap=40, what="rise")}, "rise")
        yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
    return None
