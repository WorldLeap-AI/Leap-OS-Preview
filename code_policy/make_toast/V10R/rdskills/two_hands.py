"""Two hands at once, each doing its own work (MAIN_RULINGS 31; p_infra 12-02). One sub-script (generator) per hand, run side by side
with ctx.parallel; this module is what they share and how they keep out of each other's way. Nothing here knows a task, an asset or
a layout; nothing in the library uses it, so behaviour without it is unchanged.

    from rdskills import two_hands as TH
    pr = TH.Pair()
    def left(ctx):  ...yield from TH.go(ctx, pr, 0, motion, "name")...      # one hand's own work
    def right(ctx): ...ok = yield from TH.take(ctx, pr, 1, "toaster_top", pt); ...; TH.free(ctx, 1, "toaster_top")...
    yield from TH.both(ctx, pr, left(ctx), right(ctx))

What a hand checks before it moves (the three rules of MAIN_RULINGS 31):
  1. bodies never meet:  go(ctx, pr, arm, motion) starts the motion only when its joint path keeps MARGIN (m, between the two arms'
     body models: hand, wrist camera, links from the elbow; flat.arms_gap) from the other hand's ANNOUNCED path, step for step in time
     (step k of one path against steps k*(1-SLACK)-SLACK_W .. k*(1+SLACK)+SLACK_W of the other: NativeMotion and tracking lag shift
     when a hand gets where). A hand that runs a motion through go() announces its path; one that has none announced is taken as
     standing still where it is - so inside both() run EVERY motion of both hands through go() (or announce() it).
     Not enough room: wait (an empty hand parks at the observation pose after PARK_AFTER steps); with max_wait, give up after that
     many steps and return "no room" so the caller can go another way.
  2. shared places one hand at a time:  take(ctx, pr, arm, region, pt) waits until the named region ("box", "toaster_top", "rack",
     ...) is free AND there is room at pt, and takes it in the same control step; free(ctx, arm, region) gives it back. The lock is
     the agent's own ctx.ws (the same one skills.claim uses).
  3. only real dependencies wait:  wait_for(ctx, pr, arm, pred) holds until pred() (the other hand's result is there); nothing else
     should make a hand wait. room_for / wait_room keep two places of work D_ARM apart (pack's rule, by hand points).
Taken from pack (scripts/_pack_objects_into_box_par.py, p_pack 12-01: Shared.goal / waiting, room_for, wait_room with parking and
HOLD_RELAX, take_box_room, free_box) with the box lock made a named region; the time-aligned check (go / path_gap) is new.
Other ways two arms are kept apart in the library: zones.py (a frontier along a row), lanes.py (declared stretches of table), jobs.py
(ordered effects), ordered.py (a stack station)."""

from __future__ import annotations

import math

import numpy as np
import torch

from . import s1_native as _nat
from .motion import Chain, JointMove, Line, Path

D_ARM = 0.26  # [src:pack _par.py D_ARM, hand-set] two hands' places of work at least this far apart (3-D, between hand points)
PARK_AFTER = 12  # [src:pack _par.py] an empty hand that has waited this many control steps parks at the observation pose
HOLD_RELAX = 40  # [src:pack _par.py] a hand holding a thing that waited this long goes when the other hand stands still >= HANDS_APART away
HANDS_APART = 0.18  # [src:pack _par.py] (motion.hands_apart's 16 cm between the TCPs, and 2 cm)
MARGIN = 0.04  # [src:hand-set] smallest distance between the two arms' body models along two time-aligned paths (m)
SLACK = 0.3  # [src:hand-set] timing slack of the time-aligned check (share of the step index)
SLACK_W = 3  # [src:hand-set] and this many steps more either way
MAX_PATH = 400  # [src:hand-set] a planned path is cut here (a still hand after its end)
LEAD_SLACK = 0.012  # [src:hand-set] (m) a hand already closer than MARGIN may take a way that comes at most this much closer and
#                    ends farther apart (moving the hand away, an elbow sphere of the body model can first come ~1 cm closer)
DEADLOCK_AFTER = 20  # [src:hand-set] both hands waiting in go() and the other's announced path standing still for this many steps:
#                      the hand that began waiting later (arm 1 on a tie) gives up with "no room"


class Pair:
    """What the two sub-scripts share. Plain Python state: a check and a take happen in the same control step."""

    def __init__(self):
        self.goal = {0: None, 1: None}  # 3-D point each hand works at / is going to (None: parked or nothing)
        self.waiting = {0: False, 1: False}  # a hand inside one of the waits below holds still
        self.path = {0: None, 1: None}  # (t0, [q, ...]) the joint path a hand announced for its present motion (q[k] at step t0 + k)
        self.waited = {0: 0, 1: 0}  # control steps each hand spent waiting in here (for the owner's time line)
        self.since = {0: None, 1: None}  # the step a hand's present go() wait began (None: not waiting in go)
        self.no_room = {0: 0, 1: 0}  # how often go() gave up with "no room" (both waiting, neither could move)


# ---------------------------------------------------------------------------------------------------------------- where things are
def _real(ctx):
    """The agent behind a hand() ctx (or ctx itself)."""
    return getattr(ctx, "_ctx", ctx) if isinstance(ctx, _Hand) else ctx


def hand_pt(ctx, arm):
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    return p.cpu().numpy().astype(np.float64)


def parked(ctx, arm, tol=0.06):
    # [src:hand-set] Max joint error (radians) for treating the observation pose as parked.
    return float((ctx.q[arm] - ctx.shell.q_wide[arm]).abs().max()) < tol


def room_for(ctx, pr, arm, pt, dist=D_ARM):
    """Whether hand `arm` may start towards pt (3-D): the other hand is parked with no goal, or both where it is and where it is going
    are at least `dist` from pt."""
    o = 1 - arm
    if parked(ctx, o) and pr.goal[o] is None:
        return True
    pt = np.asarray(pt, dtype=np.float64)
    if float(np.linalg.norm(hand_pt(ctx, o) - pt)) < dist:
        return False
    g = pr.goal[o]
    return g is None or float(np.linalg.norm(np.asarray(g, dtype=np.float64) - pt)) >= dist


def park(ctx, pr, arm, grip=1.0, v=0.13):
    """The hand back to the observation pose (out of the head camera's view and of the other hand's way)."""
    ctx = _real(ctx)
    pr.goal[arm] = None
    # [src:hand-set] Ordinary unloaded observation-pose move, .13 rad/step, .03 rad tolerance, 60 steps cap.
    m = JointMove(ctx.shell.q_wide[arm], grip, v=v, tol=0.03, cap=60, what="retreat")
    announce(ctx, pr, arm, m)
    yield from ctx.run({arm: m}, "retreat")
    still(ctx, pr, arm)


# ---------------------------------------------------------------------------------------------------------------- waits
def wait_room(ctx, pr, arm, pt, holding=False, why=""):
    """Hold until hand `arm` has room to go to pt; an empty hand parks after PARK_AFTER steps of waiting (a hand that holds a thing
    keeps it where it is). A holding hand that waited HOLD_RELAX steps goes when the other hand is itself waiting and stands at least
    HANDS_APART from pt."""
    ctx = _real(ctx)
    n = 0
    pr.waiting[arm] = True
    while not room_for(ctx, pr, arm, pt):
        n += 1
        if holding and n >= HOLD_RELAX and pr.waiting[1 - arm] \
                and float(np.linalg.norm(hand_pt(ctx, 1 - arm) - np.asarray(pt, dtype=np.float64))) >= HANDS_APART:
            ctx.note("two_hands: room taken (the other hand stands still)", n, "steps", arm, why)
            break
        if n == PARK_AFTER and not holding and not parked(ctx, arm):
            ctx.note("two_hands: waiting for room, parking", arm, why)
            pr.waiting[arm] = False
            yield from park(ctx, pr, arm)
            pr.waiting[arm] = True
            continue
        yield
    pr.waiting[arm] = False
    pr.waited[arm] += n
    if n:
        ctx.note("two_hands: room after", n, "steps", arm, why)


def take(ctx, pr, arm, region, pt=None, holding=False, why="", max_steps=10 ** 6):
    """Take the named region when it is free (or already this hand's) and, with pt, there is also room at pt - both in the same
    control step (a hand that held the region while waiting for room could block the other hand waiting for the region beside pt).
    An empty hand parks after PARK_AFTER steps. -> whether it got the region."""
    ctx = _real(ctx)
    n = 0
    pr.waiting[arm] = True
    while not (ctx.ws.free(region, arm) and (pt is None or room_for(ctx, pr, arm, pt))):
        n += 1
        if n >= max_steps:
            pr.waiting[arm] = False
            pr.waited[arm] += n
            return False
        if n == PARK_AFTER and not holding and not parked(ctx, arm):
            pr.waiting[arm] = False
            yield from park(ctx, pr, arm)
            pr.waiting[arm] = True
            continue
        yield
    pr.waiting[arm] = False
    pr.waited[arm] += n
    ctx.ws.claim(arm, region)
    if pt is not None:
        pr.goal[arm] = np.asarray(pt, dtype=np.float64)
    if n:
        ctx.note("two_hands: region after", n, "steps", arm, region, why)
    return True


def free(ctx, arm, region=None):
    """Give the named region (all of this hand's, with region None) back."""
    ctx.ws.release(arm, region)


def wait_for(ctx, pr, arm, pred, why="", max_steps=10 ** 6):
    """Hold until pred() is true (the other hand's result is there: a hand-over, a measurement, a held part). -> whether it came."""
    ctx = _real(ctx)
    n = 0
    pr.waiting[arm] = True
    while not pred():
        n += 1
        if n >= max_steps:
            break
        yield
    pr.waiting[arm] = False
    pr.waited[arm] += n
    if n:
        ctx.note("two_hands: waited for the other hand", n, "steps", arm, why)
    return bool(pred())


# ---------------------------------------------------------------------------------------------------------------- time-aligned check
def planned_path(m, q0, n_max=MAX_PATH, arms=None, arm=None):
    """The joint references a motion will send from q0 on, one per control step, as if the arm followed exactly (Line / Path / Flow:
    their waypoints; JointMove: its trapezoid law; Chain: its parts one after the other; a Cartesian servo with p_goal / R_goal / v
    (scripts' Track classes; needs arms): straight in joints to the IK solution of its goal at its hand speed; anything else (Grip,
    Hold, Wait, Do): holding q0)."""
    q0 = torch.as_tensor(q0, dtype=torch.float32)
    if hasattr(m, "p_goal") and hasattr(m, "R_goal") and arms is not None:
        a_ = getattr(m, "arm", arm)
        qg = m.__dict__.get("_th_goal_q")
        if qg is None:
            R = torch.as_tensor(np.asarray(m.R_goal), dtype=torch.float32)
            # [src:hand-set] Multistart IK budget for the predicted endpoint.
            qg, ok = arms.solve(a_, tuple(float(x) for x in np.asarray(m.p_goal)), R, q0, seeds=8, iters=40)
            if not ok:
                return None  # A moving servo cannot be announced as a stationary arm.
            qg = torch.as_tensor(qg, dtype=torch.float32)
            m.__dict__["_th_goal_q"] = qg
        p0, _ = arms.fk(a_, q0)
        dist = float(np.linalg.norm(np.asarray(m.p_goal) - p0.cpu().numpy()))
        # [src:hand-set] .005 m/step default and a positive denominator floor for path sampling.
        n = max(1, min(n_max, int(math.ceil(dist / max(float(getattr(m, "v", 0.005)) * _native_k(m), 1e-4)))))
        return [q0 + (qg - q0) * ((k + 1) / n) for k in range(n)]
    if isinstance(m, Chain):
        out, q = [], q0
        for s in m.motions:
            p = planned_path(s, q, n_max - len(out), arms, arm)
            if p is None:
                return None
            out += p
            q = p[-1] if p else q
        return out[:n_max] or [q0]
    k = _native_k(m)
    if isinstance(m, (Line, Path)) or hasattr(m, "traj"):
        tr = [torch.as_tensor(x, dtype=torch.float32) for x in m.traj]
        if k > 1.0 and len(tr) >= 2 and not m.__dict__.get("_n_ready") and (not isinstance(m, Line) or getattr(m, "s1_v", 0.0) >= _nat.FAST_LINE):
            tr = _nat.resample(tr, q0, k)  # NativeMotion will run it k x faster (an upper bound for a Path's slow stretches)
        return tr[:n_max] or [q0]
    if isinstance(m, JointMove):
        goal = torch.as_tensor(m.goal, dtype=torch.float32)
        ref, speed, out = q0.clone(), 0.0, []
        v, acc = float(m.v), float(m.acc)
        if k > 1.0 and m.ref is None:
            v, acc = min(_nat.Q_STEP_MAX, v * k), acc * k
        for _ in range(n_max):
            err = goal - ref
            d = float(err.abs().max())
            if d < 1e-6:
                break
            speed = min(v, speed + acc, math.sqrt(2.0 * acc * d))
            ref = ref + err * min(1.0, speed / d)
            out.append(ref.clone())
        return out or [goal]
    return [q0]


def _native_k(m):
    """The cruise factor NativeMotion will give m (1.0 when it is off): K_FREE for an open hand, K_LOAD for a closed one."""
    if not _nat.ENABLED:
        return 1.0
    g = getattr(m, "grip", None)
    if g is None:
        return 1.0
    if float(g) >= 0.3:
        return _nat.K_FREE
    kl = getattr(m, "k_load", None)  # a motion's own factor for a held thing (s1_native k_load), else the library's K_LOAD
    return _nat.K_LOAD if kl is None else float(kl)


def path_gap(arms, arm, path, other, slack=SLACK, w=SLACK_W):
    """Smallest arms_gap between hand `arm` at path[k] and the other hand at other[j] for every k and every j within the timing window
    of k (other's last pose after its end). path, other: lists of joint vectors, one per control step from now."""
    if not path:
        return 9.0
    other = other or []
    if not other:
        return 9.0
    Pa, ra = arms.body(arm, torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in path]))
    Pb, rb = arms.body(1 - arm, torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in other]))
    nb = Pb.shape[0]
    best = 9.0
    rr = ra[:, None] + rb[None, :]
    for k in range(Pa.shape[0]):
        lo = max(0, min(nb - 1, int(math.floor(k * (1.0 - slack))) - w))
        hi = max(0, min(nb - 1, int(math.ceil(k * (1.0 + slack))) + w))
        D = torch.cdist(Pa[k][None].expand(hi - lo + 1, -1, -1), Pb[lo: hi + 1]) - rr[None]
        best = min(best, float(D.min()))
    return best


def other_rest(ctx, pr, arm):
    """The other hand's path from this step on: what it announced (from where it should be now), else standing where it is."""
    o = 1 - arm
    ann = pr.path[o]
    if ann is None:
        return [ctx.q[o].clone()]
    t0, qs = ann
    k = max(0, ctx.t - t0)
    rest = qs[k:] if k < len(qs) else []
    return rest or [qs[-1] if qs else ctx.q[o].clone()]


def announce(ctx, pr, arm, m):
    """Announce motion m's path for hand `arm` from now on (go() does this itself)."""
    path = planned_path(m, ctx.q[arm], arms=ctx.arms, arm=arm)
    if path is None:
        return False
    pr.path[arm] = (ctx.t, path)
    return True


def still(ctx, pr, arm):
    pr.path[arm] = (ctx.t, [ctx.q[arm].clone()])


def _goal_based(m):
    """A motion that goes to a goal from wherever the arm is (JointMove, or a Chain of them): it may be started again after the hand
    parked. Lines, paths, flows and Cartesian tracks were built from where the hand is now and are not."""
    if isinstance(m, Chain):
        return all(_goal_based(x) for x in m.motions)
    return isinstance(m, JointMove)


def _static(path):
    return all(torch.equal(path[0], x) for x in path[1:])


def go(ctx, pr, arm, m, name=None, until=None, margin=MARGIN, holding=False, max_wait=None, goal=None):
    """Run motion m for hand `arm` once its path keeps `margin` from the other hand's announced path, step for step (see the module
    docstring); announce it while it runs. Waits otherwise:
      - an empty hand whose motion is goal-based (JointMove) parks at the observation pose after PARK_AFTER steps of waiting while
        the other hand waits too, and tries again from there;
      - both hands waiting and the other's announced path standing still for DEADLOCK_AFTER steps (neither can move: e.g. both hold
        something): the hand that began waiting later (arm 1 on a tie) gives up and returns "no room" (ctx.note, pr.no_room);
      - with max_wait it gives up after that many steps ("no room").
    A hand that is already closer than margin to the other may take a way that comes at most LEAD_SLACK closer and ends farther
    apart (it can back off).
    goal: the 3-D point it goes to work at (for room_for). -> the run's result (until's reason or None), or "no room"."""
    ctx = _real(ctx)
    o = 1 - arm
    n = stuck = 0
    pr.waiting[arm] = True
    while True:
        path = planned_path(m, ctx.q[arm], arms=ctx.arms, arm=arm)
        if path is None:
            still(ctx, pr, arm)
            return _no_room(ctx, pr, arm, name, 0., n, "no verified IK path")
        rest = other_rest(ctx, pr, arm)
        gap = path_gap(ctx.arms, arm, path, rest)
        if gap >= margin:
            break
        now = path_gap(ctx.arms, arm, [ctx.q[arm]], rest[:1], slack=0.0, w=0)
        if now < margin and gap >= now - LEAD_SLACK and path_gap(ctx.arms, arm, path[-1:], rest[-1:], slack=0.0, w=0) > now:
            break  # already too close: a way that comes at most LEAD_SLACK closer and ends farther apart (it leads away) is let go
        if pr.since[arm] is None:
            pr.since[arm] = ctx.t
        n += 1
        if max_wait is not None and n >= max_wait:
            return _no_room(ctx, pr, arm, name, gap, n, "max_wait")
        stuck = stuck + 1 if (pr.waiting[o] and _static(rest)) else 0
        if stuck >= DEADLOCK_AFTER:
            so, sa = pr.since[o], pr.since[arm]
            if so is None or sa > so or (sa == so and arm == 1):
                return _no_room(ctx, pr, arm, name, gap, n, "both waiting")
        if n == PARK_AFTER and not holding and _goal_based(m) and not parked(ctx, arm) and pr.waiting[o]:
            ctx.note("two_hands: both waiting, parking", arm, name)  # the empty hand gives way
            pr.waiting[arm] = False
            yield from park(ctx, pr, arm)
            pr.waiting[arm] = True
            continue
        yield
    pr.waiting[arm] = False
    pr.since[arm] = None
    pr.waited[arm] += n
    if n:
        ctx.note("two_hands: path clear after", n, "steps", arm, name)
    if goal is not None:
        pr.goal[arm] = np.asarray(goal, dtype=np.float64)
    pr.path[arm] = (ctx.t, path)
    why = yield from ctx.run({arm: m}, name, until=until)
    still(ctx, pr, arm)
    return why


def _no_room(ctx, pr, arm, name, gap, n, why):
    pr.waiting[arm] = False
    pr.since[arm] = None
    pr.waited[arm] += n
    pr.no_room[arm] += 1
    ctx.note("two_hands: no room", arm, name, why, "gap", round(float(gap), 3), "after", n, "steps")
    return "no room"


# ---------------------------------------------------------------------------------------------------------------- one hand's script
_STILL = ("Grip", "Hold", "Wait", "Do")


class _Hand:
    """The ctx a hand's sub-script sees (hand()): everything is the agent's own, except run(), which checks single-arm motions of this
    hand with go() first. Attribute writes go to the agent."""

    __slots__ = ("_ctx", "_pr", "_arm", "_kw", "_warned")

    def __init__(self, ctx, pr, arm, kw):
        object.__setattr__(self, "_ctx", ctx)
        object.__setattr__(self, "_pr", pr)
        object.__setattr__(self, "_arm", arm)
        object.__setattr__(self, "_kw", kw)
        object.__setattr__(self, "_warned", set())

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_ctx"), k)

    def __setattr__(self, k, v):
        setattr(object.__getattribute__(self, "_ctx"), k, v)

    def run(self, motions, name=None, until=None):
        ctx, pr, arm = self._ctx, self._pr, self._arm
        ms = {int(a): m for a, m in dict(motions).items() if m is not None}
        if set(ms) == {arm}:
            m = ms[arm]
            if type(m).__name__ in _STILL:  # it stays where it is: nothing to check
                still(ctx, pr, arm)
                why = yield from ctx.run(motions, name, until=until)
                still(ctx, pr, arm)
                return why
            return (yield from go(ctx, pr, arm, m, name, until=until, holding=_holding(ctx, arm, m), **self._kw))
        if ms and (name, tuple(sorted(ms))) not in self._warned:
            self._warned.add((name, tuple(sorted(ms))))
            ctx.note("two_hands: run for arms", sorted(ms), "inside hand", arm, name, "- not checked, announced")
        for a, m in ms.items():
            if not announce(ctx, pr, a, m):
                for hand in ms:
                    still(ctx, pr, hand)
                return "no room"
        why = yield from ctx.run(motions, name, until=until)
        for a in ms:
            still(ctx, pr, a)
        return why


def _holding(ctx, arm, m):
    """Something between the fingers: the motion keeps the gripper closed and the reading is above closed-on-nothing."""
    g = getattr(m, "grip", None)
    # [src:hand-set] Command below .3 means closing; a read above .008 is visibly wider than shut.
    return g is not None and float(g) < 0.3 and float(ctx.grip[arm]) > 0.008


def hand(ctx, pr, arm, **go_kw):
    """A ctx for hand `arm`'s sub-script: pass it instead of ctx to an existing generator function and every
    `yield from ctx.run({arm: motion}, ...)` inside it (also in the library skills it calls) goes through go() - path checked against
    the other hand's, announced, waited for. Grip / Hold / Wait / Do run at once (the hand stays where it is). A run that moves the
    other arm (or both) is run as it is and announced for every arm in it, unchecked (ctx.note once per name). ctx.call / ctx.steps
    / everything else are the agent's own. go_kw: margin=, max_wait= for every motion.
        TH.both(ctx, pr, one_slice(TH.hand(ctx, pr, 1), plan), look_bread(TH.hand(ctx, pr, 0), ...))
    A go() that gives up returns "no room" as that run's result: check it where the script checks run results."""
    return _Hand(ctx, pr, arm, go_kw)


def as_hand(ctx, pr, arm, fn, *args, **kwargs):
    """fn(hand(ctx, pr, arm), *args, **kwargs): an existing sub-script generator function run as hand `arm`."""
    return fn(hand(ctx, pr, arm), *args, **kwargs)


def both(ctx, pr, gen0, gen1):
    """The two hands' sub-scripts side by side (ctx.parallel); afterwards both hands count as standing still, and the regions taken
    during it are free again (regions held before it stay held). -> [result of gen0, result of gen1]."""
    ctx = _real(ctx)
    before = dict(ctx.ws.held)
    still(ctx, pr, 0)
    still(ctx, pr, 1)
    out = yield from ctx.parallel(gen0, gen1)
    still(ctx, pr, 0)
    still(ctx, pr, 1)
    for r, a in list(ctx.ws.held.items()):  # only what was taken in here; regions held before both() stay held
        if before.get(r) != a:
            ctx.ws.release(a, r)
    return out
