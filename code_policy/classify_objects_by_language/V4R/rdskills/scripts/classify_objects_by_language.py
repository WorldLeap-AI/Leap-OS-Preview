"""'Put <kind A> objects into the left basket, <kind B> objects into the middle basket, and <kind C> objects into the right basket, then
reset the robot arm.' (classify_objects_by_language; the same script for any 'put <kind> objects into the <left|middle|right> <container>'
list).

1. The instruction gives the kinds, the container noun and which container (by position) each kind goes to.
2. Survey: both wrist cameras go high over the near table edge; the head and both wrist images are taken at once.
3. Perception (one worker job, _..._percept): containers (SAM 3 with the container noun, multi-view hull: footprint and rim height,
   ordered left to right in the robot frame) and the things of the named kinds (SAM 3 text scores competing between the named kinds,
   summed over the views; multi-view hull for the shape).
4. Jobs: each thing goes to the container of its kind, carried by an arm that reaches both the thing and that container; when no arm
   reaches both, the arm that reaches the thing first sets it down on a free spot in the middle of the table that both arms reach
   (a relay), and the other arm takes it from there.
5. Both arms work at once (ctx.parallel), each through its own job list; before a hand goes down it declares the stretch of table
   it will sweep and waits until that is clear of the other hand's (_..._arm.Lanes). Each job: a close wrist look at the thing (shape,
   and its kind checked again close up), a grasp from the perceived shape that also reaches the destination, carry above the rim,
   lower into the container, let go.
6. The end (skills.work_until_done): a survey for things of the named kinds still on the table (the script's own check); if there are
   any, they are planned and done as above; when there are none, both arms go back to where they started (the instruction's 'reset').
   A place things have been taken from in K.PARAMS['rounds'] surveys' jobs is left alone. No step budget.
Inputs: head and wrist RGB, joints, the instruction, robot model and calibration, SAM 3. Nothing from assets, layouts or configs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import os
import re

import numpy as np
import torch

from .. import calib, grasp as G, objects as O, skills as S
from ..cameras import robot_mask
from ..ground import script
from ..motion import JointMove
from . import _classify_objects_by_language_arm as A
from . import _classify_objects_by_language_percept as P
from . import _classify_objects_by_language_rl as K

TZ = calib.TABLE_Z
POS_WORDS = {"left": 0, "middle": 1, "center": 1, "centre": 1, "right": 2}
SPEC = re.compile(r"(?:^|,|;|\band\b|\bthen\b|\bput\b|\bplace\b|\bmove\b)\s*(?P<kind>[a-z0-9_\- ]+?)\s+objects?\s+(?:in|into|to|inside)\s+the\s+"
                  r"(?P<pos>left|middle|center|centre|right)\s+(?P<cont>[a-z]+)", re.I)
# survey viewpoint of each wrist camera (robot frame, right arm; the left one mirrored): high over the near table edge, looking at the
# middle of the reachable table, so each camera sees the whole table top in front of the robot (robot geometry, not a scene fact)
SURVEY_CAM = (0.22, -0.48, 1.12)
# the look before each grasp: a low oblique wrist view bounds the height (the survey views give the outline; a flat thing's height
# matters most for where the fingers close); 'top' adds an outline from straight above
LOOKS = tuple(os.environ.get("RDSK_COL_LOOKS", "low").split(","))
CLOSE_W = 2.0
CLEAR = 0.045  # the carried thing's bottom over the rim
SMALL_VOL = 8e-5  # m^3 (80 cm^3): footprint x height of things carried faster
MAX_TURN_DEG = 50.0  # larger turns of a long thing cost more steps (wrist speed limit) than they save
LOOK_MARGIN = float(os.environ.get("RDSK_COL_LOOK_MARGIN", "0.3"))  # kind margin (per view) under which a thing is looked at closely
SURVEY_AT = (0.12, -0.08)


def parse(text):
    """Instruction -> [(kind phrase, position 0 left / 1 middle / 2 right, container noun)]."""
    out = []
    for m in SPEC.finditer(" ".join(str(text).split())):
        kind = m.group("kind").strip()
        kind = re.sub(r"^(?:(?:and|then|put|place|move|the|all)\s+)+", "", kind, flags=re.I).strip()
        if kind:
            out.append((kind, POS_WORDS[m.group("pos").lower()], m.group("cont").lower()))
    return out


@dataclass
class Job:
    thing: P.Thing
    est: object  # present estimate of the thing
    kind: int
    arm: int
    relay: bool = False  # set the thing down on a relay spot for the other arm (instead of into its container)
    ready: bool = True
    state: str = "todo"  # todo / doing / done / failed
    tries: int = 0
    base_views: list = field(default_factory=list)
    order: float = 0.0
    track: bool = False  # set down on a relay spot: find it with one close look before the grasp
    not_before: int = 0  # not to be started before this control step (a relay that found no free spot waits)
    spot: object = None  # the relay spot it lies on (freed when it is taken from there)


@dataclass
class State:
    kinds: list
    where: list
    conts: list  # Container by position 0/1/2 (None where not found)
    jobs: list = field(default_factory=list)
    lanes: A.Lanes = field(default_factory=A.Lanes)
    used_slots: dict = field(default_factory=dict)
    relay_spots: list = field(default_factory=list)
    reach_cache: dict = field(default_factory=dict)
    obstacles: list = field(default_factory=list)  # [(Thing, points)]
    skipped: list = field(default_factory=list)  # where things no named kind claims were seen (not looked at again)
    bad: list = field(default_factory=list)  # grasps [(position, heading)] that missed, slipped or lost their thing
    cont_text: str = "container"  # the container noun of the instruction


# ------------------------------------------------------------------------------------------------------------------------- survey


def _survey_q(rig, q_now):
    out = []
    for arm in (0, 1):
        s = -1.0 if arm == 0 else 1.0
        got = rig.solve_view(arm, np.array([s * SURVEY_CAM[0], SURVEY_CAM[1], SURVEY_CAM[2]]), np.array([s * SURVEY_AT[0], SURVEY_AT[1], TZ]), q_now[arm])
        out.append(None if got is None else got[0])
    return out


def survey(ctx):
    """Both wrist cameras to the survey viewpoints (the arms also leave the head camera's view of the table). -> images [head, left, right]."""
    if "survey_q" not in ctx.mem:
        ctx.mem["survey_q"] = yield from ctx.call(_survey_q, ctx.rig, ctx.q.clone(), pool="cpu")
    qs = ctx.mem["survey_q"]
    ms = {}
    for a in (0, 1):
        goal = qs[a] if qs[a] is not None else ctx.shell.q_wide[a]
        ms[a] = JointMove(goal, 1.0, v=0.15, tol=0.02, cap=60, what="survey")
    yield from ctx.run(ms, "survey")
    yield from ctx.steps(3)
    head = P.Img("cam_head", ctx.head, ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q), 8000)
    imgs = [head, A.wrist_img(ctx, 0), A.wrist_img(ctx, 1)]
    if ctx.shell.hook:
        for a in (0, 1):
            ctx.shell.hook("look", ctx, {"rgb": imgs[1 + a].rgb, "cam": imgs[1 + a].cam, "view": None, "kind": "survey", "arm": a})
    return imgs


# ------------------------------------------------------------------------------------------------------------------------- planning


def _reach(ctx, st, arm, xy):
    key = (arm, round(float(xy[0]), 2), round(float(xy[1]), 2))
    if key not in st.reach_cache:
        st.reach_cache[key] = A.reachable(ctx.arms, arm, xy)
    return st.reach_cache[key]


def _dest_point(c: P.Container):
    """Where a hand comes to a container from the robot's side: its centre moved a fifth of its short side towards the robot."""
    _, v = c.axes()
    if v[1] > 0:
        v = -v
    return c.centre + 0.2 * c.size[1] * v


def _arms_for(ctx, st, kind):
    """Arms that reach the container of `kind`, best first."""
    c = st.conts[st.where[kind]] if 0 <= kind < len(st.where) else None
    if c is None:
        return []
    p = _dest_point(c)
    n = [(_reach(ctx, st, a, p), a) for a in (0, 1)]
    return [a for k, a in sorted(n, reverse=True) if k >= 2]


def assign(ctx, st, thing, est, base_views):
    """A job for a thing: the arm that reaches its container and the thing; else a relay by an arm that reaches the thing."""
    xy = np.asarray(est.centre, dtype=np.float64)
    near = [a for a in (0, 1) if _reach(ctx, st, a, xy) >= 3]
    if not near:  # nothing the robot can act on (off the reachable table: often its own parts or the table's edge)
        return None
    if thing.kind < 0:  # kind not decided yet: the arm on its side looks first
        arm = 0 if xy[0] < 0 else 1
        if arm not in near:
            arm = near[0]
        return Job(thing, est, -1, arm, base_views=list(base_views))
    serve = _arms_for(ctx, st, thing.kind)
    if not serve:
        return None
    both = [a for a in serve if a in near]
    if both:
        if len(both) == 2:  # a container both arms reach (the middle one): the arm on the thing's side
            arm = 0 if xy[0] < 0 else 1
        else:
            arm = both[0]
        return Job(thing, est, thing.kind, arm, base_views=list(base_views))
    if near:
        return Job(thing, est, thing.kind, near[0], relay=True, base_views=list(base_views))
    return None


def plan_jobs(ctx, st, things):
    for t in things:
        if any(np.hypot(*(np.asarray(t.est.centre) - p)) < 0.03 for p in st.skipped):
            continue
        j = assign(ctx, st, t, t.est, t.views)
        if j is None:
            ctx.note("no arm for thing", np.round(t.est.centre, 3).tolist(), "kind", t.kind)
            continue
        st.jobs.append(j)
    _order(st)


def _order(st):
    """Each arm: relays first (the other arm waits for them); the left arm then works at the middle while the right one works at its
    outer side, and the other way round later, so that both hands are rarely at the middle at once."""
    for j in st.jobs:
        if j.state != "todo":
            continue
        c = st.conts[st.where[j.kind]] if j.kind >= 0 else None
        mid = c is not None and abs(c.centre[0]) < 0.12
        x = float(j.est.centre[0])
        if j.relay:
            j.order = -10.0
        elif j.arm == 0:
            j.order = (0.0 if mid else 1.0) + 0.1 * (x + 0.5)
        else:
            j.order = (1.0 if mid else 0.0) - 0.1 * (x - 0.5)


# ------------------------------------------------------------------------------------------------------------------------- one job


def _slots(st, kind, arm, long_thing=False, turned=False):
    """Release points in the container of `kind`, best first: along its long side (the half on the arm's side first), a little towards
    the robot (easier to reach). The spread stays well inside the walls even when the footprint was measured large (the head view
    alone over-sizes a box by a few cm). A long thing kept as grasped goes to the middle first (clear of the end walls); a long thing
    turned to lie across the container stays centred across it."""
    c = st.conts[st.where[kind]]
    u, v = c.axes()
    if u[0] < 0:
        u = -u
    if v[1] > 0:
        v = -v
    L, Sh = c.size
    side = -1.0 if arm == 0 else 1.0
    along = (0.0, 0.22, -0.22) if (long_thing and not turned) else (0.22, 0.0, -0.22)
    across = (0.0, 0.08) if turned else (0.12, 0.25)
    offs = [(side * a_, b_) for a_ in along for b_ in across]
    used = st.used_slots.setdefault(st.where[kind], [])
    pts = [c.centre + a_ * L * u + b_ * Sh * v for a_, b_ in offs]
    free = [p for p in pts if all(np.linalg.norm(p - q) > 0.05 for q in used)]
    return c, (free or pts)


def _obstacles(st, thing):
    P_ = [pts for t, pts in st.obstacles if t is not thing]
    return np.concatenate(P_) if P_ else None


def _other_mask(st, thing):
    m = None
    for t, _ in st.obstacles:
        if t is thing:
            continue
        m = t.mask.copy() if m is None else (m | t.mask)
    return m


def _pts(est, dest):
    """The stretch of table a job sweeps after the hand's present position: the thing, then the destination."""
    return [np.asarray(est.centre, dtype=np.float64)[:2], np.asarray(dest, dtype=np.float64)[:2]]


def _relay_spot(ctx, st, receiver):
    """A free spot on the table near the middle that both arms reach, on the GIVING arm's side of the middle (the giver then never
    comes far into the receiver's half while it works there), clear of every known thing and earlier relay spots."""
    taken = [np.asarray(t.est.centre) for t, _ in st.obstacles] + st.relay_spots
    s = 1.0 if receiver == 0 else -1.0
    for y in (-0.13, -0.18, -0.08, -0.23):
        for x in (0.05, 0.09, 0.01, 0.13, -0.03):
            p = np.array([s * x, y])
            if any(c is not None and c.contains(p, margin=0.04) for c in st.conts):
                continue
            if any(np.linalg.norm(p - q) < 0.08 for q in taken) or any(np.linalg.norm(p - q) < float(K.par(ctx, "relay_gap")) for q in st.relay_spots):
                continue
            if min(_reach(ctx, st, 0, p), _reach(ctx, st, 1, p)) >= 4:
                return p
    return None


def _job_dest(st, job):
    if job.relay:
        return np.array([0.05 if job.arm == 1 else -0.05, -0.13])
    if job.kind >= 0:
        c, pts = _slots(st, job.kind, job.arm, long_thing=job.est.size[0] > 0.085)
        return pts[0]
    return np.asarray(job.est.centre, dtype=np.float64)


def _dyaw(est, c):
    """Turn for a long thing so that it lies along the container's short side (several fit side by side, none against the end walls);
    0 for compact things or when the turn would be small."""
    if c is None or est.size[0] < 0.085 or est.size[0] < 1.6 * est.size[1] or est.size[0] > c.size[1] - 0.015:
        return 0.0
    d = (c.yaw + math.pi / 2 - est.yaw + math.pi / 2) % math.pi - math.pi / 2
    return d if math.radians(20) < abs(d) <= math.radians(MAX_TURN_DEG) else 0.0


def _reach_fn(ref, p, carry, release, dyaw=0.0):
    """reach for skills.pick: the carry and release TCP poses over p for a grasp at TCP pos. Unturned: reach(pos) -> positions (the
    grasp's rotation). Turned by dyaw: reach(pos, R) -> (position, Rz(dyaw) @ R), so the turned placement is solved in the same IK
    batch as the grasp (grasp.plan_pick)."""
    if not dyaw:
        def reach(pos):
            off = pos[:2] - ref
            return [np.r_[p + off, carry + pos[2] - TZ], np.r_[p + off, release + pos[2] - TZ]]

        return reach
    c, s_ = math.cos(dyaw), math.sin(dyaw)
    Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])

    def reach_turned(pos, R):
        off = Rz[:2, :2] @ (pos[:2] - ref)
        R2 = Rz @ R
        return [(np.r_[p + off, carry + pos[2] - TZ], R2), (np.r_[p + off, release + pos[2] - TZ], R2)]

    return reach_turned


MILD_TILTS = tuple(math.radians(v) for v in (0, 15, -15, 30, -30))
WIDE_CW = 0.055


def _grasp_passes(cands, wide_cw=WIDE_CW, wide_cost=0.03, tiers=0):
    """Grasp candidate lists to try one after the other: first with the hand leaning at most 30 deg and grasps across a wide part
    charged (held-out and official V1R, 1077 grasps: leans of 45-60 deg held 67 % to the basket against 89 % for <= 15 deg, and
    contact widths over 5.5 cm slipped more), then the planner's full lean range if nothing else reaches the destination."""
    mild = []
    for g in cands:
        g2 = replace(g, tilts=g.tilts or (() if g.side else MILD_TILTS), cost=g.cost + (wide_cost if g.cw > wide_cw else 0.0), info=dict(g.info))
        mild.append(g2)
    full = [replace(g, info=dict(g.info)) for g in cands]
    if tiers:
        # grasps across a narrow part first, with the hand nearly upright, then leaning up to 30 deg (0.45 kg things held across
        # more than 6.5 cm or with the hand leaning 30 deg turned in the fingers and slid out 2-3 times as often)
        narrow = [g for g in cands if not g.side and not g.tilts and g.cw <= wide_cw]
        out = []
        for tilts in (MILD_TILTS[:3], MILD_TILTS):
            if narrow:
                out.append([replace(g, tilts=tilts, info=dict(g.info)) for g in narrow])
        return out + [mild, full]
    return [mild, full]


def grasp_for(ctx, est, arm, targets, other, obst, avoid=(), failed=None, accept=None):
    """Plan and run a grasp of the thing of `est` that also reaches one of `targets` [(container, point, carry height, release height,
    turn)]: the planning passes one after the other, each over the targets (and, with free_turn, over further turns of the thing on
    the way for the first targets). A grasp in `avoid` is planned again only when nothing else can be planned.
    -> (skills.Held or None, the target it reaches, whether a grasp was tried)."""
    ref = np.asarray(est.centre, dtype=np.float64)
    base = yield from ctx.call(G.candidates, est, pool="cpu")
    passes = _grasp_passes(base, float(K.par(ctx, "wide_cw")), float(K.par(ctx, "wide_cost")), int(K.par(ctx, "tiers")))
    turns = tuple(math.radians(v) for v in K.TURNS) if K.par(ctx, "free_turn") else ()
    for avoid_now in ([list(avoid), []] if avoid else [[]]):
        for cands in passes:
            for k, (c, p, carry, release, dy0) in enumerate(targets):
                for dy in (dy0,) + (turns if (k < 2 and not dy0) else ()):
                    reach = _reach_fn(ref, p, carry, release, dy)
                    n0 = len(ctx.log)
                    held = yield from A.pick(ctx, est, arm, lift=carry - TZ, retries=int(K.par(ctx, "pick_retries")), other_mask=other, obstacles=obst, reach=reach,
                                             v_move=0.16, v_lift=0.012, cands=cands, avoid=avoid_now, failed=failed, accept=accept)
                    if held is not None:
                        return held, (c, p, carry, release, dy), True
                    if any(len(e) > 1 and e[1] == "pick:" for e in ctx.log[n0:]):
                        return None, None, True  # it tried and missed or dropped it: the thing may have moved
    return None, None, False


def _prompts(st, kind):
    return [t for t, _ in P.kind_prompts(st.kinds[kind])] if kind >= 0 else [P.GENERIC]


def _needs_look(job):
    """The survey's three-view estimate is enough for a confident thing; look closely when the kind is in doubt, when fewer views
    saw it or no view bounded its height, or when it may have moved since (a failed try)."""
    t = job.thing
    return (job.kind < 0 or t.n_views < 3 or t.margin < LOOK_MARGIN or job.tries > 1 or not job.base_views
            or float(getattr(job.est, "height_seen", 1.0)) < 1.0)


def do_job(ctx, st, job, arm):
    """Look (if needed), grasp, carry, release for one job with `arm`.
    -> 'done', 'relayed', 'slipped', 'moved' (now in the other arm's list), 'retry', 'wait', 'skip', 'failed'."""
    thing = job.thing
    est = job.est
    kinds = st.kinds
    # phase 1 (look, grasp, lift): the stretch from the hand to the thing; phase 2 (carry, release) is declared once it is held
    ok = yield from A.wait_lane(ctx, arm, st.lanes, [np.asarray(est.centre, dtype=np.float64)[:2]])
    if not ok:
        return "wait"
    obst = _obstacles(st, thing)
    # 1. where it is now and what it is
    if job.track:  # set down on a relay spot by the other arm: its measured shape where it was set down (a close tracking look
        # registered the outline in only 2 of 6 held-out relays and the set-down shape was grasped every time); or, with
        # relay_look, where the survey view finds it now (it can have rolled or been set down askew)
        if K.par(ctx, "relay_look") and job.tries == 1:
            seen = yield from relook(ctx, st, arm, job)
            if seen is not None:
                est = seen
                job.est = est
    elif _needs_look(job):
        est2, ks, linfo = yield from A.look(ctx, arm, est, kinds, job.base_views, LOOKS, obstacles=obst)
        ctx.note("look", arm, linfo)
        if est2 is not None:
            est = est2
            job.est = est
        if float(getattr(est, "height_seen", 1.0)) <= 0.0:  # no view bounded its height: no grasp from a guessed height; again later
            ctx.note("height not measured", arm, np.round(est.centre, 3).tolist())
            return "retry"
        # a close look sees the thing large and sharp: its kind scores count twice
        n_close = sum(1 for li in linfo.get("looks", []) if li.get("scores") is not None and any(li["scores"]))
        scores = thing.scores + CLOSE_W * ks
        n = thing.n_views + CLOSE_W * n_close
        best = int(np.argmax(scores))
        kind = best if scores[best] / max(n, 1) >= 0.08 else -1
        if kind != job.kind:
            ctx.note("kind", arm, "was", job.kind, "now", kind, [round(float(x), 3) for x in scores])
        if kind < 0:
            st.lanes.set(arm, [A.hand_xy(ctx, arm)])
            st.skipped.append(np.asarray(est.centre, dtype=np.float64))
            return "skip"
        if kind != job.kind:
            thing.kind = kind
            new = assign(ctx, st, thing, est, est.views)
            if new is None:
                return "skip"
            job.kind, job.relay, job.arm = new.kind, new.relay, new.arm
            if job.arm != arm:
                st.lanes.set(arm, [A.hand_xy(ctx, arm)])
                job.base_views = list(est.views)
                return "moved"
    # 2. grasp with a destination the hand can also reach
    other = _other_mask(st, thing)
    if job.relay:
        spot = _relay_spot(ctx, st, 1 - arm)
        if spot is None:
            return "later" if K.par(ctx, "relay_defer") else "failed"
        if K.par(ctx, "relay_hold"):
            st.relay_spots.append(spot)  # taken from now on: the other arm may be choosing its own spot in this very step
        targets = [(None, spot, TZ + 0.09, TZ + 0.004, 0.0)]
    else:
        c = st.conts[st.where[job.kind]]
        dy = _dyaw(est, c)
        targets = []
        if dy:  # a long thing turned to lie across the container first; as grasped if no grasp allows the turn
            _, pts = _slots(st, job.kind, arm, long_thing=True, turned=True)
            targets += [(c, p, c.rim_z + CLEAR, c.rim_z - 0.02, dy) for p in pts[:3]]
        _, pts = _slots(st, job.kind, arm, long_thing=est.size[0] > 0.085)
        targets += [(c, p, c.rim_z + CLEAR, c.rim_z - 0.02, 0.0) for p in pts]
    ref = np.asarray(est.centre, dtype=np.float64)
    avoid = [u for u in st.bad if float(np.linalg.norm(u[0][:2] - ref[:2])) < 0.10] if K.par(ctx, "avoid_bad") else []
    failed = []
    accept = A.clear_of(st.conts, float(K.par(ctx, "cont_shrink"))) if K.par(ctx, "cont_clear") else None
    held, target, tried = yield from grasp_for(ctx, est, arm, targets, other, obst, avoid, failed, accept)
    st.bad.extend(failed)
    if held is None:
        why = "missed" if tried else "no plan"
        ctx.note("job failed", arm, why, np.round(est.centre, 3).tolist())
        if job.relay:  # nothing will be set down on the spot this job had taken
            st.relay_spots = [q for q in st.relay_spots if q is not targets[0][1]]
        if why == "no plan" and not job.relay:
            o = 1 - arm
            if _reach(ctx, st, o, est.centre) >= 3 and o in _arms_for(ctx, st, job.kind):
                job.arm = o
                job.base_views = list(est.views) if est.views else job.base_views
                return "moved"
            if o in _arms_for(ctx, st, job.kind) and _relay_spot(ctx, st, o) is not None:
                job.relay = True
                return "retry"
            if K.par(ctx, "relay_back") and not job.track and _reach(ctx, st, o, est.centre) >= 3 and _relay_spot(ctx, st, arm) is not None:
                # this arm serves the container but has no grasp here: the other arm sets the thing down where this one reaches it better
                job.arm, job.relay = o, True
                job.base_views = list(est.views) if est.views else job.base_views
                return "moved"
        if why == "missed" and K.par(ctx, "miss_refind"):  # it has moved or the shape was off: look at the table again, not at the old place
            st.obstacles = [(t, pts) for t, pts in st.obstacles if t is not thing]
            return "lost"
        if why == "missed" and job.tries < 2:  # it may have moved or the shape was off: once more, after a close look
            return "retry"
        return "failed"
    # 3. carry above the rim, lower in, let go (turning a long thing to lie across the container)
    c, p, carry, release, dyaw = target
    if job.spot is not None:  # taken from its relay spot: the spot is free again
        st.relay_spots = [q for q in st.relay_spots if q is not job.spot]
        job.spot = None
    st.lanes.set(arm, [A.hand_xy(ctx, arm)])
    if K.par(ctx, "empty_check") and A.hand_empty(ctx, held):  # it left the hand right after the lift: nothing to carry
        ctx.note("lost before the carry", arm, round(float(ctx.grip[arm]), 3))
        yield from A.open_hand(ctx, arm)
        st.bad.append((np.asarray(held.plan.g.pos, dtype=np.float64).copy(), float(held.plan.g.ang)))
        if job.relay:
            st.relay_spots = [q for q in st.relay_spots if q is not p]
        st.obstacles = [(t, pts) for t, pts in st.obstacles if t is not thing]
        return "slipped"
    yield from A.wait_lane(ctx, arm, st.lanes, [p], max_steps=600, holding=True)  # phase 2: hold the thing up until the way is clear
    small = est.size[0] * est.size[1] * max(est.height, 0.005) < SMALL_VOL  # a flat bar, a watch: light, carried faster
    how = yield from A.carry(ctx, held, p, carry, release, ref_xy=ref, dyaw=dyaw, v=0.014 if small else 0.012, lim=0.05 if small else 0.035)
    st.lanes.set(arm, [A.hand_xy(ctx, arm)])
    # out of the hand while being lowered into the container = let go a little early, it is in; elsewhere on the way it fell:
    # the next survey finds it
    if how == "slipped" or (how == "slipped_low" and job.relay):
        st.bad.append((np.asarray(held.plan.g.pos, dtype=np.float64).copy(), float(held.plan.g.ang)))
        if job.relay:
            st.relay_spots = [q for q in st.relay_spots if q is not p]
        ctx.note("lost on the way", arm, np.round(A.hand_xy(ctx, arm), 3).tolist())
        st.obstacles = [(t, pts) for t, pts in st.obstacles if t is not thing]
        return "slipped"
    if job.relay:
        d = p - ref
        moved = est.points.copy()
        moved[:, :2] += d
        est_r = O.summarise(moved, est.res, source=est.source + "+relayed", seen=est.height_seen, table_z=est.table_z)
        if not any(q is p for q in st.relay_spots):
            st.relay_spots.append(p)
        st.jobs.append(Job(thing, est_r, job.kind, 1 - arm, base_views=[], order=-5.0, track=True, spot=p))
        for i, (t, _) in enumerate(st.obstacles):
            if t is thing:
                st.obstacles[i] = (t, est_r.points[:: max(1, len(est_r.points) // 150)])
        ctx.note("relayed", arm, np.round(p, 3).tolist())
        return "relayed"
    st.used_slots.setdefault(st.where[job.kind], []).append(p)
    st.obstacles = [(t, pts) for t, pts in st.obstacles if t is not thing]
    ctx.note("placed", arm, "kind", job.kind, "in", st.where[job.kind], np.round(p, 3).tolist(), "turn", round(math.degrees(dyaw)))
    return "done"


def worker(ctx, st, arm):
    """One arm's loop over its jobs. Ends with the arm retreated out of the other's way."""
    idle = False
    o = 1 - arm
    while True:
        todo = [j for j in st.jobs if j.state == "todo" and j.arm == arm and j.ready and j.not_before <= ctx.t]
        later = any(j.state == "todo" and j.arm == arm and j.ready and j.not_before > ctx.t for j in st.jobs)
        pending_other = [j for j in st.jobs if j.state in ("todo", "doing") and j.arm != arm]
        # the other arm waits for a stretch this hand stands in and no job of this arm leads away from it: step aside first
        if st.lanes.want[o] is not None and st.lanes.lane[arm] is not None and st.lanes.blocks(arm, A.hand_xy(ctx, arm)):
            away = any(A.leads_away(ctx, arm, _pts(j.est, _job_dest(st, j))) and st.lanes.fits(arm, _pts(j.est, _job_dest(st, j)), st.lanes.want[o])
                       for j in todo)
            if not away:
                yield from A.step_aside(ctx, arm, st.lanes)
        if (not todo and K.par(ctx, "steal") and any(j.state == "doing" and j.arm == o for j in st.jobs)
                and sum(1 for j in st.jobs if j.state == "todo" and j.arm == o) >= int(K.par(ctx, "steal"))):
            # nothing left for this arm while the other is busy and has more waiting: take one of its waiting jobs that this arm
            # can do as well (the thing within reach, a container this arm serves), the one farthest over on this arm's side
            mine = [j for j in st.jobs if j.state == "todo" and j.arm == o and j.ready and not j.relay and j.kind >= 0 and j.not_before <= ctx.t
                    and arm in _arms_for(ctx, st, j.kind) and _reach(ctx, st, arm, j.est.centre) >= 3]
            if mine:
                j = min(mine, key=lambda j: (j.tries, float(j.est.centre[0]) * (1.0 if arm == 0 else -1.0)))
                j.arm = arm
                ctx.note("took over", arm, np.round(j.est.centre, 3).tolist())
                continue
        if not todo:
            # the other arm may still hand something over (a relay): wait for it out of its way
            if later or any(j.relay for j in pending_other):
                if not idle:
                    yield from A.step_aside(ctx, arm, st.lanes)
                    idle = True
                yield
                continue
            break
        idle = False
        todo.sort(key=lambda j: (j.tries, j.order))
        here = A.hand_pts(ctx, arm)

        def ok_now(j):
            pts = [np.asarray(j.est.centre, dtype=np.float64)[:2]]
            mine = (pts if A.leads_away(ctx, arm, pts) else here + pts)
            return st.lanes.fits(arm, mine, st.lanes.lane[o]) and (st.lanes.want[o] is None or st.lanes.fits(arm, mine, st.lanes.want[o]))

        fit = [j for j in todo if ok_now(j)]
        job = (fit or todo)[0]
        ctx.note("job start", arm, "kind", job.kind, "relay", job.relay, "fits", bool(fit), "xy", np.round(job.est.centre, 3).tolist())
        job.state, job.tries = "doing", job.tries + 1
        try:
            res = yield from do_job(ctx, st, job, arm)
        except Exception as e:  # noqa: BLE001  (a worker error, e.g. the GPU momentarily full: this job fails, the others go on)
            ctx.note("job error", arm, repr(e)[:200])
            res = "retry" if job.tries < 2 else "failed"
        ctx.note("job", arm, res, "t", ctx.t)
        hp = A.hand_pts(ctx, arm)
        if hp:
            st.lanes.set(arm, hp)
        else:
            st.lanes.drop(arm)
        if res in ("done", "relayed"):
            job.state = "done"
        elif res in ("slipped", "lost"):
            job.state = "lost"
            yield from refind(ctx, st, arm, job)
        elif res == "later":  # no free relay spot now: again when the table has changed
            job.state, job.tries, job.not_before = "todo", job.tries - 1, ctx.t + 50
        elif res in ("moved", "retry", "wait"):
            job.state = "todo" if job.tries < 3 else "failed"
        else:
            job.state = "failed"
        _order(st)
    if st.lanes.lane[arm] is not None or float((ctx.q[arm] - ctx.shell.q_wide[arm]).abs().max()) > 0.05:
        yield from A.step_aside(ctx, arm, st.lanes)
    st.lanes.drop(arm)
    return arm


def relook(ctx, st, arm, job, near=0.08):
    """The thing of `job` seen again from this arm's survey view and the head camera: its estimate now (the nearest thing within
    `near` of where it is believed to lie), or None."""
    if "survey_q" not in ctx.mem or ctx.mem["survey_q"][arm] is None:
        return None
    yield from ctx.run({arm: JointMove(ctx.mem["survey_q"][arm], 1.0, v=0.18, tol=0.02, cap=50, what="relook")}, "relook")
    yield from ctx.steps(2)
    head = P.Img("cam_head", ctx.head, ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q), 8000)
    try:
        conts, things, info = yield from ctx.call(_perceive_job, [head, A.wrist_img(ctx, arm)], st.kinds, st.cont_text)
    except Exception as e:  # noqa: BLE001
        ctx.note("relook failed", repr(e)[:120])
        return None
    c0 = np.asarray(job.est.centre, dtype=np.float64)
    best = None
    for t in things:
        d = float(np.hypot(*(np.asarray(t.est.centre, dtype=np.float64) - c0)))
        if d <= near and (best is None or d < best[0]):
            best = (d, t)
    ctx.note("relook", arm, "things", len(things), "moved_mm", None if best is None else round(1000 * best[0]))
    if best is None:
        return None
    job.base_views = list(best[1].views)
    return best[1].est


def refind(ctx, st, arm, job, near=0.30):
    """A thing slipped out of the hand on the way: this arm's wrist camera back to its survey view, a fresh head image, the same
    perception; things of the named kinds within `near` of where it slipped that no pending job knows become new jobs (the other arm
    keeps working). Costs ~20 steps instead of waiting for the end-of-round survey, which often never comes in time."""
    if "survey_q" not in ctx.mem or ctx.mem["survey_q"][arm] is None:
        return
    slip_xy = A.hand_xy(ctx, arm)
    st.lanes.set(arm, [slip_xy])
    yield from ctx.run({arm: JointMove(ctx.mem["survey_q"][arm], 1.0, v=0.18, tol=0.02, cap=50, what="refind")}, "refind")
    st.lanes.drop(arm)
    yield from ctx.steps(2)
    head = P.Img("cam_head", ctx.head, ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q), 8000)
    try:
        conts, things, info = yield from ctx.call(_perceive_job, [head, A.wrist_img(ctx, arm)], st.kinds, st.cont_text)
    except Exception as e:  # noqa: BLE001
        ctx.note("refind failed", repr(e)[:120])
        return
    keep = bool(K.par(ctx, "refind_keep"))
    known = [(np.asarray(j.est.centre), 0.08 if (keep and j.track) else 0.04) for j in st.jobs if j.state in ("todo", "doing")]
    fresh = [t for t in things if np.hypot(*(np.asarray(t.est.centre) - slip_xy)) <= near
             and not any(np.hypot(*(np.asarray(t.est.centre) - k)) < r for k, r in known)]
    if keep and job.kind >= 0 and fresh:
        # the thing nearest to where it was lost is that thing: it keeps the kind the survey (three views) gave it, not the kind
        # of this look (two views)
        t0 = min(fresh, key=lambda t: float(np.hypot(*(np.asarray(t.est.centre) - slip_xy))))
        if float(np.hypot(*(np.asarray(t0.est.centre) - slip_xy))) <= 0.15:
            t0.kind = job.kind
    new = 0
    for t in fresh:
        c = np.asarray(t.est.centre)
        if t.kind < 0:
            continue
        j = assign(ctx, st, t, t.est, t.views)
        if j is not None:
            j.order = 6.0 if (keep and sum(1 for u in st.bad if float(np.linalg.norm(u[0][:2] - c)) < 0.08) >= 2) else -3.0
            st.jobs.append(j)
            st.obstacles.append((t, t.est.points[:: max(1, len(t.est.points) // 150)]))
            new += 1
    ctx.note("refind", arm, "things", len(things), "new jobs", new, np.round(slip_xy, 3).tolist())


# ------------------------------------------------------------------------------------------------------------------------- script


def _perceive_job(imgs, kinds, cont_text):
    try:
        return P.perceive(imgs, kinds, cont_text)
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # give back what this process cached before the next try
        raise


def _perceive(ctx, st, imgs, kinds, cont_text, tries=8, wait=25):
    """The scene from one set of images. A worker error (official V1R seed 1: a shared GPU momentarily full, CUDA out of memory, 10 of
    50 episodes ended there) is retried `wait` steps later, up to `tries` times."""
    for k in range(tries):
        try:
            conts, things, info = yield from ctx.call(_perceive_job, imgs, kinds, cont_text)
            break
        except Exception as e:  # noqa: BLE001
            ctx.note("perceive failed", k, repr(e)[:200])
            if k == tries - 1:
                raise
            yield from ctx.steps(wait)
    ctx.note("perceive", info)
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": imgs[0].rgb, "found": [S.Found(float(t.scores.max()), t.mask, str(t.kind), t.xy) for t in things], "prompts": kinds})
        for t in things:
            ctx.shell.hook("estimate", ctx, {"est": t.est, "found": None})
    return conts, things


def _by_position(conts):
    """Containers seen, left to right -> [left, middle, right] (None where it cannot be told)."""
    if len(conts) >= 3:
        left, right = conts[0], conts[-1]
        mid_x = 0.5 * (left.centre[0] + right.centre[0])
        middle = min(conts[1:-1], key=lambda c: abs(c.centre[0] - mid_x))
        return [left, middle, right]
    if len(conts) == 2:
        return [conts[0], None, conts[1]]
    return [None, None, None]


@script(r"put (?P<spec>.+? objects? into the (?:left|middle|center|centre|right) (?:basket|bin|box|container|tray)\b.*)")
def sort_into_named_containers(ctx, spec):
    plan = parse(ctx.instruction)
    ctx.note("plan", plan)
    if not plan:
        ctx.result["fail"] = "no kinds in the instruction"
        yield from S.hold(ctx)
    kinds = [k for k, _, _ in plan]
    where = [p for _, p, _ in plan]
    cont_text = plan[0][2]
    W = {"st": None, "tried": [], "rounds": 0}  # state, [(xy, surveys whose jobs took a thing from there)]

    def look_plan(ctx):
        """The script's own check: a survey; containers by position; jobs for the things of the named kinds still on the table (a place
        things have been taken from in K.par('rounds') surveys' jobs is left alone). -> (containers seen, [new jobs])."""
        imgs = yield from survey(ctx)
        conts, things = yield from _perceive(ctx, W["st"], imgs, kinds, cont_text)
        by_pos = _by_position(conts)
        st = W["st"]
        if st is None:
            st = W["st"] = State(kinds, where, by_pos, cont_text=cont_text)
        else:
            for k in range(3):  # keep the first measurement of a container unless it was not found then
                st.conts[k] = st.conts[k] or by_pos[k]
            st.jobs = [j for j in st.jobs if j.state == "done"]
            st.lanes = A.Lanes()
        st.obstacles = [(t, t.est.points[:: max(1, len(t.est.points) // 150)]) for t in things]
        n_before = len(st.jobs)
        plan_jobs(ctx, st, things)
        new = st.jobs[n_before:]
        gone = [j for j in new if any(np.hypot(*(np.asarray(j.est.centre)[:2] - p)) < 0.04 and n >= int(K.par(ctx, "rounds")) for p, n in W["tried"])]
        if gone:
            ctx.note("left alone: taken from there in", int(K.par(ctx, "rounds")), "surveys", [np.round(j.est.centre, 3).tolist() for j in gone])
            st.jobs = st.jobs[:n_before] + [j for j in new if j not in gone]
            new = [j for j in new if j not in gone]
        ctx.result[f"round{W['rounds']}"] = {"containers": len(conts), "things": len(things), "jobs": len(new), "kinds": [int(t.kind) for t in things]}
        W["rounds"] += 1
        need = {p for p in where}
        seen = all(st.conts[p] is not None for p in need)
        return seen, new

    def check(ctx):
        seen, new = yield from look_plan(ctx)
        if ctx.shell.hook:  # development: where everything really is when the check decides
            ctx.shell.hook("all", ctx, {"tag": "check " + ("done" if seen and not new else "not done")})
        if not seen:  # a container the instruction names was not found: no verdict from this look
            return False, None
        return (not new), new

    def repair(ctx, new):
        if not new:  # nothing to do from this look (a container not seen): look again later
            return False
        for j in new:
            p = np.asarray(j.est.centre, dtype=np.float64)[:2]
            for k, (q, n) in enumerate(W["tried"]):
                if np.hypot(*(p - q)) < 0.04:
                    W["tried"][k] = (q, n + 1)
                    break
            else:
                W["tried"].append((p, 1))
        st = W["st"]
        yield from ctx.parallel(worker(ctx, st, 0), worker(ctx, st, 1))
        ctx.result["done"] = sum(j.state == "done" and not j.relay for j in st.jobs)
        ctx.result["failed"] = sum(j.state == "failed" for j in st.jobs)
        return True

    yield from S.work_until_done(ctx, check, repair)
