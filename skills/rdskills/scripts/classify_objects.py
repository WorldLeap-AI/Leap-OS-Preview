"""'Sort the objects by category into the three baskets.' (classify_objects): the instruction names neither the categories nor which
basket takes which, so the robot decides both from what it sees.

1. Look: both hands out of the head camera's view, one head image (and the two wrist images at that pose).
2. Containers: SAM 3 with the instruction's container noun and generic container words, the N most likely (N = the number word);
   their footprint and rim from the head mask, the monocular height and the wrist images (they look over the far table).
3. Objects: every other thing on the table, outside the containers; a 0-step coarse shape each (head cone at the monocular height).
4. By category: each object described by a generic vocabulary of tabletop things (SAM 3 word scores), the exact partition of the
   objects into N groups by that description (_classify_objects_group.py). Nothing names or lists this scene's categories.
5. Group -> container: every one-to-one map is a right answer, so the one with the least two-arm work. Each arm puts things only into the
   containers it reaches (robot model); an object only the other arm can bring there is set down on a relay spot in the middle first.
6. Both arms at once (ctx.parallel); the middle of the table is a station one arm holds at a time.
7. Look again for anything left on the table; it joins its most similar group. Both hands home.
"""

from __future__ import annotations

import math

import numpy as np

from .. import calib, grasp as G, skills as S
from ..cameras import robot_mask
from ..ground import script
from ..kin import hand_rot
from ..motion import Grip, safe_joint_move
from . import _classify_objects_group as CG
from . import _classify_objects_place as CP

TZ = calib.TABLE_Z
NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}
MID = 0.14  # |x| below this (table middle) is a station: one arm there at a time
JOB_STEPS = 140  # a pick + put-in takes at least about this many control steps (then: the mean of this episode's jobs)
HOME_STEPS = 42  # both hands home from anywhere (retreat + home)
BUDGET = 1095  # control steps the script plans to finish within (the hands must be home by then): a job starts only if it can end in time
LOST_READ = 0.008  # gripper reading of fingers closed on nothing


class Plan:
    """What the script knows and still has to do (shared by the two arms' sub-scripts)."""

    def __init__(self, boxes, objs, sig, groups, gmap):
        self.boxes, self.objs, self.sig, self.groups, self.gmap = boxes, objs, sig, groups, gmap
        self.queue = {0: [], 1: []}
        self.expect = {0: 0, 1: 0}  # relayed objects an arm still waits for
        self.filled = [0] * len(boxes)
        self.count = [0] * len(boxes)
        self.mid_q = []  # arms waiting for the middle station, first come first served
        self.job_steps = []  # how long jobs took (control steps): when there is no time for one more

    def job_time(self):
        return max(JOB_STEPS, float(np.mean(self.job_steps[-6:]))) if self.job_steps else JOB_STEPS

    def add(self, i, b, a, relay):
        o = self.objs[i]
        o.update(box=b, arm=a, relay=relay)
        self.count[b] += 1
        pick_mid = abs(float(o["est"].centre[0])) < MID
        if relay:  # the arm on the object's side sets it down in the middle; arm `a` takes it from there
            self.queue[1 - a].append({"i": i, "stage": "out", "to": a, "pick_mid": pick_mid, "place_mid": True, "mid": True})
            self.expect[a] += 1
        else:
            place_mid = abs(float(self.boxes[b].centre[0])) < MID
            self.queue[a].append({"i": i, "stage": "direct", "pick_mid": pick_mid, "place_mid": place_mid, "mid": pick_mid or place_mid})

    def order(self):
        for a in (0, 1):  # relays out first (the other arm waits for them), away from the middle first (it stays free longer), easy things before bulky ones
            self.queue[a].sort(key=lambda j: (j["stage"] != "out", j["mid"], _bulky(self.objs[j["i"]]["est"]), -abs(float(self.objs[j["i"]]["est"].centre[0]))))

    def take(self, ctx, a):
        q = self.queue[a]
        if not q:
            return None
        if not ctx.ws.free("mid", a) or (1 - a) in self.mid_q:  # the other arm is in the middle or waits for it: work elsewhere first
            for j in q:
                if not j["mid"]:
                    q.remove(j)
                    return j
            return "wait"
        return q.pop(0)


def _found(c):
    s, m, p, xy = c
    return S.Found(float(s), m, p, np.asarray(xy, dtype=np.float64))


def _look(ctx, noun, k):
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    view = yield from ctx.call(CG.look_job, ctx.head, rgb, rm, [noun], k)
    if ctx.shell.hook:  # development records (images and masks of this look); never changes behaviour
        ctx.shell.hook("see", ctx, {"rgb": rgb, "found": [_found(c) for c in view["containers"] + view["objects"]], "prompts": [noun]})
        for a in (0, 1):
            ctx.shell.hook("look", ctx, {"rgb": ctx.rgb(S.WR[a]).copy(), "cam": ctx.wrist_cam(a), "view": None, "kind": "wide", "arm": a})
    ctx.note("look", {"containers": [[round(float(c[3][0]), 3), round(float(c[3][1]), 3)] for c in view["containers"]],
                      "objects": [[round(float(o[3][0]), 3), round(float(o[3][1]), 3)] for o in view["objects"]],
                      "groups": view["groups"].tolist(), "tops": view["tops"], "info": view["info"]})
    return view


def survey(ctx, noun, k):
    """Look, measure the containers and the objects, group the objects, plan who does what. -> Plan or None."""
    yield from S.observe_pose(ctx)
    yield from S.scene(ctx)  # the monocular depth map for the coarse shapes, and everything's coarse shape for arm clearance
    view = yield from _look(ctx, noun, k)
    conts, objs = view["containers"], view["objects"]
    if not conts or not objs:
        ctx.result["fail"] = "no containers" if not conts else "no objects"
        return None
    cf = [_found(c) for c in conts]
    c_ests = yield from S.estimate_all(ctx, cf, prompts=[noun] + CG.CONTAINER_WORDS, use_wrists=True)
    boxes = [CP.box_of(e) for e in c_ests]
    ctx.note("containers", [{"c": np.round(b.centre, 3).tolist(), "yaw_deg": round(math.degrees(b.yaw), 1), "size": [round(b.long, 3), round(b.short, 3)],
                             "rim": round(b.rim, 3), **b.info} for b in boxes])
    of = [_found(o) for o in objs]
    o_ests = yield from S.estimate_all(ctx, of)
    groups = view["groups"]
    kk = len(set(groups.tolist()))
    if len(boxes) < kk:  # fewer containers seen than groups: group into as many as there are
        groups, _ = CG.partition(CG.normalise(view["sig"]), len(boxes))
        kk = len(boxes)
    items = []
    for f, e, t in zip(of, o_ests, view["tops"]):
        items.append({"found": f, "est": e, "tops": t, "tries": 0, "done": False})
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": np.array(e.centre)})  # development: the log gets the true object beside it
    gmap, jobs = CP.plan_jobs([np.array(e.centre) for e in o_ests], groups, boxes, kk)
    plan = Plan(boxes, items, view["sig"], groups, gmap)
    for i, b, a, relay in jobs:
        plan.add(i, b, a, relay)
    plan.order()
    ctx.note("coarse", [[round(e.size[0], 3), round(e.size[1], 3), round(e.height, 3), int(_bulky(e))] for e in o_ests])
    ctx.note("plan", {"map": gmap, "jobs": [(i, b, a, int(r)) for i, b, a, r in jobs], "queues": {a: [(j["i"], j["stage"]) for j in plan.queue[a]] for a in (0, 1)}})
    return plan


def _heavy(est):
    """Big things are carried slowly (a bulky object slides in two fingers when the hand speeds up): by volume, no mass is known."""
    return est.size[0] * est.size[1] * max(est.height, 0.01) > 1.5e-4


def _low_grasps(est, n=12, frac=0.45):
    """Grasp candidates for a perceived shape, with the fingertips moved down on tall things: a top grasp whose fingertips sit above
    `frac` of the object's height also comes as a lower copy (fingertips at that height, the opening recomputed from the hull points in
    the finger columns), ranked first. Pads on the top of a lying figurine or a car's roof slide off, and the perceived height can be
    1-2 cm high, which puts the pads on the very top."""
    from dataclasses import replace

    from ..grasp_search import CLEAR, FINGER_HALF, FINGER_LEN, OPEN_GAP, TIP

    cands = G.candidates(est, n=n)
    lim = frac * float(est.height)
    P = est.points
    out = []
    for g in cands:
        if g.side or g.zt <= lim + 0.004 or lim < 0.008:
            continue
        u = np.array([math.cos(g.ang), math.sin(g.ang)])
        v = np.array([-u[1], u[0]])
        d = P[:, :2] - g.pos[:2]
        pu, pv, h = d @ u, d @ v, P[:, 2] - est.table_z
        col = (np.abs(pv) < FINGER_HALF) & (h >= lim) & (h <= lim + FINGER_LEN)
        if col.sum() < 10:
            continue
        need = float(np.abs(pu[col]).max()) + CLEAR
        if need > OPEN_GAP / 2:
            continue
        out.append(replace(g, pos=np.array([g.pos[0], g.pos[1], est.table_z + lim + TIP]), zt=lim, half=max(g.half, need), cost=g.cost - 0.02,
                           info=dict(g.info, lowered=round(g.zt - lim, 3))))
    out += cands
    out.sort(key=lambda g: g.cost)
    return out


def _bulky(est):
    """Tall or wide things, for which the coarse head-only shape is not good enough to grasp: the head cone is inflated along the
    camera's view by about the object's height, and the monocular height runs up to 1-3 cm off (held-out: lying figurines and big toy
    cars were missed with it; pens, watches, small boxes were grasped fine)."""
    return est.height > 0.04 or est.size[1] > 0.065


def _long(est, box):
    return est.size[0] > 0.45 * (box.long - 0.04)


def _enter_mid(ctx, a, plan, max_steps=300):
    """Wait for the middle station (first come, first served) and take it. -> whether it got it."""
    if a not in plan.mid_q:
        plan.mid_q.append(a)
    for _ in range(max_steps):
        if plan.mid_q and plan.mid_q[0] == a and ctx.ws.claim(a, "mid"):
            plan.mid_q.remove(a)
            return True
        yield
    if a in plan.mid_q:
        plan.mid_q.remove(a)
    return False


def _side_q(ctx, a):
    """Joints with the hand above the arm's own side of the table (out of the middle, near the next things to pick)."""
    key = f"side_q{a}"
    if key not in ctx.mem:
        q, ok = ctx.arms.solve(a, ((-1.0 if a == 0 else 1.0) * 0.30, -0.20, TZ + 0.22), hand_rot(0.0), ctx.shell.q_wide[a], seeds=24, iters=60)
        ctx.mem[key] = q if ok else None
    return ctx.mem[key]


def _leave_mid(ctx, a):
    """Out of the middle (if the hand is there: to above its own side), then free the station."""
    if abs(float(S.tcp_xy(ctx, a)[0])) < MID + 0.06:
        q = _side_q(ctx, a)
        if q is None:
            yield from S.retreat(ctx, a)
        else:
            yield from ctx.run({a: safe_joint_move(ctx.arms, a, ctx.q[a], q, 1.0, via=ctx.shell.q_wide[a], v=0.15, tol=0.04, cap=40, what="to_side")}, "to_side")
    ctx.ws.release(a, "mid")


def do_job(ctx, a, job, plan):
    """One job for arm a: pick the object and put it into its container (or onto the relay spot for the other arm). The middle station
    is held only while the hand works there."""
    o = plan.objs[job["i"]]
    est = o["est"]
    prompts = list(o["tops"][:2]) + ["object"]
    in_mid = False
    if job["pick_mid"]:
        in_mid = yield from _enter_mid(ctx, a, plan)
        if not in_mid:
            plan.queue[a].append(job)
            return False
    _, other = S.obstacles_except(ctx, o["found"].mask)
    if job["stage"] == "in":  # it was set down on the relay spot: look where it lies now (a pen rolls 2-3 cm when let go)
        est, info = yield from S.track_estimate(ctx, est, a, prompts)
        ctx.note("relay in", info)
        other = None
    elif _bulky(est):  # the head cone of a tall thing is too wide along the view: a top look gives its real outline, a low look its height
        e2 = yield from S.inspect(ctx, o["found"], prompts, looks=("low", "top"), arm=a, only_arm=True, v=0.16)  # low: the height (a top look alone leaves it open)
        if e2 is not None and e2.ok:
            est = e2
            o["est"] = e2
    cands = yield from ctx.call(_low_grasps, est, pool="cpu")
    held = yield from S.pick(ctx, est, arm=a, only_arm=True, lift=0.06, retries=1, relook=prompts, other_mask=other, v_move=0.16, v_lift=0.014,
                             cands=cands, regrasp=_low_grasps)
    if held is not None and float(ctx.grip[a]) < LOST_READ:  # the reading fell to nothing on the way up: nothing in the hand
        ctx.note("job: lost after lift", job["i"], round(float(ctx.grip[a]), 3))
        yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
        held = None
    if held is None:
        o["tries"] += 1
        ctx.note("job: no grasp", job["i"], "tries", o["tries"])
        if o["tries"] < 2:
            plan.queue[a].append(dict(job))
        elif job["stage"] == "out":
            plan.expect[job["to"]] -= 1
        if in_mid:
            yield from _leave_mid(ctx, a)
        return False
    if job["place_mid"] and not in_mid:
        in_mid = yield from _enter_mid(ctx, a, plan, max_steps=400)  # holding the object, wait until the middle is free
    if job["stage"] == "out":
        spot = CP.relay_spot([p["est"].centre for p in plan.objs if not p["done"] and p is not o], 0.5 * est.size[0])
        yield from S.transport(ctx, held, spot, TZ + 0.06, TZ + 0.004, v=0.015, lim=0.06)
        o["est"] = _shifted(held.est, np.asarray(spot) - np.asarray(held.est.centre))
        plan.queue[job["to"]].append({"i": job["i"], "stage": "in", "pick_mid": True, "place_mid": False, "mid": True})
        plan.expect[job["to"]] -= 1
        ctx.note("relay out", job["i"], np.round(spot, 3).tolist())
    else:
        b = o["box"]
        box = plan.boxes[b]
        k = plan.filled[b]
        plan.filled[b] += 1
        target = CP.slot_xy(box, k, max(plan.count[b], k + 1), float(held.est.size[0]), float(held.est.size[1]))
        freed = []

        def out_of_middle():  # picked in the middle, put into a side container: the middle is free once the hand is over it
            if in_mid and not job["place_mid"]:
                ctx.ws.release(a, "mid")
                freed.append(True)

        put = yield from CP.put_in(ctx, held, box, target, align=_long(held.est, box), heavy=_heavy(held.est), after_carry=out_of_middle)
        if freed:
            in_mid = False
        if put["slipped"] is None:
            o["done"] = True
        else:
            yield from _slipped(ctx, a, job, plan, held, put["at"], prompts)
        ctx.note("put", job["i"], "box", b, "ik", put["ok"], "slipped", put["slipped"])
        if ctx.shell.hook:  # development: the true pose of the object nearest the slot (did it land in the container?)
            ctx.shell.hook("pose", ctx, {"c": np.asarray(target, dtype=np.float64)})
    if in_mid:
        yield from _leave_mid(ctx, a)
    return True


def _slipped(ctx, a, job, plan, held, at, prompts):
    """The object slipped out of the hand at `at` (xy) on the way to its container. Fallen into a container: done if it is its own,
    lost if another (left for now). Fallen on the table: one close look with the same hand where it fell, and a new job from there."""
    o = plan.objs[job["i"]]
    o["tries"] += 1
    inside = [k for k, bx in enumerate(plan.boxes) if bx.inside(at, margin=0.01)]
    if inside:
        o["done"] = inside[0] == o["box"]
        ctx.note("slipped into container", inside[0], "own" if o["done"] else "other")
        return
    est0 = _shifted(held.est, np.asarray(at) - np.asarray(held.est.centre))
    est, info = yield from S.track_estimate(ctx, est0, a, prompts)
    ctx.note("slipped: looked", info)
    if info.get("moved_mm") is None and info.get("iou") is None:
        o["lost_at"] = np.asarray(at)
        return  # not seen there: the final look finds it
    o["est"] = est
    if o["tries"] < 3:
        b = o["box"]
        xy = np.array(est.centre)
        direct = [k for k in (0, 1) if CP.place_ok(k, plan.boxes[b]) and CP.reach_ok(k, xy)]
        plan.count[b] -= 1  # add() counts it again
        plan.add(job["i"], b, direct[0] if direct else (0 if plan.boxes[b].centre[0] < 0 else 1), not direct)
        plan.order()


def _shifted(est, shift):
    """The estimate moved on the table by shift (x, y): where an object is after it was set down shift away."""
    from ..objects import summarise

    P = est.points.copy()
    P[:, :2] += shift
    e = summarise(P, est.res, source=est.source + "+moved", seen=est.height_seen, table_z=est.table_z, info=dict(est.info))
    e.views = []
    return e


def worker(ctx, a, plan):
    """Arm a's sub-script: its jobs one after the other (jobs away from the middle first while the other arm holds it)."""
    while True:
        if ctx.t > BUDGET - HOME_STEPS - plan.job_time():
            ctx.note("arm", a, "out of time")
            break
        job = plan.take(ctx, a)
        if job is None:
            if plan.expect[a] > 0:  # a relayed object is still coming
                yield
                continue
            break
        if job == "wait":
            yield
            continue
        t0 = ctx.t
        done = yield from do_job(ctx, a, job, plan)
        if done and job["stage"] != "out":
            plan.job_steps.append(ctx.t - t0)
    yield from S.retreat(ctx, a)


def rescan(ctx, plan, noun):
    """Both hands out of the way, look again: things still on the table outside the containers join their most similar group and get
    jobs. -> number of new jobs."""
    yield from S.observe_pose(ctx)
    yield from S.scene(ctx)
    view = yield from _look(ctx, noun, len(plan.boxes))
    left = view["objects"]
    if not left:
        return 0
    g, sim = CG.nearest_group(view["sig"], plan.sig, plan.groups)
    # the leftovers are most likely the objects that were not placed (dropped, missed): match those first, by description
    pending = [i for i, o in enumerate(plan.objs) if not o["done"] and not o.get("gone") and i < len(plan.sig)]
    if pending:
        m = CG.match(view["sig"], plan.sig[pending])
        for j, k in m:
            g[j] = int(plan.groups[pending[k]])
            plan.objs[pending[k]]["gone"] = True  # from now on it is the new entry
        ctx.note("rescan match", [(int(j), int(pending[k])) for j, k in m])
    of = [_found(o) for o in left]
    ests = yield from S.estimate_all(ctx, of)
    base = len(plan.objs)
    for j, (f, e, t) in enumerate(zip(of, ests, view["tops"])):
        plan.objs.append({"found": f, "est": e, "tops": t, "tries": 0, "done": False})
    n = 0
    for j, e in enumerate(ests):
        b = plan.gmap.get(int(g[j]))
        if b is None:
            continue
        box = plan.boxes[b]
        xy = np.array(e.centre)
        arms = [a for a in (0, 1) if CP.place_ok(a, box)]
        direct = [a for a in arms if CP.reach_ok(a, xy)]
        if direct:
            plan.add(base + j, b, direct[0], False)
        else:
            plan.add(base + j, b, arms[0] if arms else 0, True)
        n += 1
    plan.order()
    ctx.note("rescan", {"left": len(left), "groups": g.tolist(), "sim": np.round(sim, 2).tolist(), "jobs": n})
    return n


def _again(ctx, plan, noun):
    """Look again and do what is left, while one more job fits in the time. -> whether anything was found to do."""
    did = False
    for _ in range(2):
        if ctx.t > BUDGET - HOME_STEPS - plan.job_time() - 20:
            break
        n = yield from rescan(ctx, plan, noun)
        if not n:
            break
        did = True
        yield from ctx.parallel(worker(ctx, 0, plan), worker(ctx, 1, plan))
    return did


@script(r"sort the (?P<what>[a-z ]+?) by (?:their )?(?:category|categories|kind|type) into the (?P<count>\w+) (?P<noun>[a-z]+?)(?:es|s)?\W*$")
def sort_by_category(ctx, what, count, noun):
    k = NUMBERS.get(count.lower(), 3)
    plan = yield from survey(ctx, noun, k)
    if plan is None:
        yield from S.finish(ctx)
        return
    yield from ctx.parallel(worker(ctx, 0, plan), worker(ctx, 1, plan))
    yield from _again(ctx, plan, noun)
    ctx.result["placed"] = sum(1 for o in plan.objs if o["done"])
    ctx.result["objects"] = len(plan.objs)

    def repair(ctx):  # home and still running: something is not right yet; one more look if a job still fits
        did = yield from _again(ctx, plan, noun)
        ctx.result["placed"] = sum(1 for o in plan.objs if o["done"])
        return did

    yield from S.finish(ctx, repair=repair, wait=4, rounds=1)
