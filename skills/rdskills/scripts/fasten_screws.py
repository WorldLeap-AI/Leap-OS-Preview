"""'Insert and tighten each screw into the nut of the same color.' (fasten_screws, real-robot track V1R)

The screws stand on the table (they do not move); each loose nut of the same colour goes onto its screw and is turned down it.
1. Look: both hands out of the head camera's view; one survey of the table (head + both wrist images, SAM 3, visual hulls, colours).
2. A low wrist look at every piece (each arm on its own side, both at once): its height. Standing things taller than wide are the
   screws, flat things wider than tall are the nuts; screw <-> nut by the closest colours (one-to-one).
3. Plan: each screw is done by the arm on its side; a nut that arm cannot take and carry there is first set down by the other arm on
   a relay spot between the arms (the official demonstrations hand nuts over through the middle of the table too).
4. Both arms at once (ctx.parallel), their work points kept apart:
   - each screw's axis and end height from two low wrist views (_fasten_screws_see.axis_line / axis_xy);
   - each nut, right before it is taken, from a near top-down wrist view (hexagonal prism fitted to its mask: centre, flat heading,
     width across the flats);
   - take it straight down across a pair of flats, carry it straight up / across / down to just above the screw's end, let it drop
     onto the thread start, grip it there and turn it clockwise (seen from above: a right-hand thread, as nearly every screw has) in
     strokes of joint 6, re-gripping in between, the hand yielding downwards as the thread pulls the nut down (no pitch assumed);
5. Both hands home with open fingers.
"""

from __future__ import annotations

import math

import numpy as np

from .. import calib
from .. import skills as S
from .. import survey as SV
from ..ground import script
from . import _fasten_screws_act as A
from . import _fasten_screws_plan as P
from . import _fasten_screws_rl as C
from . import _fasten_screws_see as V

TZ = calib.TABLE_Z
SURVEY_PROMPTS = ("hex nut", "nut", "bolt", "screw")
HEAD_THR, WRIST_THR = 0.25, 0.25
SAME = 0.025  # two survey pieces closer than this are one thing seen twice


def _parts(pieces):
    out = []
    for p in sorted(pieces, key=lambda p: -p.score):
        if any(float(np.hypot(*(p.xy - q.xy))) < SAME for q in out):
            continue
        if not (calib.TABLE_XY[0][0] < p.xy[0] < calib.TABLE_XY[0][1] and calib.TABLE_XY[1][0] < p.xy[1] < calib.TABLE_XY[1][1]):
            continue
        out.append(p)
    return [P.Part("?", np.array(p.xy, dtype=np.float64), float(p.h), float(p.long), float(p.short), float(p.yaw), p.lab, p.mask, float(p.score), p.prompt,
                   p.h_src) for p in out]


def _low_looks(ctx, arm, parts, again=False):
    for part in parts:
        ok = yield from A.measure_low(ctx, arm, part, again=again)
        ctx.note("low look", ok, again, part.brief())
    yield from A.away(ctx, arm)


def _odd_ones(rods, nuts, same=22.0):
    """Nuts whose colour no screw has, when two nuts share that colour: one of them is probably a screw seen as only its hex head."""
    out = []
    for i, a in enumerate(nuts):
        if min([V.lab_dist(a.lab, r.lab) for r in rods] + [1e3]) < same:
            continue
        twins = [b for j, b in enumerate(nuts) if j != i and V.lab_dist(a.lab, b.lab) < same]
        if twins:
            out.append(a)
    return out


def _wait_for(ctx, st, k, arm, max_steps=900):
    yield from A.away(ctx, arm)
    for _ in range(max_steps):
        if k in st.delivered or k in st.gave_up or ctx.t > A.BUDGET - 300:
            break
        yield


def _job_screw(ctx, arm, job, st):
    rod, nut = job["rod"], job["nut"]
    k = job["k"]
    if job["giver"] is not None:
        yield from _wait_for(ctx, st, k, arm)
        if k not in st.delivered:
            st.done[k] = "nut never came"
            return
        nut.xy = np.asarray(st.delivered[k], dtype=np.float64)
    if ctx.t > A.BUDGET - 330:
        st.done[k] = "no time"
        return
    left = sum(1 for j in st.jobs if j["arm"] == arm and j["k"] not in st.done)  # screws this arm still has to do, this one included
    act = C.decide(arm, rod, nut, steps_left=A.BUDGET - ctx.t, screws_left=left)
    rod = C.corrected(rod, act)  # where the nut is put: the measured axis with the correction's offset
    ctx.note("correction", k, {a: round(float(v), 5) for a, v in act.items()})
    for attempt in range(2):
        got = yield from A.claim_point(ctx, st, arm, nut.xy)
        if not got:
            st.done[k] = "no room"
            return
        yield from A.measure_nut(ctx, arm, nut)
        lb = P.lift_heights([j["rod"] for j in st.jobs])
        plan = None
        for heads in (None, P.headings_around(nut.yaw)):  # the measured heading first, then a few degrees either side
            for b in lb:
                ps = yield from ctx.call(P.pick_plan, ctx.arms, arm, nut, ctx.q[arm].clone(), b + P.grip_offset(nut.h), rod.xy,
                                         rod.top + P.DROP_ABOVE + float(act.get("drop", 0.0)), heads, rod, pool="cpu")
                if ps:
                    plan = ps[0]
                    break
            if plan is not None:
                break
        if plan is None:
            ctx.note("screw job: no plan", k)
            A.free_point(st, arm)
            st.done[k] = "no plan"
            return
        half = 0.5 * nut.short / math.cos(math.pi / 6)
        r = yield from A.take_nut(ctx, arm, nut, plan, calib.open_cmd(half + 0.006))
        if r < 0.08:
            ctx.note("nut missed", k, attempt)
            yield from ctx.run({arm: A.Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="open")}, "open")
            p, _ = A.tcp(ctx, arm)
            yield from ctx.run({arm: A.Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0, 0, 0.05]), plan["R"], 1.0, v=0.014, cap=0, what="up")}, "up")
            A.free_point(st, arm)
            continue
        ok = yield from A.carry(ctx, arm, plan, legs=("lift",))
        A.free_point(st, arm)
        if not ok:
            continue
        got = yield from A.claim_point(ctx, st, arm, rod.xy, max_steps=200)
        ok = yield from A.carry(ctx, arm, plan, legs=("carry", "lower"))
        if not ok:
            A.free_point(st, arm)
            continue
        res = yield from A.screw(ctx, arm, rod, nut, plan, st, act=act)
        A.free_point(st, arm)
        st.done[k] = res
        return
    st.done[k] = "failed"


def _job_give(ctx, arm, job, st):
    nut, spot, k = job["nut"], job["spot"], job["k"]
    got = yield from A.claim_point(ctx, st, arm, nut.xy)
    if not got:
        st.gave_up.add(k)
        return
    yield from A.measure_nut(ctx, arm, nut)
    lb = P.lift_heights([j["rod"] for j in st.jobs])
    ps = yield from ctx.call(P.pick_plan, ctx.arms, arm, nut, ctx.q[arm].clone(), lb[0] + P.grip_offset(nut.h), spot, TZ + 0.008, pool="cpu")
    if not ps:
        ctx.note("give: no plan", k)
        A.free_point(st, arm)
        st.gave_up.add(k)
        return
    plan = ps[0]
    half = 0.5 * nut.short / math.cos(math.pi / 6)
    r = yield from A.take_nut(ctx, arm, nut, plan, calib.open_cmd(half + 0.006))
    if r < 0.08:
        yield from ctx.run({arm: A.Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="open")}, "open")
        A.free_point(st, arm)
        st.gave_up.add(k)
        return
    yield from A.carry(ctx, arm, plan, legs=("lift",))
    A.free_point(st, arm)
    yield from A.claim_point(ctx, st, arm, spot, max_steps=300)
    ok = yield from A.carry(ctx, arm, plan, legs=("carry", "lower"))
    yield from A.put_down(ctx, arm, plan, calib.open_cmd(half + 0.006), nut.h)
    yield from A.away(ctx, arm)
    A.free_point(st, arm)
    if ok:
        st.delivered[k] = np.array(spot, dtype=np.float64)
    else:
        st.gave_up.add(k)
    ctx.note("gave", k, ok)


def _guarded(ctx, st, arm, gen, k, what):
    """Run one job; an unexpected error ends only that job (the arm opens, lets go of the work point and goes on with the next)."""
    try:
        yield from gen
    except Exception as e:  # noqa: BLE001
        ctx.note("job error", what, k, repr(e))
        A.free_point(st, arm)
        if what == "give":
            st.gave_up.add(k)
        else:
            st.done.setdefault(k, "error")
        yield from ctx.run({arm: A.Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="open")}, "open")
        yield from A.away(ctx, arm)


def _worker(ctx, arm, st):
    mine = [j for j in st.jobs if j["arm"] == arm]
    lying = max([p.h for p in st.parts if p.kind == "nut"] + [0.0])  # the tallest lying thing: a screw's end is well above that
    for j in mine:  # the screws' axes first (they never move)
        got = yield from A.claim_point(ctx, st, arm, j["rod"].xy)
        floor = TZ + 0.5 * (lying + j["rod"].h)  # half-way between the nuts' height and this screw's first height reading
        yield from _guarded(ctx, st, arm, A.measure_rod(ctx, arm, j["rod"], floor=floor), j["k"], "rod")
        A.free_point(st, arm)
    for j in [j for j in st.jobs if j["giver"] == arm]:  # what the other arm waits for
        yield from _guarded(ctx, st, arm, _job_give(ctx, arm, j, st), j["k"], "give")
    for j in sorted(mine, key=lambda j: j["giver"] is not None):
        yield from _guarded(ctx, st, arm, _job_screw(ctx, arm, j, st), j["k"], "screw")
    yield from A.away(ctx, arm)


@script(r"insert and tighten each (?P<rod>[a-z ]+?) into the (?P<hole>[a-z ]+?) of the same colou?r")
def fasten_screws(ctx, rod, hole):
    yield from S.observe_pose(ctx)
    shots = SV.grab(ctx, (0, 1))
    rgb_h, excl = shots["head"]
    prompts = list(dict.fromkeys(SV.prompts_for(rod) + SV.prompts_for(hole) + list(SURVEY_PROMPTS)))
    got = yield from ctx.call(SV.survey_job, ctx.head, rgb_h, excl, shots["wrists"], prompts, head_thr=HEAD_THR, wrist_thr=WRIST_THR)
    pieces = [SV.piece_of(d) for d in got]
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": rgb_h, "found": pieces, "prompts": prompts})
    parts = _parts(pieces)
    if len(parts) < 4:  # too little for "each screw into a nut": look again with a lower threshold and generic words
        got = yield from ctx.call(SV.survey_job, ctx.head, rgb_h, excl, shots["wrists"], prompts + ["object"], head_thr=0.12, wrist_thr=0.15)
        pieces2 = [SV.piece_of(d) for d in got]
        if len(_parts(pieces2)) > len(parts):
            pieces, parts = pieces2, _parts(pieces2)
    ctx.note("survey", len(pieces), "parts", [p.brief() for p in parts])
    left = [p for p in parts if p.xy[0] <= 0]
    right = [p for p in parts if p.xy[0] > 0]
    yield from ctx.parallel(_low_looks(ctx, 0, left), _low_looks(ctx, 1, right))
    rods, nuts = V.split_parts(parts)
    odd = _odd_ones(rods, nuts) if len(rods) < len(nuts) else []
    if odd:  # a second opinion on them from other sides, screw words only
        ctx.note("look again", [p.brief() for p in odd])
        yield from ctx.parallel(_low_looks(ctx, 0, [p for p in odd if p.xy[0] <= 0], True), _low_looks(ctx, 1, [p for p in odd if p.xy[0] > 0], True))
        rods, nuts = V.split_parts(parts)
    pairs = V.pair_by_colour(rods, nuts)
    for p in rods:
        p.kind = "rod"
    for p in nuts:
        p.kind = "nut"
    ctx.note("pairs", [(r.brief(), n.brief(), round(d, 1)) for r, n, d in pairs])
    ctx.result.update(rods=len(rods), nuts=len(nuts), pairs=len(pairs))
    if not pairs:
        ctx.result["fail"] = "nothing to pair"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    jobs = yield from ctx.call(P.assign, ctx.arms, ctx.q.clone(), [(r, n) for r, n, _ in pairs], parts, pool="cpu")
    ctx.note("jobs", [{"k": j["k"], "arm": j["arm"], "giver": j["giver"], "spot": None if j["spot"] is None else [round(float(v), 3) for v in j["spot"]]}
                      for j in jobs])
    st = A.State(jobs, parts)
    yield from ctx.parallel(_worker(ctx, 0, st), _worker(ctx, 1, st))
    ctx.result["done"] = {int(k): v for k, v in st.done.items()}
    yield from S.go_home(ctx)
    yield from S.hold(ctx)
