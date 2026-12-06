"""'Insert and tighten each screw into the nut of the same color.' (fasten_screws, real-robot track V1R)

The screws stand on the table (they do not move); each loose nut of the same colour goes onto its screw and is turned down it.
1. Look: both hands out of the head camera's view; one survey of the table (head + both wrist images, SAM 3, visual hulls, colours).
2. SAM identifies the hole or shaft on a crop of each fastener, and the script pairs the two by colour. A low wrist look measures each part for the motion.
3. Plan: each screw is done by the arm on its side; a nut that arm cannot take and carry there is first set down by the other arm on
   a relay spot between the arms (the official demonstrations hand nuts over through the middle of the table too).
4. Both arms at once (ctx.parallel), their work points kept apart:
   - each screw's axis and end height from two low wrist views (_fasten_screws_see.axis_line / axis_xy);
   - each nut, right before it is taken, from a near top-down wrist view (hexagonal prism fitted to its mask: centre, flat heading,
     width across the flats);
   - take it straight down across a pair of flats, carry it straight up / across / down to just above the screw's end, let it drop
     onto the thread start, grip it there and turn it clockwise (seen from above: a right-hand thread, as nearly every screw has) in
     strokes of joint 6, re-gripping in between, the hand yielding downwards as the thread pulls the nut down (no pitch assumed);
5. The end (skills.work_until_done): every nut turned the whole way on its screw (the script's own record of each turn) and no nut
   lying on the table any more (head camera: a nut mask whose rays do not pass any screw's measured axis); then both hands home with
   open fingers, and the script keeps looking from there. A screw whose nut is still on the table is done again with that nut.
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
RELOOK = 10  # [src:hand-set] control steps before a survey that found nothing to pair is done again
COLOUR_MAX = 50.0  # [src:hand-set] the pairing's own limit (V.pair_by_colour max_dist): a loose nut farther in colour is not this screw's


def _parts(pieces):
    out = []
    for p in sorted(pieces, key=lambda p: -p.score):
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


def _wait_for(ctx, st, k, arm, max_steps=900):
    yield from A.away(ctx, arm)
    for _ in range(max_steps):
        if k in st.delivered or k in st.gave_up:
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
    ctx.note("correction", k, {"lead": C.LEAD})
    for attempt in range(2):
        got = yield from A.claim_route(ctx, st, arm, nut.xy, rod.xy)
        if not got:
            st.done[k] = "no room"
            return
        yield from A.measure_nut(ctx, arm, nut)
        plan = yield from ctx.call(P.trip_plan, ctx.arms, arm, nut, ctx.q[arm].clone(),
                                   [j["rod"] for j in st.jobs], rod.xy, rod.top + P.DROP_ABOVE, st.parts, rod, pool="cpu")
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
        ok = yield from A.carry(ctx, arm, plan)
        if not ok:
            yield from A.away(ctx, arm)
            A.free_point(st, arm)
            st.done[k] = "dropped in transfer"
            return
        A.hold_point(st, arm, rod.xy)
        res = yield from A.screw(ctx, arm, rod, nut, plan, C.LEAD)
        A.free_point(st, arm)
        st.done[k] = res
        return
    st.done[k] = "failed"


def _job_give(ctx, arm, job, st):
    nut, spot, k = job["nut"], job["spot"], job["k"]
    got = yield from A.claim_route(ctx, st, arm, nut.xy, spot)
    if not got:
        st.gave_up.add(k)
        return
    yield from A.measure_nut(ctx, arm, nut)
    plan = yield from ctx.call(P.trip_plan, ctx.arms, arm, nut, ctx.q[arm].clone(),
                               [j["rod"] for j in st.jobs], spot, TZ + 0.008, st.parts, pool="cpu")
    if plan is None:
        ctx.note("give: no plan", k)
        A.free_point(st, arm)
        st.gave_up.add(k)
        return
    half = 0.5 * nut.short / math.cos(math.pi / 6)
    r = yield from A.take_nut(ctx, arm, nut, plan, calib.open_cmd(half + 0.006))
    if r < 0.08:
        yield from ctx.run({arm: A.Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="open")}, "open")
        A.free_point(st, arm)
        st.gave_up.add(k)
        return
    ok = yield from A.carry(ctx, arm, plan)
    if ok:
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
    tallest = max([p.h for p in st.parts if p.kind == "rod"] + [0.0])
    for j in mine:  # the screws' axes first (they never move)
        got = yield from A.claim_point(ctx, st, arm, j["rod"].xy)
        if not got:
            continue
        floor = TZ + 0.5 * (lying + j["rod"].h)  # half-way between the nuts' height and this screw's first height reading
        yield from _guarded(ctx, st, arm, A.measure_rod(ctx, arm, j["rod"], floor=floor, h_hint=tallest), j["k"], "rod")
        A.free_point(st, arm)
    for j in [j for j in st.jobs if j["giver"] == arm]:  # what the other arm waits for
        yield from _guarded(ctx, st, arm, _job_give(ctx, arm, j, st), j["k"], "give")
    for j in sorted(mine, key=lambda j: j["giver"] is not None):
        yield from _guarded(ctx, st, arm, _job_screw(ctx, arm, j, st), j["k"], "screw")
    yield from A.away(ctx, arm)


def screwed(res):
    """The script's own record of one screw: its nut was turned the whole way (A.screw's result)."""
    return isinstance(res, dict) and float(res.get("turned_deg", 0.0)) >= math.degrees(A.TURN) - 1.0


def loose_nuts(ctx, st):
    """Head image: nuts that are not on a screw. A nut mask whose pixels' rays pass a screw's measured axis (the vertical through it)
    closer than the nut's own measured corner radius is on that screw, at whatever height; the others lie somewhere else.
    -> [(xy on the table, Lab colour)]."""
    found = yield from S.see(ctx, list(A.NUT_PROMPTS), threshold=HEAD_THR)
    rgb = ctx.rgb("cam_head").copy()
    rods = [p for p in st.parts if p.kind == "rod"]
    nuts = [p for p in st.parts if p.kind == "nut"]
    corner = max([0.5 * p.short / math.cos(math.pi / 6) for p in nuts if p.short > 0] or [0.0])  # measured across flats -> corner radius
    h = float(np.median([p.h for p in nuts])) if nuts else 0.0
    C = np.asarray(ctx.head.pos, dtype=np.float64)
    out = []
    for f in found:
        vs, us = np.nonzero(f.mask)
        if len(vs) < 20:
            continue
        d = ctx.head.rays(us + 0.5, vs + 0.5)
        dxy = d[:, :2]
        on = False
        for r in rods:
            t = ((np.asarray(r.xy) - C[:2]) @ dxy.T) / np.maximum((dxy * dxy).sum(1), 1e-12)
            P = C + d * t[:, None]
            if float(np.median(np.hypot(P[:, 0] - r.xy[0], P[:, 1] - r.xy[1]))) < corner:
                on = True
                break
        if on:
            continue
        Q = ctx.head.mask_points_on_plane(f.mask, TZ + 0.5 * h)
        Q = Q[np.isfinite(Q).all(1)]
        if len(Q) < 20:
            continue
        out.append((np.median(Q[:, :2], 0), S.lab_of(rgb, f.mask)))
    ctx.note("loose nuts", [[round(float(v), 3) for v in xy] for xy, _ in out])
    return out


def survey(ctx, rod, hole):
    """The survey of the table, the low looks, rods / nuts and their pairs. -> (parts, rods, nuts, pairs)."""
    yield from S.observe_pose(ctx)
    shots = SV.grab(ctx, (0, 1))
    rgb_h, excl = shots["head"]
    prompts = list(dict.fromkeys(SV.prompts_for(rod) + SV.prompts_for(hole) + list(SURVEY_PROMPTS)))
    got = yield from ctx.call(SV.survey_job, ctx.head, rgb_h, excl, shots["wrists"], prompts, head_thr=HEAD_THR, wrist_thr=WRIST_THR)
    pieces = [SV.piece_of(d) for d in got]
    parts = _parts(pieces)
    def identify(parts):
        for p in parts:
            p.kind, hole_score, shaft_score = V.fastener_role(rgb_h, p.mask, 0.1)  # [src:hand-set] Reuse the close-view SAM sensitivity.
            p.info.update(hole_score=hole_score, shaft_score=shaft_score)
        parts = V.join_shaft_and_head(parts)
        rods = [p for p in parts if p.kind == "rod"]
        nuts = [p for p in parts if p.kind == "nut"]
        return parts, rods, nuts, V.pair_by_colour(rods, nuts)

    parts, rods, nuts, pairs = yield from ctx.call(identify, parts)
    if not pairs or len(pairs) < max(len(rods), len(nuts)) or any(p.kind == "?" for p in parts):
        # [src:hand-set] Reuse the survey's sensitive second look for an unpaired or ambiguous part.
        got = yield from ctx.call(SV.survey_job, ctx.head, rgb_h, excl, shots["wrists"], prompts + ["object"], head_thr=0.12, wrist_thr=0.15)
        more = list(parts)
        for p in _parts([SV.piece_of(d) for d in got]):
            # [src:hand-set] Use the survey's own head-mask overlap tolerance when pooling two looks.
            if all(np.count_nonzero(p.mask & old.mask) <= 0.6 * min(p.mask.sum(), old.mask.sum()) for old in more):
                more.append(p)
        more, r2, n2, pairs2 = yield from ctx.call(identify, more)
        if len(pairs2) > len(pairs):
            parts, rods, nuts, pairs = more, r2, n2, pairs2
    ctx.note("roles", [(p.kind, p.brief(), p.info["hole_score"], p.info["shaft_score"]) for p in parts])
    paired = [p for r, n, _ in pairs for p in (r, n)]
    yield from ctx.parallel(_low_looks(ctx, 0, [p for p in paired if p.xy[0] <= 0]),
                            _low_looks(ctx, 1, [p for p in paired if p.xy[0] > 0]))
    ctx.note("pairs", [(r.brief(), n.brief(), round(d, 1)) for r, n, d in pairs])
    ctx.result.update(rods=len(rods), nuts=len(nuts), pairs=len(pairs))
    return parts, rods, nuts, pairs


@script(r"^screw each (?P<hole>[a-z ]+?) onto the (?P<rod>[a-z ]+?) of the same colou?r\.?$")
@script(r"insert and tighten each (?P<rod>[a-z ]+?) into the (?P<hole>[a-z ]+?) of the same colou?r")
def fasten_screws(ctx, rod, hole):
    while True:
        parts, rods, nuts, pairs = yield from survey(ctx, rod, hole)
        if pairs:
            break
        ctx.note("nothing to pair: looking again")
        yield from ctx.steps(RELOOK)
    jobs = yield from ctx.call(P.assign, ctx.arms, ctx.q.clone(), [(r, n) for r, n, _ in pairs], parts, pool="cpu")
    ctx.note("jobs", [{"k": j["k"], "arm": j["arm"], "giver": j["giver"], "spot": None if j["spot"] is None else [round(float(v), 3) for v in j["spot"]]}
                      for j in jobs])
    st = A.State(jobs, parts)
    yield from ctx.parallel(_worker(ctx, 0, st), _worker(ctx, 1, st))
    ctx.result["done"] = {int(k): v for k, v in st.done.items()}

    # the end: every nut turned the whole way and none lying on the table any more -> both hands home (skills.work_until_done)
    def check(c):
        pts = np.array([[p.xy[0], p.xy[1], TZ + 0.02] for p in st.parts])
        if not S.head_sees(c, pts)[0]:
            for a in (0, 1):
                yield from A.away(c, a)
        loose = yield from loose_nuts(c, st)
        pending = [j["k"] for j in st.jobs if not screwed(st.done.get(j["k"]))]
        ctx.result["done"] = {int(k): v for k, v in st.done.items()}
        return (not pending and not loose), {"pending": pending, "loose": loose}

    def repair(c, what):
        tried = False
        for k in what["pending"]:
            job = next(j for j in st.jobs if j["k"] == k)
            nut, arm = job["nut"], job["arm"]
            near = sorted(((V.lab_dist(lab, nut.lab), xy) for xy, lab in what["loose"]), key=lambda o: o[0])
            if not near or near[0][0] > COLOUR_MAX:
                continue  # its nut is not seen on the table: nothing to take
            nut.xy = np.asarray(near[0][1], dtype=np.float64)
            st.done.pop(k, None)
            st.gave_up.discard(k)
            st.delivered.pop(k, None)
            tried = True
            ctx.note("again", k, [round(float(v), 3) for v in nut.xy])
            direct = dict(job, giver=None, spot=None)
            yield from _guarded(c, st, arm, _job_screw(c, arm, direct, st), k, "screw")
            if st.done.get(k) == "no plan":  # the screw's arm cannot take it there: the other arm sets it down on a relay spot first
                spot = yield from c.call(P.relay_spot, c.arms, c.q.clone(), 1 - arm, st.parts, pool="cpu")
                if spot is not None:
                    relay = dict(job, giver=1 - arm, spot=spot)
                    st.done.pop(k, None)
                    yield from _guarded(c, st, 1 - arm, _job_give(c, 1 - arm, relay, st), k, "give")
                    yield from _guarded(c, st, arm, _job_screw(c, arm, relay, st), k, "screw")
        for a in (0, 1):
            yield from A.away(c, a)
        return tried

    yield from S.work_until_done(ctx, check, repair)
