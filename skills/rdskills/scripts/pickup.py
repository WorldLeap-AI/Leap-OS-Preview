"""'Pick up the <object> by N cm.': find the object the phrase names, measure it with a wrist look, grasp it from its perceived shape,
lift. Everything comes from the instruction and the images.

Second version. The first try:
- the noun prompt is the phrase's head noun (ground.head_prompts), not its last word: "wrench tool" -> wrench, "smartwatch with sport
  band" -> smartwatch (with "tool" as the noun three things in the scene scored alike and another one was taken);
- an open vessel too wide to span is taken round its body first when the grasp search finds a comfortable grasp there (a level grasp
  lower down, where a cup is narrower than its mouth), and by its wall only when there is none (bowls, pans): the wall pinch came
  down on a cup whose mouth is closed;
- the top look is the fixed one (see below).
After a failed try: in the first version a try that closed on nothing was followed by a second try of the same kind a little further
round, and that second try closed on nothing again in 10 of 13 cases. Now, after a miss, the next try is of the OTHER kind when there
is one (after a pinch on a wall: the grasps across the body; after a grasp across a body too wide to span comfortably: a pinch on its
wall), and a third try follows when the steps left still cover one.
(Since 2026-11-11 the other-kind rule is off by default: on held-out layouts it held 0 of 12 times, see OTHER_KIND below; the third try
stays. The grasp-choice parts of holding.py can be named in HOLD below; none by default.)"""

import dataclasses
import math
import os

import numpy as np

from .. import grasp as G, grok_prompt as GP, skills as S
from ..ground import head_prompts, script

OPEN_VESSELS = ("bowl", "cup", "mug", "pot", "pan", "saucepan", "basket", "bucket", "dish", "plate", "tray", "vase", "jar", "pitcher", "kettle")

# a low look bounds the height, a top look gives the outline from above (without it the hull of a 4 cm tall object is ~3 cm too deep
# along the viewing direction, and grasps across it are rejected or miss: held-out s101, 4 of 7 failures)
LOOKS = tuple(os.environ.get("RDSK_PICK_LOOKS", "low,top").split(","))
# after an object slipped out of the hand (it fell somewhere), look where it is now before the next try. Not after a plain miss: the
# look costs ~30 of the ~200 steps there are, and looking after every failed try left no time for the second grasp
# (held-out s101 layouts 0-9: 6/10 with a look after every failure, 9/10 with none)
RELOOK = bool(int(os.environ.get("RDSK_PICK_RELOOK", "1")))
SECOND_BY = 140  # a second try starts only up to this step (as in the first version)
# a third try: approach ~20 steps, close and squeeze ~9, lifting by what is asked ~12; 0 switches it off
THIRD_BY = int(os.environ.get("RDSK_PICK_THIRD_BY", "152"))
LOOK_STEPS = 25  # what the look after a slip can cost
# off since 2026-11-11 12:50: the other kind after a miss held 0 of 12 times on held-out layouts and lost the binoculars in both
# runs, which the same-kind second try wins (V2R_pickup_notes R2.5). RDSK_PICK_OTHER_KIND=1 switches it back on.
OTHER_KIND = bool(int(os.environ.get("RDSK_PICK_OTHER_KIND", "0")))
# the grasp-choice parts of rdskills/holding.py that every try of this task passes to skills.pick (named here, so that they do not
# depend on RDSK_HOLD; things squeezed out by the closing pads are the largest kind of loss in the lift here: HOLD_notes.md, Round 3).
# NONE by default: with all four the check of 2026-11-11 (seed 100 layouts 0-39, two runs) gave 60/80, the frozen V1R 60/80
# (V2R_pickup_notes.md, Round 3). RDSK_PICK_HOLD="opp,plate,low,creep" is the candidate that was checked:
#   opp    closing lines whose two contacts do not face each other are charged (a chord of a round body, a tapered body);
#   plate  the same, stricter, for plates under 6.5 mm;
#   low    a leaned hand costs more on a thing lower than the pads;
#   creep  a reading still falling after the squeeze: open and take the next grasp without spending the lift.
HOLD = tuple(w for w in os.environ.get("RDSK_PICK_HOLD", "").split(",") if w)
# open vessels: when the grasp search finds a comfortable grasp around the body (cost up to BODY_OK; e.g. a level grasp lower down, where a
# cup is narrower than its mouth), take that first, as a person takes a cup, and keep the wall pinch for vessels that have none
# (bowls, pans). 0 = the wall pinch always first (the first version's rule)
BODY_FIRST = bool(int(os.environ.get("RDSK_PICK_BODY_FIRST", "1")))
BODY_OK = 0.10
WIDE = 0.075  # footprint short side from which a grasp across the object is at the limit of the open hand (the limit used for open vessels)
WALL_MIN_HEIGHT = 0.04  # a pinch on a wall goes 1.8 cm down it: lower things have no wall to pinch


def _last_plan(ctx):
    """What pick() noted about the grasp of its last try (arm, kind, position, heading)."""
    for e in reversed(ctx.log):
        if len(e) > 2 and e[1] == "pick plan" and isinstance(e[2], dict):
            return e[2]
    return None


def _wall_grasps(est):
    """Pinches on the wall of a thing too wide to span (one finger inside): on a round outline the library's rim pinches; on a long
    outline the same pinch at the middle and the quarter points of the two long sides, where the outline is the wall (the rim circle
    of a long outline touches its wall nowhere in particular). The robot's side first."""
    rim = G.rim_grasps(est)
    if not rim or est.aspect < 1.25:
        return rim
    t = rim[0]
    u = np.array([math.cos(est.yaw), math.sin(est.yaw)])
    n = np.array([-u[1], u[0]])
    c = np.asarray(est.centre, dtype=np.float64)
    out = []
    for k, s in enumerate((0.0, 0.25, -0.25)):
        for sgn in (-1.0, 1.0):
            nn = sgn * n
            xy = c + s * est.size[0] * u + (0.5 * est.size[1] - 0.5 * t.cw) * nn
            out.append(dataclasses.replace(t, pos=np.array([xy[0], xy[1], t.pos[2]]), ang=math.atan2(nn[1], nn[0]), cost=0.01 * k + (0.0 if nn[1] < 0 else 0.004),
                                           info=dict(t.info), roll=0.0))
    return sorted(out, key=lambda g: g.cost)


def _other_kind(plan, rest, est):
    """Grasps of the kind the missed try was not: after a wall pinch the grasps across the body; after a grasp across the body the wall
    pinches there are, or, for a thing too wide to span and tall enough to have a wall, new ones (it may be hollow). [] = none."""
    if plan.get("kind") == "rim":
        return [g for g in rest if g.kind != "rim"]
    rim = [g for g in rest if g.kind == "rim"]
    if rim:
        return rim
    if est.size[1] >= WIDE and est.height >= WALL_MIN_HEIGHT:
        try:
            return _wall_grasps(est)
        except Exception:  # an outline the rim rule cannot use: stay with the grasps there are
            return []
    return []


@script(r"pick up the (?P<desc>.+?) by (?P<cm>\d+(?:\.\d+)?) ?cm")
def pick_up(ctx, desc, cm):
    # the phrase and its head noun: the noun is not always the last word ("wrench tool", "smartwatch with sport band")
    prompts = head_prompts(desc)
    lift = float(cm) / 100.0 + 0.05  # a margin over what is asked: the object can sag in the fingers
    yield from S.observe_pose(ctx)
    # XAI_API_KEY and RDSK_GROK=1: a few short phrases from this head view, ahead of the instruction phrases. SAM 3 still takes text.
    if GP.enabled():
        extra = yield from ctx.call(GP.phrases, ctx.rgb("cam_head").copy(), desc, pool="cpu")
        if extra:
            ctx.note("grok prompts", extra)
            prompts = GP.merge(extra, prompts)
    found = yield from S.see(ctx, prompts, consensus=True, threshold=0.08)
    yield from S.scene(ctx)
    if not found:  # nothing for the phrase: the thing in the scene that the phrase's noun fits best, else give up
        found = yield from S.see(ctx, prompts[-1:] + ["object"], threshold=0.05)
    if not found:
        ctx.note("target not found")
        ctx.result["fail"] = "not found"
        yield from S.hold(ctx)
    target = found[0]
    # the fixed top look: with the wide one (the library's default since 2026-11-10 19:12) the first grasp of long things with a
    # wide end went to the wide end and slipped (held-out s103: a toy shovel, 6 of 10 runs; with the fixed look the handle, 8 of 8)
    # whole=True: the head noun can name a part of the thing ("corkscrew" on a card-shaped corkscrew tool); the top look then took the
    # part, the hull was a 15 mm sliver and the pinch closed on the thin part (held-out s100/18: 2 of 9 without, 5 of 5 with)
    est = yield from S.inspect(ctx, target, prompts, looks=LOOKS, top_look="fixed", whole=True)
    if est is None or not est.ok:
        ctx.result["fail"] = "no estimate"
        yield from S.hold(ctx)
    obst, other = S.obstacles_except(ctx, target.mask)
    cands = yield from ctx.call(G.candidates, est, pool="cpu")
    if prompts[-1].lower().rstrip("s") in OPEN_VESSELS and est.size[1] > 0.075:
        # common sense about the category: an open vessel too wide to span is taken by its wall (one finger inside), like a person does
        if BODY_FIRST and any(g.cost <= BODY_OK for g in cands):
            ctx.note("vessel: body grasp first", round(min(g.cost for g in cands), 3))  # the wall pinch comes after a miss (other kind)
        else:
            rim = G.rim_grasps(est)
            for g in rim:
                g.cost += 0.05
            cands = sorted(cands + rim, key=lambda g: g.cost)
    # the tries. pick() is called for one try at a time, so that what comes next can depend on how the try failed; without the two
    # additions (other kind, third try) the sequence is the one pick(retries=1, retry_by=SECOND_BY, relook on a slip) runs itself
    held, used, cur, n, switched, fallback = None, [], cands, 0, False, None
    while True:
        held = yield from S.pick(ctx, est, lift=lift, retries=0, cands=cur, other_mask=other, hold=HOLD)
        n += 1
        if held is not None:
            break
        why, plan = S.pick_why(ctx), _last_plan(ctx)
        if why == "no plan" and fallback is not None:  # no grasp of the other kind is reachable: the try was not made, go on as before
            cur, fallback, n = fallback, None, n - 1
            continue
        fallback = None
        if why not in ("missed", "slipped") or plan is None or n >= (3 if THIRD_BY else 2):
            break
        if ctx.t > (SECOND_BY if n == 1 else THIRD_BY - (LOOK_STEPS if why == "slipped" else 0)):
            break
        used.append((np.asarray(plan["pos"], dtype=np.float64), math.radians(float(plan["ang_deg"]))))
        if why == "slipped" and RELOOK:  # the failed try may have moved the object: look where it is now, plan the next grasp there
            est2, rinfo = yield from S.track_estimate(ctx, est, int(plan["arm"]), prompts)
            if rinfo.get("moved_mm") is not None and (rinfo["moved_mm"] > 3.0 or abs(rinfo["turned_deg"]) > 4.0):
                est = est2
                cands = yield from ctx.call(G.candidates, est, pool="cpu")
                used = []
        rest = [g for g in cands if not G.similar(g, used)]  # not like those tried
        cur = rest
        if why == "missed" and OTHER_KIND and not switched:
            alt = _other_kind(plan, rest, est)
            if alt:
                switched = True
                cur, fallback = alt, rest
                ctx.note("next try: other kind", alt[0].kind, len(alt), "after", plan.get("kind"))
        if n == 2:
            ctx.note("third try", why)
    ctx.result["held"] = held is not None
    if held is None:
        ctx.result["fail"] = "grasp"
    yield from S.hold(ctx)
