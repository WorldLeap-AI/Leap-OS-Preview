"""'stack the blocks from bottom to top in the order of blue, green, and red, then reset the robot arm.' (task stack_blocks_by_language)

Ordered stacking by colour words, with both arms; everything comes from the instruction and the cameras:
1. The instruction gives the noun ('blocks'), the direction ('bottom to top' / 'top to bottom') and the colour words in order.
2. Both hands to the observation pose; one head image: SAM 3 finds the things the noun fits and each colour word gets its own thing
   (one-to-one matching on hue and SAM 3's '<colour> <noun>' score: _stack_blocks_by_language_ground).
3. Coarse shapes of all of them from that one image (head cone + monocular height, skills.estimate_all: no motion).
4. Plan (_stack_blocks_by_language_order.plan): keep the bottom thing where it is, or first move it to a free spot both arms reach;
   which arm takes which thing, checked with IK, fastest by a rough two-arm schedule.
5. Run it with both arms at once: a wrist look measures each thing whose height matters (the bottom and the middle one: they decide
   where the next one is let go), grasp from the perceived shape, carry over the stack, let go just above its measured top.
6. If a leg failed (no grasp, a drop), look again and finish from what is really there; each hand goes home as soon as its share is
   done ('reset the robot arm'; up off the stack first, around it); if the episode is still running after that, look again and repair.
"""

import numpy as np

from .. import skills as S
from ..cameras import robot_mask
from ..ground import colour_words, script
from . import _stack_blocks_by_language_ground as GR
from . import _stack_blocks_by_language_order as OR

TZ = OR.TZ


def _singular(noun):
    n = noun.lower().strip()
    if n.endswith("ies"):
        return n[:-3] + "y"
    if n.endswith(("ses", "xes", "ches", "shes")):
        return n[:-2]
    return n[:-1] if n.endswith("s") and not n.endswith("ss") else n


def see_coloured(ctx, noun, words):
    """The thing each colour word names, from the current head image. -> {word: Found}."""
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    things, pick, info = yield from ctx.call(GR.ground_job, ctx.head, rgb, noun, list(words), rm)
    ctx.note("ground", info, pick)
    out = {}
    for w in words:
        i = pick.get(w)
        if i is None:
            continue
        t = things[i]
        f = S.Found(float(t["scores"].get(w, t["score"])), t["mask"], f"{w} {noun}", np.asarray(t["xy"]))
        f.info.update(colour=w, hue=t["hue"], area_px=int(t["mask"].sum()))
        out[w] = f
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": rgb, "found": list(out.values()), "prompts": [f"{w} {noun}" for w in words]})
    return out


def coarse(ctx, items):
    """Coarse shapes of the items from the current head image (no motion)."""
    yield from S.scene(ctx)
    ests = yield from S.estimate_all(ctx, [it.found for it in items], prompts=[it.prompts for it in items])
    for it, e in zip(items, ests):
        it.est, it.precise = e, False
        if ctx.shell.hook:
            ctx.shell.hook("estimate", ctx, {"est": e, "found": it.found})


def in_stack(ctx, st, items, founds):
    """How many of the items (in order) still stand in the stack: each one's head mask, cast onto the height it should be at, has to
    land on the stack's site."""
    below = 0.0
    for k in range(st.placed):
        f = founds.get(items[k].word)
        if f is None:
            return k
        h = items[k].est.height
        P = ctx.head.mask_points_on_plane(f.mask, TZ + below + 0.5 * h)
        c = np.nanmedian(P, 0)[:2]
        if not np.isfinite(c).all() or float(np.linalg.norm(c - st.site)) > 0.02:
            ctx.note("not in the stack any more:", items[k].word, np.round(c, 3).tolist())
            return k
        below += h
    return st.placed


def look_again(ctx, st, items, noun):
    """Observe again; which items stand in the stack, and where the others are now. -> the items still to move (False if one is lost)."""
    yield from S.observe_pose(ctx)
    founds = yield from see_coloured(ctx, noun, [it.word for it in items])
    k = in_stack(ctx, st, items, founds)
    if k < st.placed:
        st.placed = k
        st.top = sum(items[m].est.height for m in range(k))
    rest = items[st.placed:]
    if any(it.word not in founds for it in rest):
        ctx.note("lost", [it.word for it in rest if it.word not in founds])
        return False
    keep = {}
    for it in rest:
        it.found = founds[it.word]
        if it.precise:
            keep[it.word] = it.est
    yield from coarse(ctx, rest)
    for it in rest:  # a measured thing that is still where it was keeps its measurement (no second wrist look)
        old = keep.get(it.word)
        if old is not None and float(np.linalg.norm(np.array(old.centre) - it.xy)) < 0.008:
            it.est, it.precise = old, True
    return True


def build(ctx, st, items, noun, rounds=3):
    """Plan and run until the stack is complete (or no plan / nothing left to try)."""
    for r in range(rounds):
        if r > 0:
            ok = yield from look_again(ctx, st, items, noun)
            if not ok:
                return False
        if st.placed >= len(items):
            return True
        pl = yield from ctx.call(OR.plan, ctx.arms, ctx.q.clone(), items, st.placed, st.site, pool="cpu")
        if pl is None:
            ctx.note("no plan", "placed", st.placed)
            return False
        ctx.note("plan", pl["kind"], np.round(pl["site"], 3).tolist(), pl["legs"], "est steps", pl["est_steps"], pl["tried"])
        yield from OR.run_plan(ctx, st, items, pl)
        ctx.result.update(placed=st.placed, plan=pl["kind"])
        if st.placed >= len(items):
            return True
    return False


@script(r"stack the (?P<noun>[a-z][a-z ]*?) from (?P<direction>bottom to top|top to bottom) in the order of (?P<order>[a-z ,]+?)"
        r"(?:,? (?:and )?then (?P<after>[a-z ]+?))?\.?\s*$")
def stack_by_colour(ctx, noun, direction, order, after):
    words = colour_words(order)
    if direction.lower().startswith("top"):
        words = words[::-1]  # bottom first
    noun1 = _singular(noun)
    ctx.result["order"] = words
    yield from S.observe_pose(ctx)
    founds = {}
    for _ in range(3):
        got = yield from see_coloured(ctx, noun1, words)
        founds.update({w: f for w, f in got.items() if w not in founds})
        if len(founds) == len(words):
            break
        yield from ctx.steps(3)
    if any(w not in founds for w in words):
        ctx.note("not found", [w for w in words if w not in founds])
        ctx.result["fail"] = "not found"
    words = [w for w in words if w in founds]
    items = [OR.Item(w, founds[w], None, prompts=[f"{w} {noun1}", noun1]) for w in words]
    st = OR.State()
    if len(items) >= 2:
        yield from coarse(ctx, items)
        done = yield from build(ctx, st, items, noun1)
        ctx.result["stacked"] = bool(done)

    def repair(ctx):
        if len(items) < 2:
            return False
        ok = yield from look_again(ctx, st, items, noun1)
        if not ok or st.placed >= len(items):
            return False
        yield from build(ctx, st, items, noun1, rounds=2)
        return True

    if not (after and "reset" in after):
        yield from S.hold(ctx)
    # 'then reset the robot arm': both hands home (without sweeping the stack); an episode that is still running a few steps after
    # that has not succeeded: look again and repair what is not right
    for k in range(3):
        yield from OR.home(ctx, st, items)
        yield from ctx.steps(6)
        ctx.note("still running after going home: check and repair", k + 1)
        did = yield from repair(ctx)
        if did is False:
            break
    yield from OR.home(ctx, st, items)
    yield from S.hold(ctx)
