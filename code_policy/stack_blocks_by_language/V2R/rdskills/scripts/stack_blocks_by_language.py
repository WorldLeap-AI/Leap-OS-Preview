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
6. If a leg failed (no grasp, a drop), look again and finish from what is really there; a hand whose share is done gets out of the
   head camera's view of the stack.
7. The end (skills.work_until_done): the head camera says whether every thing stands in the stack in the instruction's order (each
   thing's mask lies in the part of the image where its level of the stack appears). If so, both hands go home ('reset the robot
   arm'; up off the stack first, around it) and the script keeps looking from there; if not, it plans and stacks again from what is
   there.
"""

import numpy as np

from .. import skills as S
from ..cameras import robot_mask
from ..ground import colour_words, script
from . import _stack_blocks_by_language_ground as GR
from . import _stack_blocks_by_language_order as OR

TZ = OR.TZ
RELOOK = 3  # [src:hand-set] control steps between the two looks that have to agree before a 'not stacked' verdict is acted on
# A thing counts as standing in the stack when at least INSIDE of its head mask lies in its level's region: the outline, in the image,
# of an upright box around the stack's axis, REGION widths of the thing to each side and half its height more below and above.
INSIDE = 0.6  # [src:hand-set] a part of a thing (one side, a fragment) lies wholly inside; a thing lying on the table beside the stack does not
REGION = 0.75  # [src:common-sense] a thing rests on the one below while its centre is within half a width of it: half a width for the
# thing itself + a quarter for how far it and the stack's place may be off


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


def level_region(cam, site, z0, z1, half):
    """Pixels of the camera's image where something on the stack between the heights z0 and z1 can appear: the outline of an upright
    box around the stack's axis (half-width `half`)."""
    import cv2

    C = np.array([[site[0] + sx * half, site[1] + sy * half, z] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for z in (z0, z1)])
    u, v, d = cam.project(C)
    m = np.zeros((cam.H, cam.W), np.uint8)
    if (d > 0.05).all():
        cv2.fillConvexPoly(m, np.round(cv2.convexHull(np.stack((u, v), 1).astype(np.float32))).astype(np.int32), 1)
    return m.astype(bool)


def in_stack(ctx, st, items, founds):
    """How many of the items (in order) still stand in the stack: each one's head mask has to lie in its level's region of the image
    (level_region, from the thing's own measured width and height). A thing under another one shows the head camera only its near
    side, sometimes as two masks; any such part lies inside the region, while a point cast onto a plane at the thing's mid-height
    lands half a width nearer the camera (that test called one good stack in ten wrong)."""
    below = 0.0
    for k in range(st.placed):
        f = founds.get(items[k].word)
        if f is None:
            return k
        h, w = float(items[k].est.height), float(max(items[k].est.size))
        area = max(1.0, float(f.mask.sum()))
        # [src:common-sense] half the thing's own height of room below and above its level (it may sit a little low or high);
        # 0.5 / 1.0 widths are logged only, for the development records
        share, tight, wide = (float((f.mask & level_region(ctx.head, st.site, TZ + below - 0.5 * h, TZ + below + 1.5 * h, r * w)).sum()) / area
                              for r in (REGION, 0.5, 1.0))
        c = np.nanmedian(ctx.head.mask_points_on_plane(f.mask, TZ + below + 0.5 * h), 0)[:2]  # the old test's point: logged only
        ctx.note("in the stack?", items[k].word, k, round(share, 2), [round(tight, 2), round(wide, 2)], "w", round(w, 3),
                 "point", round(float(np.linalg.norm(c - st.site)), 3) if np.isfinite(c).all() else None)
        if share < INSIDE:
            ctx.note("not in the stack any more:", items[k].word, round(share, 2))
            return k
        below += h
    return st.placed


def look_again(ctx, st, items, noun, move=True):
    """Observe again (move=False: from where the hands are); which items stand in the stack, and where the others are now.
    -> the items still to move (False if one is lost)."""
    if move:
        yield from S.observe_pose(ctx)
    founds = yield from see_coloured(ctx, noun, [it.word for it in items])
    k = in_stack(ctx, st, items, founds)
    if k < st.placed:
        st.placed = k
        st.top = sum(items[m].est.height for m in range(k))
    rest = items[st.placed:]
    if not rest:
        return True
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

    def stack_seen(ctx):
        """Whether the head camera sees, past the robot's own arms, all of the stack and of the things not on it yet."""
        pts = OR.stack_points(st, items)
        return len(pts) > 0 and S.head_sees(ctx, pts, min_share=0.999)[0]  # [src:hand-set] every sample point in view

    def check(ctx):
        """Do the things stand in the stack in the instruction's order? From the head image (in_stack), looked at from where the
        hands are when they do not hide the stack, else from the observation pose. A 'no' is acted on only when a second look a
        few steps later says the same."""
        if len(items) < 2:
            return False, "lost"
        ok, kept = False, (st.placed, st.top)
        for k in range(2):
            st.placed, st.top = kept
            ok = yield from look_again(ctx, st, items, noun1, move=not stack_seen(ctx))
            done = bool(ok) and st.placed >= len(items)
            if ctx.shell.hook:  # development records only (the simulator's poses beside the verdict); the policy never reads them
                ctx.shell.hook("all", ctx, {"tag": "check done" if done else "check not done"})
            if done:
                return True, None
            if k == 0:
                yield from ctx.steps(RELOOK)
        return False, ("rebuild" if ok else "lost")

    def repair(ctx, what):
        if what == "lost":  # a thing that is still to be stacked is not in view: nothing to do until a look finds it
            return False
        yield from build(ctx, st, items, noun1, rounds=2)
        return True

    def reset(ctx):  # 'then reset the robot arm': both hands home, without sweeping the stack
        if after and "reset" in after:
            yield from OR.home(ctx, st, items)

    yield from S.work_until_done(ctx, check, repair, home=reset)
