"""'Cover the blocks from left to right, remember their colors, then uncover them in the order: red, green, and blue.' (cover_blocks)

Look once from the observation pose: the things named in the instruction (SAM 3 with its noun), their colours (median hue of each head
mask, matched one-to-one with the colour words of the instruction), and things that can cover them (upside-down containers: cups,
bowls; the instruction does not say what to cover with, so this is a common-sense prior). Shapes: head mask + monocular depth
(skills.estimate_all, no extra motion). Plan: the things in the told left/right order ("left" = the robot's left, env -x), a cover
for each with the least total travel, then the told colour order for uncovering; every uncovered cover goes back to where it stood.
Memory: when a cover is put down the policy records which colour it hides; uncovering looks the colour up in that memory (the covers
look alike and hide what is under them). Both arms work at once (_cover_blocks.worker): each job's covering / uncovering waits for
the previous one, everything before it (grasping, carrying, hovering) overlaps. Both hands go back to where they started."""

import math
import os

import numpy as np

from .. import skills as S
from ..ground import colour_words, script
from . import _cover_blocks as C

# things that can cover a small object: upside-down containers (common sense; the instruction names only what is to be covered).
# SAM 3 scores an upside-down cup seen from above low for "cup" (0.04) and 0.17-0.22 for "upside-down cup", everything else <= 0.04
# (held-out s100 head images), hence the wording and the low threshold; a cover must also look much bigger than what it covers.
COVERS = ("upside-down cup", "cup", "upside-down bowl", "bowl")
# development switch: precise wrist looks at each cover before the plan ("" = none, e.g. "low" or "low,top")
LOOKS = tuple(x for x in os.environ.get("RDSK_COVER_LOOKS", "").split(",") if x)


@script(r"\bcover the (?P<noun>[a-z]+?)s? from (?P<first>left|right) to (?:left|right)\b.*?\buncover them in the order\b:?(?P<order>[a-z ,]*)")
def cover_then_uncover(ctx, noun, first, order):
    words = []
    for w in colour_words(order):
        if w not in words:
            words.append(w)
    yield from S.observe_pose(ctx)
    seen = yield from S.see(ctx, [noun], threshold=0.1)
    yield from S.scene(ctx)
    n = len(words) if words else min(4, len(seen))
    if words:
        things, fit = C.match_colours(seen, words)
        colours = list(words)
    else:
        things, fit = seen[:n], None
        colours = [f.info.get("colour") for f in things]
    if not things or len(things) < n or n == 0:
        ctx.note("not enough things for the colours", len(seen), words)
        ctx.result["fail"] = "things"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    ctx.note("things", [(c, np.round(f.xy[:2], 3).tolist(), f.info.get("colour"), round(f.score, 2)) for c, f in zip(colours, things)], "fit", fit)

    covers = []
    small = float(np.median([f.mask.sum() for f in things]))
    for thr in (0.08, 0.04):
        found = yield from S.see(ctx, list(COVERS), threshold=thr)
        covers = [f for f in found if not any(C.same_thing(f, t) for t in things) and f.mask.sum() > 2.0 * small]
        if len(covers) >= n:
            break
    if len(covers) < n:
        ctx.note("not enough covers", len(covers), "for", n)
        ctx.result["fail"] = "covers"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    covers = covers[: max(n, min(len(covers), n + 2))]

    ests = yield from S.estimate_all(ctx, list(things) + list(covers))
    t_est, c_est = ests[: len(things)], ests[len(things):]
    if LOOKS:
        for k, f in enumerate(covers):
            e = yield from S.inspect(ctx, f, list(COVERS), looks=LOOKS)
            if e is not None and e.ok:
                c_est[k] = e
        yield from S.observe_pose(ctx)
    if ctx.shell.hook:  # development records only (truth beside each estimate)
        for f, e in zip(list(things) + list(covers), list(t_est) + list(c_est)):
            ctx.shell.hook("estimate", ctx, {"est": e, "found": f})
    if any(not e.ok for e in t_est) or sum(e.ok for e in c_est) < n:
        ctx.note("no shape for some things")
        ctx.result["fail"] = "shape"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    keep = [k for k, e in enumerate(c_est) if e.ok]
    covers, c_est = [covers[k] for k in keep], [c_est[k] for k in keep]

    # the told left-right order of the things; a cover for each with the least total travel
    order_idx = sorted(range(n), key=lambda i: t_est[i].centre[0], reverse=(first.lower() == "right"))
    cost = np.array([[math.hypot(c_est[c].centre[0] - t_est[i].centre[0], c_est[c].centre[1] - t_est[i].centre[1]) for c in range(len(c_est))] for i in range(n)])
    cover_of = C.least_total(cost)  # thing index -> cover index
    used = sorted(set(cover_of))
    remap = {c: k for k, c in enumerate(used)}
    covers, c_est = [covers[c] for c in used], [c_est[c] for c in used]
    cover_of = [remap[c] for c in cover_of]

    jobs = []
    for i in order_idx:
        c = cover_of[i]
        jobs.append(C.Job("cover", c, np.array(c_est[c].centre[:2]), np.array(t_est[i].centre[:2]), colours[i]))
    show = words if words else [colours[i] for i in order_idx]
    for w in show:
        i = colours.index(w)
        c = cover_of[i]
        jobs.append(C.Job("uncover", c, np.array(t_est[i].centre[:2]), np.array(c_est[c].centre[:2]), w))
    zs = [(C.grasp_tcp_z(c_est[j.cup]), C.grasp_tcp_z(c_est[j.cup]) + 0.06) for j in jobs]  # grasp and carry heights
    reach = yield from ctx.call(C.reach_arms, ctx.arms, ctx.q.clone(), [(j.src, j.dst) for j in jobs], zs, pool="cpu")
    for j, r in zip(jobs, reach):
        j.arms = r if r else ((0,) if 0.5 * (j.src[0] + j.dst[0]) < 0 else (1,))
    per_arm, sim = C.choose_arms(jobs)
    plan = C.Plan(jobs, c_est, t_est, colours, per_arm)
    for c, f in enumerate(covers):
        other = np.zeros_like(f.mask)
        for g in list(things) + [h for h in covers if h is not f]:
            other |= g.mask
        plan.other[c] = other
    ctx.note("plan", [(j.kind, j.cup, j.colour, np.round(j.src, 3).tolist(), np.round(j.dst, 3).tolist(), j.arms) for j in jobs], "per_arm", per_arm, "sim_steps", sim)
    ctx.mem["plan"] = plan

    st = C.new_state(len(jobs), c_est)
    ctx.mem["cover_state"] = st
    yield from ctx.parallel(C.worker(ctx, 0, plan, st), C.worker(ctx, 1, plan, st))
    ctx.result.update(changes=sum(c is not None for c in st["commit"]), jobs=len(jobs), aborted=st["abort"], colours=colours)
    yield from S.go_home(ctx)
    yield from S.hold(ctx)
