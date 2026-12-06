"""'Place all the objects into the box with their front sides facing left.' (pack_objects_into_box, standard and random: one script.)

1. Arms out of the head camera's view; the container named in the instruction (SAM 3) is measured with a low and a top wrist look: its
   body (wall footprint), wall height, highest point (flaps) and interior.
2. Everything else on the table is found with a generic vocabulary (names for common things; what is not in it is still found as
   "object") and named by the prompt that fits best. "All the objects" = all of them.
3. Wide things first (tallest first: they are lowered in gently), thin things last (they may rest on top: things in a box may lie on
   each other). For each: a top look (outline, long axis) and a low look from across its long axis (height profile); its front from
   common sense about its kind (a shoe's toe is its low end, a hammer's head its wide end, a toothbrush's brush its narrow end, a car's
   nose where its windshield is); the place in the box with the least drop the fingers allow; a top grasp across it chosen so that the
   hand, turned so the front faces the side the instruction names, reaches the place; carried high above the box, lowered straight
   down, let go, the hand rises before it opens.
   Before all that (as the human demonstrations do): the box is slid to the middle of the table near the robot, clear of the other
   things, by one hand pinching its near wall; there both hands reach it.
4. A thing one arm cannot both take and put in goes via a free spot in the middle of the table (turned already) to the other arm.
5. Both arms back where they started; if the episode still runs then, look again and put in what is still outside.
The box is light: before each placing, the head image checks that it has not moved (and the plan follows it if it has).
"""

import math

import numpy as np

from .. import fronts, grasp as G, skills as S
from ..ground import script
from . import _pack_objects_into_box_lib as P

SIDES = {"left": math.pi, "right": 0.0}  # env x points to the robot's right, so "left" is -x
FLOOR = 0.003  # a cardboard bottom: the floor is a few mm above the table


def _box_check(ctx, box, prompts):
    """Has the box moved? Its head mask now vs when it was measured, both projected to half wall height (same camera, so the
    projection's own error cancels); skipped when an arm hides it. Moves the box (and what is in it) with it."""
    from ..cameras import robot_mask
    from ..hull import rect_of

    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    if box.info.get("head_rect") is None or (rm & box.mask).sum() > 0.04 * box.mask.sum():
        return False
    found = yield from S.see(ctx, prompts, threshold=0.2, max_area=150000)
    if not found:
        return False
    f = max(found[:3], key=lambda f: (f.mask & box.mask).sum())
    if (f.mask & box.mask).sum() < 0.3 * box.mask.sum():
        return False
    Q = ctx.head.mask_points_on_plane(f.mask, P.TZ + 0.5 * box.wall_h)
    Q = Q[np.isfinite(Q).all(1)]
    (cx, cy), (lo, sh), yaw = rect_of(Q[:, :2])
    (cx0, cy0), (lo0, sh0), yaw0 = box.info["head_rect"]
    dc = np.array([cx - cx0, cy - cy0])
    dyaw = P.wrap(4 * (yaw - yaw0)) / 4  # a near-square outline: its long side can swap
    if np.linalg.norm(dc) < 0.012 and abs(math.degrees(dyaw)) < 4.0:
        return False
    if abs(lo * sh - lo0 * sh0) > 0.35 * lo0 * sh0 or f.score < 0.6:  # not a clear view of the same box: keep what we had
        ctx.note("box check: no match", np.round(dc, 3).tolist(), round(lo * sh / max(lo0 * sh0, 1e-6), 2))
        return False
    if np.linalg.norm(dc) > 0.04 or abs(math.degrees(dyaw)) > 10.0:  # pushed far: measure it again (what is in it moved with it)
        ctx.note("box moved far: measuring again", np.round(dc, 3).tolist(), round(math.degrees(dyaw), 1))
        ok = yield from _remeasure(ctx, box, f, prompts)
        if ok:
            return True
    box.centre = box.centre + dc
    box.yaw = (box.yaw + dyaw + math.pi / 2) % math.pi - math.pi / 2
    box.points = box.points + np.r_[dc, 0.0]
    box.mask = f.mask
    box.info["head_rect"] = ((cx, cy), (lo, sh), yaw)
    ctx.note("box moved", np.round(dc, 4).tolist(), round(math.degrees(dyaw), 1))
    return True


def _remeasure(ctx, box, f, prompts):
    """Measure the box again (same looks as at the start) from its head mask f; what was put in moves with it (box frame)."""
    from ..hull import rect_of

    est = yield from P.measure_box(ctx, f, prompts)
    if est is None or not est.ok:
        return False
    nb = P.box_of(est)
    box.centre, box.yaw, box.length, box.width, box.wall_h, box.top_h = nb.centre, nb.yaw, nb.length, nb.width, nb.wall_h, nb.top_h
    box.s_in, box.t_in, box.points, box.mask = nb.s_in, nb.t_in, nb.points, f.mask
    Q = ctx.head.mask_points_on_plane(f.mask, P.TZ + 0.5 * box.wall_h)
    Q = Q[np.isfinite(Q).all(1)]
    box.info.update({k: v for k, v in nb.info.items()}, head_rect=rect_of(Q[:, :2]))
    ctx.note("box", {k: v for k, v in box.info.items() if k != "head_rect"})
    return True


def _drag(ctx, box, prompts):
    """As in the human demonstrations: first slide the box to the middle of the table near the robot (clear of the other things),
    where both hands reach it, then measure it again."""
    others, _ = S.obstacles_except(ctx, box.mask)
    d, dinfo = P.drag_target(box, others)
    ctx.note("drag target", dinfo)
    if d is None:
        return False
    held = yield from P.drag_box(ctx, box, d, obstacles=others)
    ctx.result["dragged"] = bool(held)
    yield from S.observe_pose(ctx)
    found = yield from S.see(ctx, prompts, threshold=0.2, max_area=150000)
    if not found:
        return False
    f = found[0]
    ok = yield from _remeasure(ctx, box, f, prompts)
    return ok


def _find_box(ctx, prompts):
    from ..hull import rect_of

    found = yield from S.see(ctx, prompts, threshold=0.2, max_area=150000)
    yield from S.scene(ctx)
    if not found:
        return None
    f = found[0]
    est = yield from P.measure_box(ctx, f, prompts)
    if est is None or not est.ok:
        est = yield from S.inspect(ctx, f, prompts, looks=("low", "top"))
    if est is None or not est.ok:
        return None
    if ctx.shell.hook:
        ctx.shell.hook("estimate", ctx, {"est": est, "found": f})
    box = P.box_of(est)
    box.mask = f.mask
    Q = ctx.head.mask_points_on_plane(f.mask, P.TZ + 0.5 * box.wall_h)
    Q = Q[np.isfinite(Q).all(1)]
    box.info["head_rect"] = rect_of(Q[:, :2])
    ctx.note("box", {k: v for k, v in box.info.items() if k != "head_rect"})
    return box


def _things(ctx, box, container):
    """Everything on the table that is not the box or in it: [Found] with .info['kind'] (the vocabulary word that named it)."""
    vocab = [w for w in fronts.FRONT_RULES if container.lower() not in w]
    prompts = vocab + list(fronts.GENERIC)
    weights = [1.0] * len(vocab) + [0.6] * len(fronts.GENERIC)
    found = yield from S.see(ctx, prompts, threshold=0.3, weights=weights, max_area=40000)
    from ..cameras import robot_mask
    from ..hull import dil

    near_robot = dil(robot_mask(ctx.head, ctx.arms, ctx.q), 8)  # what is left of the robot's own hands after masking is not a thing
    out = []
    for f in found:
        if (f.mask & near_robot).sum() > 0.08 * f.mask.sum():
            continue
        if f.prompt in fronts.GENERIC and f.score < 0.5 * 0.6:
            continue
        if box is not None:
            if (f.mask & box.mask).sum() > 0.3 * f.mask.sum():
                continue
            s, t = box.frame(f.xy[:2])
            if abs(s) < 0.5 * box.length and abs(t) < 0.5 * box.width:
                continue
        f.info["kind"] = f.prompt
        out.append(f)
    return out


def _order(ctx, things):
    """Wide things first, the tallest of them first; then the thin ones, widest first (coarse shapes, no motion)."""
    ests = yield from S.estimate_all(ctx, things)
    keyed = []
    for f, e in zip(things, ests):
        w = e.size[1] if e.ok else 0.03
        h = e.height if e.ok else 0.03
        keyed.append(((0 if w > 0.045 else 1), -h if w > 0.045 else -w, f))
    keyed.sort(key=lambda k: (k[0], k[1]))
    return [k[2] for k in keyed]


def _target_front(box, want):
    """The direction along the box's long side nearest the heading the instruction wants the fronts to face."""
    a, b = box.yaw, box.yaw + math.pi
    return a if abs(P.wrap(a - want)) <= abs(P.wrap(b - want)) else P.wrap(b)


def _walls_and_others(ctx, box, mask):
    walls = box.wall_points()
    others, _ = S.obstacles_except(ctx, mask)
    if len(others):  # the box's own coarse shape is not an obstacle for the pre-grasp (its walls are, separately)
        f = box.frame(others[:, :2])
        keep = ~((np.abs(f[:, 0]) < 0.5 * box.length + 0.06) & (np.abs(f[:, 1]) < 0.5 * box.width + 0.03))
        others = others[keep]
    return walls, others


def _away(ctx, arm, box):
    """After letting go in the box: the hand straight back towards the robot (away from the near wall) and a little up, then to the
    observation pose. Joint moves that start low in front of a box can swing the hand through it (seen: the box pushed 20 cm)."""
    from ..motion import Line

    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    _, et = P.axes(box.yaw)
    q1 = p + np.r_[-0.07 * et, 0.03]
    m = Line(ctx.arms, arm, ctx.q[arm], p, q1, R, 1.0, v=0.015, lim=0.06, cap=30, what="away")
    if m.ok:
        yield from ctx.run({arm: m}, "away")
    yield from S.retreat(ctx, arm)


def _pack_one(ctx, f, box, want, prompts_box, done):
    """Measure, find the front, choose the place, pick, turn, put in. -> ('placed' | 'relayed' | why it failed, relay spot or None)."""
    kind = f.info.get("kind", f.prompt)
    rule = fronts.FRONT_RULES.get(kind)
    prompts = [kind] if kind not in fronts.GENERIC else [kind, "object"]
    # measured before and not touched since (it lies where the head sees it): use that again, no looks
    cache = ctx.mem.setdefault("measured", [])
    hit = next((c for c in cache if c["kind"] == kind and float(np.linalg.norm(c["xy"] - f.xy[:2])) < 0.015), None)
    if hit is not None and f.info.get("front_hint") is None:
        est, front, finfo = hit["est"], hit["front"], dict(hit["finfo"], cached=True)
    else:
        # the low look from the side bounds the height (a top look alone leaves it open: handles came out 1.6 cm too tall and the
        # fingers closed above them) and gives the height profile (footwear, vehicles); widths and parts come from the top look
        side = True
        est, extra = yield from P.measure(ctx, f, prompts, side_look=side)
        if est is None or not est.ok:
            return "no estimate", None
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": np.array(est.centre)})
        if f.info.get("front_hint") is not None:  # put down by the other hand with its front this way: keep that
            h = f.info["front_hint"]
            front = est.yaw if abs(P.wrap(est.yaw - h)) < math.pi / 2 else P.wrap(est.yaw + math.pi)
            finfo = {"rule": rule, "by": "hint"}
        else:
            front, finfo = yield from fronts.front_of(ctx, est, rule, extra, kind)
        cache[:] = [c for c in cache if float(np.linalg.norm(c["xy"] - f.xy[:2])) >= 0.015]
        cache.append({"kind": kind, "xy": np.asarray(f.xy[:2], dtype=float), "est": est, "front": front, "finfo": finfo})
    ctx.note("front", kind, finfo)
    yield from _box_check(ctx, box, prompts_box)
    goal = _target_front(box, want)
    if front is not None:
        dyaw = P.wrap(goal - front)
    else:  # no front: just lay the long axis along the box, the smaller turn
        dyaw = P.wrap(2.0 * (goal - est.yaw)) / 2.0
    L, W, H = float(est.size[0]), float(est.size[1]), float(est.height)
    half_open = 0.5 * W + 0.5 * P.FINGER_T + 0.008
    slot = P.choose_slot(box, L, W, H, half_open)
    target = box.env(slot["s"], slot["t"])
    transit = box.wall_h + 0.04  # carried just over the walls (the arms do not reach much higher there; what hangs in the fingers sags)
    ctx.note("slot", kind, {k: round(v, 4) for k, v in slot.items()}, "dyaw", round(math.degrees(dyaw), 1), "target", np.round(target, 4).tolist())
    def grasps(e):
        cs = yield from ctx.call(G.candidates, e, 12, False, pool="cpu")
        across = P.across_grasps(e, cs)
        cs = across if across else [g for g in cs if not g.side]
        # low on the thing: held-out, shoes grasped with the fingertips >= 4.9 cm up slipped out 7/7, <= 3.1 cm held; flat handles
        # were missed whenever the fingertips were above them
        low = [g for g in cs if g.zt <= max(0.006, 0.35 * float(e.height))]
        return low if low else cs

    cands = yield from grasps(est)
    walls, others = _walls_and_others(ctx, box, f.mask)
    cont = P.contents_points(box)
    if len(cont):
        walls = np.concatenate((walls, cont))
    order = (1, 0) if est.centre[0] > 0 else (0, 1)
    ok, plan, why = yield from P.pick_place(ctx, est, cands, order, dyaw, box, slot, transit, FLOOR + slot["tip"], FLOOR + slot["land"], walls, others,
                                            relook=(prompts, grasps))
    if plan is not None:  # it was grasped (or tried): it is no longer where it was measured
        cache[:] = [c for c in cache if float(np.linalg.norm(c["xy"] - f.xy[:2])) >= 0.04]
    if ok:
        yield from _away(ctx, plan.arm, box)
        rest = slot["land"]
        box.contents.append((slot["s"] - 0.5 * L, slot["s"] + 0.5 * L, slot["t"] - 0.5 * W, slot["t"] + 0.5 * W, rest + H))
        done.append((kind, finfo.get("by")))
        ctx.result["placed_n"] = len(done)
        if ctx.shell.hook:  # development records only (the official route has no hook): what lies at the place now
            ctx.shell.hook("pose", ctx, {"c": np.array(target)})
        return "placed", None
    if why != "no plan" or f.info.get("front_hint") is not None:
        return str(why), None
    # one arm cannot both take it and put it in: put it down in the middle, already turned, for the other arm
    spot = P.free_spot(box, L, W, goal, others)
    if spot is None:
        return "no relay spot", None
    ctx.note("relay via", np.round(spot, 3).tolist())
    ok, plan, why = yield from P.pick_place(ctx, est, cands, order, dyaw, box, {"xy": spot}, transit, 0.003, 0.0, None, others)
    if not ok:
        return "relay " + str(why), None
    yield from S.retreat(ctx, plan.arm)
    return "relayed", (spot, goal)


def _round(ctx, box, want, container, prompts_box, done, max_things=6):
    """One pass over everything outside the box. -> how many were put in."""
    yield from S.observe_pose(ctx)
    things = yield from _things(ctx, box, container)
    yield from S.scene(ctx)
    things = yield from _order(ctx, things)
    ctx.note("things", [(f.info.get("kind"), round(f.score, 2), np.round(f.xy[:2], 3).tolist()) for f in things])
    n, relayed = 0, 0
    queue = list(things[:max_things])
    while queue:
        f = queue.pop(0)
        res, relay = yield from _pack_one(ctx, f, box, want, prompts_box, done)
        ctx.note("pack", f.info.get("kind"), res)
        if res == "placed":
            n += 1
        elif res == "relayed" and relayed < 2:
            relayed += 1
            spot, goal = relay
            yield from S.observe_pose(ctx)
            again = yield from _things(ctx, box, container)
            yield from S.scene(ctx)
            near = [g for g in again if float(np.linalg.norm(g.xy[:2] - spot)) < 0.08]
            if near:
                g = min(near, key=lambda g: float(np.linalg.norm(g.xy[:2] - spot)))
                g.info["kind"] = f.info.get("kind", g.info.get("kind"))
                g.info["front_hint"] = goal
                queue.insert(0, g)
    return n


@script(r"place all (?:of )?the objects into the (?P<container>[a-z]+) with their fronts?(?: sides?)? facing (?P<side>left|right)")
def pack_all(ctx, container, side):
    want = SIDES[side.lower()]
    prompts_box = [container]
    yield from S.observe_pose(ctx)
    box = yield from _find_box(ctx, prompts_box)
    if box is None:
        ctx.result["fail"] = "no box"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    yield from _drag(ctx, box, prompts_box)
    done = []
    ctx.mem["box"] = box
    n = yield from _round(ctx, box, want, container, prompts_box, done)
    ctx.result.update(placed=n, done=done)

    def repair(ctx):
        k = yield from _round(ctx, box, want, container, prompts_box, done, max_things=3)
        ctx.result["repaired"] = ctx.result.get("repaired", 0) + k
        return k > 0

    yield from S.finish(ctx, repair, wait=6, rounds=1)
