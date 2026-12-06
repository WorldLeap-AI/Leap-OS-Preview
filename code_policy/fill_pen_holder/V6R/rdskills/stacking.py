"""Stacking skill: build one stack out of things of a kind, where both arms reach.

Open containers (nest=True: bowl, cup, ...) are nested: each is measured with a low and a top wrist look (rim circle, height), pinched
by its rim (one finger inside, one outside), carried over the stack and let go just above where it will sit.
Solid things (nest=False: block, box, ...) are put on top of each other: measured the same way (top face centre, height), grasped from
the perceived shape, lowered until their bottom is just above the stack's top, released.
If nothing stands in the middle of the table, the thing nearest the middle is moved there first and becomes the base.
Scripts call `yield from build_stack(ctx, prompts, n_want, nest, budget)`; nothing here knows a task."""

import os

import numpy as np
import torch

from . import calib, grasp as G, objects as O, skills as S

TZ = calib.TABLE_Z
LEVEL = bool(int(os.environ.get("RDSK_STACK_LEVEL", "0")))  # measure the sag of a rim-pinched container and turn the hand back by it (no gain on held-out bowls: 6/10 with, 7/10 without)
# A pinched thing creeps in the fingers at every control step (the gripper's force ramps up from zero each step), so the time something
# is held counts more than how gently it is moved. Nested things (pinched by the rim, far from their centre of mass) sag fastest.
V_LIFT = float(os.environ.get("RDSK_STACK_VLIFT", "0.006"))  # nested things: lift after the pinch, m per control step
V_CARRY = float(os.environ.get("RDSK_STACK_VCARRY", "0.012"))  # nested things: carry, m per control step
# nested things are let go this far (m) above where they should rest (0 = lowered until they touch instead). Lowered to contact, the
# finger outside the wall reaches the rim of the one below and tips or drags the stack (held-out bowls: 5-7/10 lowered, 8/10 let go 3 cm above)
DROP = float(os.environ.get("RDSK_STACK_DROP", "0.03"))
EARLY = bool(int(os.environ.get("RDSK_STACK_EARLY", "1")))  # nested things: take the stack's lock BEFORE the pick, so nothing waits in the hand
# Timing of a nested thing's move. SLOW is what build_stack always did. FAST (build_stack(fast=True)) is for episodes with a step limit:
# official stack_bowls V1R lost most of its failed episodes to the limit (a clean episode took 480 of 800 steps, a second round after
# one failed placement did not fit), and a rim-pinched bowl was in the hand for 83 steps (median), sagging all the while.
#   clear: how far the carried thing's bottom passes above the stack's top. A bowl pinched by its rim hangs with its far side low
#          (8-37 deg): at 6.5 cm that side caught the stack's rim on the way in and the bowl stood up on it instead of going in.
#   handoff: the hand that waits for the stack starts its grasp as soon as the other hand is over the stack (that hand lets go and
#          leaves while this one grasps), not only after the other hand has left.
SLOW = dict(v_lift=V_LIFT, v_carry=V_CARRY, lim=0.035, v_down=0.008, clear=0.065, handoff=False, open_after=True)
FAST = dict(v_lift=float(os.environ.get("RDSK_STACK_F_VLIFT", "0.010")), v_carry=float(os.environ.get("RDSK_STACK_F_VCARRY", "0.018")),
            lim=float(os.environ.get("RDSK_STACK_F_LIM", "0.05")), v_down=float(os.environ.get("RDSK_STACK_F_VDOWN", "0.012")),
            clear=float(os.environ.get("RDSK_STACK_F_CLEAR", "0.10")), handoff=bool(int(os.environ.get("RDSK_STACK_F_HANDOFF", "1"))),
            open_after=False)
FORCE = {k: os.environ.get("RDSK_STACK_" + k.upper()) for k in ("fast", "bind")}  # development A/B: overrides what the script asks for


def _site(items, radius):
    """A free spot in the middle of the table for the stack: clear of every item by its radius + 3 cm."""
    for y in (-0.13, -0.08, -0.18, -0.03):
        for x in (0.0, 0.06, -0.06, 0.12, -0.12):
            if all(np.hypot(f.xy[0] - x, f.xy[1] - y) > 2 * radius + 0.03 for f in items):
                return np.array([x, y])
    return None


def on_stack(head, mask, xy, top, tol):
    """Is the thing of this head mask on the stack at `xy` (top `top` m above the table)? Its mask centre's viewing ray must pass within
    `tol` of the stack's vertical axis somewhere between the table and just above the top. (Where the ray meets the table is 4-5 cm
    farther from the camera for a thing that sits high: comparing that point with the stack's position called the stack's own top
    member 'loose', and it was taken off again; reported by acct2-stack_blocks.)"""
    for z in np.linspace(TZ, TZ + top + 0.03, 6):
        p = np.nanmedian(head.mask_points_on_plane(mask, float(z)), 0)[:2]
        if np.hypot(p[0] - xy[0], p[1] - xy[1]) < tol:
            return True
    return False


def _measure(ctx, f, prompts, nest, arm=None):
    """-> (Estimate, reference point xy (rim centre / top face centre), grasp candidates or None for the default search)."""
    est = yield from S.inspect(ctx, f, prompts, looks=("low", "top"), arm=arm, only_arm=arm is not None)  # the top look: rim / top face centre to ~1 mm
    if est is None or not est.ok:
        return None
    if nest:
        rc, _ = O.rim_circle(est)
        return est, rc, G.rim_grasps(est)
    return est, np.array(est.centre), None


def _move(ctx, f, prompts, nest, target, heights, release_cmd, arm=None, station=None, tm=None):
    """Measure one thing, grasp it, carry it so that its reference point is over `target`, let go.
    heights() -> (carry_bottom, drop_bottom, floor or None): asked again just before the carry (the stack may have grown meanwhile);
    with a floor the thing is lowered from drop_bottom until it touches (at most to the floor) before the hand lets go.
    arm: the only arm to use (inside ctx.parallel); station: a lock to hold from before the carry until the hand has left.
    tm: timing of a nested thing's move (SLOW or FAST).
    -> Estimate or None."""
    tm = SLOW if tm is None else tm
    got = yield from _measure(ctx, f, prompts, nest, arm)
    if got is None:
        return None
    est, ref, cands = got
    carry, drop, floor = heights()
    early = nest and EARLY and station is not None and arm is not None
    handoff = early and tm["handoff"]
    if handoff:
        # wait with an empty hand until the stack is free, or until the hand that has it has been over it for a few steps: it then
        # needs about as long to let go and leave as this hand needs to grasp and lift. (A hand that places a rim-pinched thing is a
        # rim radius away from the stack's axis: 13 cm covers containers up to 20 cm across.)
        over = [0]

        def go():
            if ctx.ws.claim(arm, station):
                return True
            over[0] = over[0] + 1 if not S.other_far(ctx, arm, target, 0.13) else 0
            return over[0] >= 10

        yield from S.wait_until(ctx, go, max_steps=500)
    elif early:  # wait for the stack before grasping, not with the thing in the hand
        yield from S.claim(ctx, arm, station)
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, target, 0.22), max_steps=60)
        carry, drop, floor = heights()
    held = yield from S.pick(ctx, est, cands=cands, lift=0.05, retries=2, relook=prompts, regrasp=(lambda e: G.rim_grasps(e)) if nest else None,
                             arm=arm, only_arm=arm is not None, v_lift=tm["v_lift"] if nest else 0.010,
                             reach=lambda pos: [np.r_[target + (pos[:2] - ref), carry + pos[2] - TZ], np.r_[target + (pos[:2] - ref), drop + pos[2] - TZ]])
    if held is None:
        ctx.note("no grasp for the thing at", np.round(ref, 3).tolist())
        return None
    turn = None
    if nest and LEVEL:
        # a container pinched by its rim sags about the rim's tangent (8-37 deg on held-out bowls) and then lands askew: how far is
        # measured from the head image and the hand turns back by that much on the way
        from . import handover as HO

        ang = held.plan.g.ang
        tangent = np.array([-np.sin(ang), np.cos(ang), 0.0])
        now = yield from HO.refit(ctx, held, prompts, about=tangent, min_iou=0.4, min_gain=0.05)
        if now.info_fit["moved"] and abs(now.info_fit["yaw"]) < np.radians(40.0):
            th = -float(now.info_fit["yaw"])
            K = np.array([[0.0, -tangent[2], tangent[1]], [tangent[2], 0.0, -tangent[0]], [-tangent[1], tangent[0], 0.0]])
            turn = np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)
            Rl = torch.tensor(turn @ held.plan.R.numpy().astype(np.float64), dtype=torch.float32)
            p_over = S.tcp_for(held, target, heights()[0], ref)
            _, ok_l = ctx.arms.solve(held.arm, tuple(p_over), Rl, ctx.q[held.arm], seeds=16, iters=50)
            if not ok_l:
                turn = None
            ctx.note("level", {"sag_deg": round(float(np.degrees(now.info_fit["yaw"])), 1), "iou": round(float(now.info_fit["iou"]), 3), "reachable": bool(ok_l)})
    if station is not None and (not early or handoff):
        yield from S.claim(ctx, held.arm, station)
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, held.arm, target, 0.22), max_steps=60)
    carry, drop, floor = heights()
    yield from S.transport(ctx, held, target, carry, drop, ref_xy=ref if nest else np.array(held.est.centre), release_cmd=release_cmd,
                           v=tm["v_carry"] if nest else 0.012, v_down=tm["v_down"] if nest else 0.008, lim=tm["lim"] if nest else 0.035,
                           rise=0.055 if nest else 0.05, touch_floor=floor, touch_reading=not nest, turn=turn,
                           open_after=tm["open_after"] or not nest or station is None)
    if station is not None:
        yield from S.retreat(ctx, held.arm)  # (the hand opens fully on the way)
        ctx.ws.release(held.arm, station)
    if held.lost:
        return None
    held.est.info["rest"] = None if held.touch is None or held.touch[0] is None else held.touch[1] - TZ  # where its bottom met the stack
    return held.est


def build_stack(ctx, prompts, n_want=3, nest=False, budget=800, parallel=True, fast=False, bind=False):
    """Stack up to n_want things found with the SAM 3 `prompts`. budget: control steps the caller allows before no new move is started.
    parallel: the things left and right of the stack are fetched by the two arms at the same time (each measures and grasps its own;
    only one hand at a time is over the stack: station lock "stack").
    fast: the quicker timing for nested things (FAST above) instead of the old one.
    bind: the instruction's count is binding. The n_want best matches of the first look are the things meant; whatever else that look
          found (clutter that looks a little like them) is remembered by where it stands and never taken in a later round, nor is
          anything that matches the prompt much worse than they did. (Official stack_bowls_random V1R: with clutter on the table the
          later rounds went after such things until the steps ran out, also when the stack was already complete.)
    -> the stack dict(xy, top, bottom, n) or None. The arms are left where the last move ended (call skills.go_home after)."""
    fast = bool(int(FORCE["fast"])) if FORCE["fast"] is not None else fast
    bind = bool(int(FORCE["bind"])) if FORCE["bind"] is not None else bind
    tm = FAST if fast else SLOW
    step_up = 0.02 if nest else None  # nested: prior for how much higher the next one sits; solid: its own height
    rel = 0.02 if nest else 0.004  # lower to this far above where it should rest (nested: then on until it touches; solid: let go)
    stack = None  # dict(xy, top (height of the stack's top above the table), bottom (of its top member), n)
    meant = None  # bind: (the lowest score among the things meant, [xy of what the first look found besides them])

    def heights():
        rest = stack["bottom"] + step_up if nest else stack["top"]  # where the next one's bottom will rest
        # nested: how deep one sits in the other is not known (wall thickness, shape): lower until it touches, at most to 3 mm above
        # the bottom of the one below
        if nest and DROP > 0:  # released above the stack: a container that hangs askew can still slide level down the walls below
            return TZ + stack["top"] + tm["clear"], TZ + rest + DROP, None
        return TZ + stack["top"] + (0.065 if nest else 0.04), TZ + rest + rel, (TZ + stack["bottom"] + 0.006) if nest else None

    def add(est):
        rest = stack["bottom"] + step_up if nest else stack["top"]
        if nest and est.info.get("rest") is not None:  # measured when it touched
            rest = max(stack["bottom"] + 0.003, min(float(est.info["rest"]), stack["top"]))
        stack["bottom"], stack["top"], stack["n"] = rest, rest + est.height, stack["n"] + 1

    def fetch(arm, items):
        """One arm's share: its things one after the other; over the stack only with the lock."""
        n = 0
        for f in items:
            if ctx.t > 0.86 * budget:
                break
            est = yield from _move(ctx, f, prompts, nest, stack["xy"], heights, 0.45 if nest else 1.0, arm=arm, station="stack", tm=tm)
            if est is None:
                ctx.ws.release(arm, "stack")
                yield from S.retreat(ctx, arm)
                continue
            add(est)
            n += 1
        return n

    for round_ in range(3):
        if ctx.t > 0.75 * budget:
            break
        yield from S.observe_pose(ctx)
        found = yield from S.see(ctx, prompts, threshold=0.3)
        yield from S.scene(ctx)
        tol = 0.06 if nest else 0.035
        if bind and found:
            if meant is None:
                meant = (min(f.score for f in found[:n_want]), [np.array(f.xy[:2], dtype=np.float64) for f in found[n_want:]])
                if meant[1]:
                    ctx.note("not meant", [np.round(o, 3).tolist() for o in meant[1]])
            else:  # halfway between how well the things meant matched and the detection threshold
                keep = [f for f in found if f.score >= 0.5 * (meant[0] + 0.3) and all(np.hypot(f.xy[0] - o[0], f.xy[1] - o[1]) > 0.06 for o in meant[1])]
                if len(keep) < len(found):
                    ctx.note("left alone", len(found) - len(keep), "of", len(found))
                found = keep
        loose = found[:n_want] if stack is None else [f for f in found if not on_stack(ctx.head, f.mask, stack["xy"], stack["top"], tol)]
        if bind and stack is not None:
            loose = loose[: max(n_want - 1, 0)]
        ctx.note("round", round_, "seen", len(found), "loose", len(loose))
        if not loose or (stack is None and len(loose) < 2):
            break
        if stack is not None and round_ > 0:
            # something is off the stack although every move was made: the stack is not what the bookkeeping says. Measure it again
            # (one low look at the thing standing on the stack's spot) before putting anything more on it
            mine = [f for f in found if on_stack(ctx.head, f.mask, stack["xy"], stack["top"], tol)]
            if mine:
                e = yield from S.inspect(ctx, mine[0], prompts, looks=("low",))
                if e is not None and e.ok and e.height_seen >= 0.5:
                    n_now = 1 + int(round(max(e.height - stack["h0"], 0.0) / step_up)) if nest else max(1, int(round(e.height / max(stack["h0"], 1e-3))))
                    ctx.note("stack measured again", {"top": round(e.height, 3), "was": round(stack["top"], 3), "n": n_now, "counted": stack["n"]})
                    stack.update(top=e.height, bottom=max(e.height - stack["h0"], 0.0) if nest else 0.0, n=n_now)
        if stack is None:
            central = [f for f in loose if abs(f.xy[0]) <= 0.2 and f.xy[1] <= 0.02]
            if central:
                base = min(central, key=lambda f: abs(f.xy[0]) + 0.3 * sum(np.hypot(f.xy[0] - g.xy[0], f.xy[1] - g.xy[1]) for g in loose))
                got = yield from _measure(ctx, base, prompts, nest)
                if got is None:
                    break
                stack = {"xy": got[1], "top": got[0].height, "bottom": 0.0, "n": 1, "h0": got[0].height}
            else:  # nothing where both arms reach: carry the one nearest the middle to a free spot there; that is where it then stands
                base = min(loose, key=lambda f: abs(f.xy[0]))
                site = _site([f for f in loose if f is not base], 0.08 if nest else 0.03)
                if site is None:
                    break
                ctx.note("move base to", np.round(site, 3).tolist())
                est = yield from _move(ctx, base, prompts, nest, site, lambda: (TZ + 0.10, TZ + (0.012 if nest else 0.004), (TZ + 0.001) if nest else None),
                                       0.5 if nest else 1.0, tm=tm)
                if est is None:
                    continue
                stack = {"xy": site, "top": est.height, "bottom": 0.0, "n": 1, "h0": est.height}
            ctx.note("base", np.round(stack["xy"], 3).tolist(), "h", round(stack["top"], 3))
            loose = [f for f in loose if f is not base]
        loose.sort(key=lambda f: np.hypot(f.xy[0] - stack["xy"][0], f.xy[1] - stack["xy"][1]))
        if parallel:
            for a in (0, 1):  # both hands off the stack before the two shares start
                if float((ctx.q[a] - ctx.shell.q_wide[a]).abs().max()) > 0.05:
                    yield from S.retreat(ctx, a)
            left = [f for f in loose if f.xy[0] < stack["xy"][0]]
            right = [f for f in loose if f.xy[0] >= stack["xy"][0]]
            yield from ctx.parallel(fetch(0, left), fetch(1, right))
        else:
            for f in loose:
                if ctx.t > 0.86 * budget:
                    break
                est = yield from _move(ctx, f, prompts, nest, stack["xy"], heights, 0.45 if nest else 1.0, tm=tm)
                if est is not None:
                    add(est)
    return stack
