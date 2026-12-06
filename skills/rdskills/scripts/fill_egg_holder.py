"""'Place the four eggs from the basket into the egg holder, then close the lid.'

One hand (the one on the basket's side) moves the eggs one by one: a wrist look from above the basket measures every egg (head +
wrist masks), the hand takes one across its width a little off its middle so that it hangs upright from the fingers, carries it over a
cup of the holder and lowers its lower end into the cup before letting go. Meanwhile the other hand measures the holder (two top-down
wrist looks: the cups by stereo, the open lid from the visual hull); when the eggs are in, it reaches over the open lid and pushes it
shut from behind. Both hands then go home (and if the episode still runs, the lid is checked once more).
Everything comes from the instruction words and the cameras; helpers in _fill_egg_holder.py.
"""

import math

import numpy as np

from .. import calib, skills as S
from ..cameras import robot_mask
from ..ground import phrase_prompts, script
from . import _fill_egg_holder as H

TZ = calib.TABLE_Z
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
STEP_BUDGET = 700  # the task's step limit (scoring rule): a new egg is started only if it can be finished in time
EGG_STEPS = 135  # one look + pick + carry + place, measured on held-out layouts
LID_STEPS = 0  # the lid is pushed after the eggs if time is left (it counts only once every egg is in, which needs the time anyway)


def _mask_xy(f):
    return np.asarray(f.xy[:2], dtype=np.float64)


def _choose(founds_holder, founds_basket, eggs):
    """The basket: the candidate whose head mask holds most egg masks; the holder: the best other candidate not on the basket."""
    import cv2

    def holds(f):
        d = cv2.dilate(f.mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        return sum(int((e.mask & d).sum() > 0.5 * e.mask.sum()) for e in eggs)

    basket = max(founds_basket, key=lambda f: (holds(f), f.score)) if founds_basket else None
    holder = None
    for f in founds_holder:
        if basket is not None and (f.mask & basket.mask).sum() > 0.3 * f.mask.sum():
            continue
        if any((f.mask & e.mask).sum() > 0.6 * f.mask.sum() for e in eggs):  # an egg, not the holder
            continue
        holder = f
        break
    return holder, basket


def egg_arm(ctx, A, basket_f, item_p, src_p, n_want, eggs_f=()):
    """The basket-side hand: measure the eggs, then take them to the holder's cups one by one. After each release the free hand's
    side view tells whether the egg went down into its cup; one left lying across a cup is taken again from there and put back."""
    head0, excl0 = ctx.mem["head0"]
    # the first look is aimed at the eggs the head camera sees (the basket's own mask centre can be far off: it is large and partly hidden)
    xs = [f.xy[:2] for f in eggs_f if (f.mask & basket_f.mask).sum() > 0.3 * f.mask.sum()] or [f.xy[:2] for f in eggs_f]
    target = np.r_[np.median(np.array(xs), 0) if xs else _mask_xy(basket_f), TZ + 0.04]
    eggs, basket, z_def = [], None, TZ + 0.035
    tries = 0
    lodged = []  # cups with an egg lying across them
    left = None  # REUSE: the eggs of the last look not yet taken
    while ctx.mem["placed"] < n_want + len(lodged) and ctx.t < STEP_BUDGET - EGG_STEPS - LID_STEPS and tries < n_want + 4:
        tries += 1
        if not bool(np.isfinite(ctx.q.numpy()).all()) or float(np.abs(ctx.q.numpy()).max()) > 6.5:  # the joint readings broke down
            ctx.note("joint readings not finite: stopping")
            break
        hd = ctx.mem.get("holder")
        again = lodged.pop(0) if lodged and hd is not None else None
        if again is None and left:  # the eggs the last look saw, less the one taken (the wrist look at the pre-grasp catches a nudged one)
            found, b2 = left, None
            ctx.note("eggs from the last look", len(found))
        else:
            look_at = np.r_[hd.holes[again][:2], hd.plate_z] if again is not None else target
            plan = H.top_plan(ctx, A, look_at, heights=(0.27, 0.30, 0.24, 0.34) if again is not None else (0.30, 0.27, 0.34, 0.24))
            if plan is None:
                ctx.note("no look over the", "cup" if again is not None else "basket")
                break
            cam, rgb, sm = yield from H.look_at(ctx, A, plan, "cup_again" if again is not None else "basket")
            if ctx.mem["placed"] == 0 and not eggs:
                head_rgb, excl = head0, excl0
            else:
                head_rgb, excl = ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q)
            found, b2, info = yield from ctx.call(H.eggs_job, ctx.head, head_rgb, excl, cam, rgb, sm, item_p, src_p, z_def if again is None else hd.plate_z + 0.01)
            ctx.note("eggs", info)
        left = None
        if again is not None:  # the egg lying across that cup
            found = [e for e in found if np.linalg.norm(e.xy - hd.holes[again][:2]) < 0.035]
            if not found:
                ctx.note("nothing lying on cup", again)
                continue
            egg = found[0]
            cands = H.egg_grasps(egg, [], None, dz=0.010)
        else:
            if b2 is not None:
                basket = b2
            if hd is not None:  # eggs already in the holder are not to be taken from the basket again
                found = [e for e in found if np.linalg.norm(e.xy - hd.centre) > 0.075]
            if not found:
                ctx.note("no eggs left to take")
                break
            eggs = found
            z_def = float(np.median([e.z for e in eggs]))
            target = np.r_[np.median(np.array([e.xy for e in eggs]), 0), TZ + 0.04]  # the next look: where the eggs left are
            if "egg_w" not in ctx.mem:
                ctx.mem["egg_w"] = float(np.median([e.width for e in eggs]))
            ranked = []  # the eggs by the room their fingers have (most first)
            for e in eggs:
                others = [o for o in eggs if o is not e]
                cs = H.egg_grasps(e, others, basket)
                if cs:
                    ranked.append((cs[0].cost, e, cs))
            ranked.sort(key=lambda r: r[0])
            if not ranked:
                ctx.note("no grasp on any egg")
                continue
        held = None
        for _, egg, cands in (ranked if again is None else [(0.0, egg, cands)]):
            ctx.mem["pick_why"] = None
            held = yield from H.pick_egg(ctx, A, egg, cands, prompts=item_p)
            if held is not None or ctx.mem.get("pick_why") != "no reach":  # out of reach: the next egg from the same look
                break
        if held is None:
            continue
        if H.REUSE and again is None:
            left = [e for e in eggs if e is not egg]
        yield from S.wait_until(ctx, lambda: ctx.mem.get("holder") is not None or ctx.mem.get("holder_failed"), max_steps=150)
        hd = ctx.mem.get("holder")
        if hd is None:
            ctx.note("no holder: letting the egg back down")
            yield from S.release(ctx, A)
            break
        if again is not None and again in ctx.mem["cups_used"]:
            ctx.mem["cups_used"].remove(again)
            ctx.mem["placed"] -= 1
        free = [k for k in H.cup_order(hd, A) if k not in ctx.mem["cups_used"]]
        drop = 0.5 * egg.length + abs(held.off)
        # carry high enough that the turning hand (its body reaches ~3 cm above and below the TCP) and the egg pass over the open lid
        # (no lid seen standing: carry high anyway, something tall may be there)
        carry_z = max(TZ + 0.12 + drop, hd.plate_z + 0.05 + drop, (hd.lid_top + 0.05) if hd.info.get("seen_lid") else TZ + 0.25) + 0.004
        standing = [hd.holes[j] for j in ctx.mem["cups_used"]]
        options = []
        R_now = ctx.arms.fk(A, ctx.q[A])[1]
        for k in free:  # every free cup the hand can reach cleanly; the most constrained one first (the others stay reachable)
            if H.PLACE == "drop":
                ch, n = yield from ctx.call(H.plan_drop, ctx.arms, A, ctx.q.clone(), R_now, hd, hd.holes[k], carry_z, egg.width, egg.length, tuple(standing), pool="cpu")
            else:
                ch, n = yield from ctx.call(H.plan_place, ctx.arms, A, ctx.q.clone(), hd, hd.holes[k], carry_z, egg.width, egg.length, tuple(standing), pool="cpu")
            if ch is not None:
                options.append((n, k, ch))
        done = False
        if options:
            n, k, ch = min(options, key=lambda o: o[0])
            obs = ctx.mem.get("observer")
            done = yield from H.place_egg(ctx, held, hd, hd.holes[k], carry_z, observer=obs, prompts=item_p, standing=standing, plan=(ch, n))
            if done == "lost":  # it slipped out on the way (not over the holder): the next one, the cup is still free
                ctx.result["lost_carry"] = ctx.result.get("lost_carry", 0) + 1
                left = None  # it may have fallen back among the others: look again
                continue
            if done:
                ctx.mem["cups_used"].append(k)
                ctx.mem["placed"] += 1
                ctx.result["placed"] = ctx.mem["placed"]
                if H.REPICK and ctx.mem.pop("cup_state", None) == "across":  # left lying across the cup: take it again
                    lodged.append(k)
        if not done:
            ctx.note("no cup to put it in")
            yield from S.release(ctx, A)
            break
    ctx.mem["a_done"] = True


def lid_arm(ctx, B, holder_f, dst_p, n_want):
    """The other hand: measure the holder (cups by stereo, the open lid), then keep out of the way."""
    c = _mask_xy(holder_f)
    target = np.r_[c, TZ + 0.05]
    if ctx.shell.hook:  # development records only (the head frame and the holder's mask)
        from ..hull import View

        ctx.shell.hook("look", ctx, {"rgb": ctx.mem["head0"][0], "cam": ctx.head, "view": View(ctx.head, holder_f.mask, None), "kind": "head_holder", "arm": -1})
    looks = []
    p1 = H.top_plan(ctx, B, target, heights=(0.25, 0.28, 0.22, 0.31), offsets=((0.0, 0.0), (0.0, -0.04), (0.03, 0.0), (-0.03, 0.0)))
    if p1 is not None:
        looks.append((yield from H.look_at(ctx, B, p1, "holder_top1")))
        cpos = p1["E"][:3, 3]
        sx = 1.0 if B == 1 else -1.0
        offs = tuple((cpos[0] - target[0] + dx, cpos[1] - target[1] + dy) for dx, dy in ((sx * 0.06, 0.0), (0.0, -0.06), (-sx * 0.06, 0.0), (sx * 0.05, -0.04)))
        p2 = H.top_plan(ctx, B, target, heights=(float(cpos[2] - target[2]),), offsets=offs)
        if p2 is not None:
            looks.append((yield from H.look_at(ctx, B, p2, "holder_top2")))
    side = None
    ps = ctx.rig.plan_look(B, target + np.array([0.0, 0.0, 0.03]), ctx.q[B], dists=(0.30, 0.34, 0.26), elevs_deg=(18.0, 24.0, 30.0), azims_deg=(90.0, 75.0, 105.0, 60.0))
    if ps is not None:
        side = yield from H.look_at(ctx, B, ps, "holder_side")
    hd = None
    if looks:
        hd, info = yield from ctx.call(H.holder_job, ctx.head, holder_f.mask, looks, dst_p, ctx.mem.get("egg_w"), n_want, side)
        ctx.note("holder", info)
    if hd is None:
        ctx.mem["holder_failed"] = True
        yield from S.retreat(ctx, B)
        return
    ctx.mem["holder"] = hd
    plan = H.observe_pose_plan(ctx, B, hd) if H.OBSERVE else None
    if plan is not None:  # watch the cups from the side while the other hand places the eggs
        yield from H.look_at(ctx, B, plan, "watch")
        ctx.mem["observer"] = B
    else:
        yield from S.retreat(ctx, B)


def close_lid(ctx, A, B, hd):
    """The lid, once the eggs are in: pushed shut by the free hand if it reaches, else by the egg hand; the other one goes home."""
    if not hd.info.get("seen_lid"):
        ctx.note("lid: none seen standing open")
        return False
    plans = {}
    for arm in (B, A):
        plans[arm] = yield from ctx.call(H.lid_push_plan, ctx.arms, arm, ctx.q.clone(), hd, pool="cpu")
        if plans[arm] is not None:
            break
    arm = next((a for a in (B, A) if plans.get(a) is not None), None)
    if arm is None:
        ctx.note("lid: no plan for either hand")
        return False

    def push():
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, hd.centre, 0.22), max_steps=40)
        ok = yield from H.push_lid(ctx, arm, hd, plans[arm])
        yield from S.go_home(ctx, arms=(arm,))
        return ok

    got = yield from ctx.parallel(push(), S.go_home(ctx, arms=(1 - arm,)))
    return got[0]


@script(r"place the (?P<count>\w+) (?P<item>[a-z]+?)s? from the (?P<src>[a-z ]+?) into the (?P<dst>[a-z ]+?),? then close the (?P<lid>[a-z]+)")
def fill_and_close(ctx, count, item, src, dst, lid):
    n_want = WORDS.get(count.lower(), 4)
    item_p = [item.lower()]
    src_p = phrase_prompts(src)
    dst_p = phrase_prompts(dst) + [w for w in ("box", "container") if w not in phrase_prompts(dst)]
    # the start frame: the hands are at their start pose, at the edges of the head camera's view (the robot model masks them out)
    ctx.mem["head0"] = (ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q))
    eggs = yield from S.see(ctx, item_p, threshold=0.2, max_area=5000)
    if len(eggs) < n_want:  # the hands at their start pose hide the table's sides from the head camera: move them out and look again
        yield from S.observe_pose(ctx)
        ctx.mem["head0"] = (ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q))
        eggs = yield from S.see(ctx, item_p, threshold=0.2, max_area=5000)
    holders = yield from S.see(ctx, dst_p, consensus=True, threshold=0.1, min_area=400, max_area=40000)
    baskets = yield from S.see(ctx, src_p, threshold=0.1, min_area=400, max_area=60000)
    holder_f, basket_f = _choose(holders, baskets, eggs)
    if holder_f is None or basket_f is None:
        ctx.note("not found", {"holder": holder_f is not None, "basket": basket_f is not None})
        ctx.result["fail"] = "scene"
        yield from S.hold(ctx)
    A = 0 if basket_f.xy[0] < holder_f.xy[0] else 1
    ctx.note("arms", {"eggs": A, "lid": 1 - A, "basket": np.round(basket_f.xy[:2], 3).tolist(), "holder": np.round(holder_f.xy[:2], 3).tolist()})
    ctx.mem.update(placed=0, cups_used=[], a_done=False)
    ref_top = int(np.nonzero(holder_f.mask.any(1))[0].min())
    yield from ctx.parallel(egg_arm(ctx, A, basket_f, item_p, src_p, n_want, eggs), lid_arm(ctx, 1 - A, holder_f, dst_p, n_want))
    if ctx.mem.get("holder") is not None:
        ctx.result["lid"] = yield from close_lid(ctx, A, 1 - A, ctx.mem["holder"])

    def repair(c):
        hd = c.mem.get("holder")
        if hd is None:
            return False
        still, info = yield from H.lid_open_px(c, dst_p, ref_top)
        c.note("lid check", still, info)
        if not still:
            return False
        yield from close_lid(c, A, 1 - A, hd)
        return True

    yield from S.finish(ctx, repair=repair, rounds=1)
