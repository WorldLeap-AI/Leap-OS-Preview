"""'Place the four eggs from the basket into the egg holder, then close the lid.'

One hand (the one on the basket's side) moves the eggs one by one: a wrist look from above the basket measures every egg (head +
wrist masks), the hand takes one across its width a little off its middle so that it hangs upright from the fingers, carries it over a
cup of the holder and lowers its lower end into the cup before letting go. Meanwhile the other hand measures the holder (two top-down
wrist looks: the cups by stereo, the open lid from the visual hull); when the eggs are in, it reaches over the open lid and pushes it
shut from behind. The end is skills.work_until_done: the script's own check (head camera: eggs still outside the holder while the
lid is open; the lid still standing) decides whether more eggs are moved or the lid is pushed again; once it says done, both hands
go home. Everything comes from the instruction words and the cameras; helpers in _fill_egg_holder.py.
"""

import math

import numpy as np

from .. import calib, skills as S
from ..cameras import robot_mask
from ..ground import phrase_prompts, script
from ..motion import safe_joint_move
from . import _fill_egg_holder as H, _fill_egg_holder_rl as RL

TZ = calib.TABLE_Z
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}  # [src:instruction] number words
IN_CUP = 1.5  # [src:hand-set] an egg seen by the head camera within this many measured cup radii of a cup's centre is in that cup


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
    """The basket-side hand: measure the eggs, then take them to the holder's cups one by one, until n_want are in (by the script's
    own count) or the attempts run out. After each release the free hand's side view tells whether the egg went down into its cup;
    one left lying across a cup is taken again from there and put back."""
    head0, excl0 = ctx.mem["head0"]
    # the first look is aimed at the eggs the head camera sees (the basket's own mask centre can be far off: it is large and partly hidden)
    xs = [f.xy[:2] for f in eggs_f if (f.mask & basket_f.mask).sum() > 0.3 * f.mask.sum()] or [f.xy[:2] for f in eggs_f]
    target = np.r_[np.median(np.array(xs), 0) if xs else _mask_xy(basket_f), TZ + 0.04]
    eggs, basket = [], None
    z_def = ctx.mem.get("egg_z")  # the eggs' height in the basket: measured (triangulated) in the first look, never assumed
    tries = 0
    lodged = []  # cups with an egg lying across them
    left = None  # REUSE: the eggs of the last look not yet taken
    # [src:hand-set] attempts per call: the eggs wanted + 10 (a retry count; the script's end loop calls this again while eggs are out)
    while ctx.mem["placed"] < n_want + len(lodged) and tries < n_want + (10 if H.PLACE == "tdrop" else 4):
        tries += 1
        if not bool(np.isfinite(ctx.q.numpy()).all()) or float(np.abs(ctx.q.numpy()).max()) > 6.5:  # the joint readings broke down
            ctx.note("joint readings not finite: stopping")
            break
        hd = ctx.mem.get("holder")
        again = lodged.pop(0) if lodged and hd is not None else None
        fresh = not (again is None and left)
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
            if not ctx.mem.get("looked"):  # the episode's first look: the start frame (hands out of the head camera's way)
                head_rgb, excl = head0, excl0
            else:
                head_rgb, excl = ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q)
            found, b2, info = yield from ctx.call(H.eggs_job, ctx.head, head_rgb, excl, cam, rgb, sm, item_p, src_p, z_def if again is None else hd.plate_z + 0.01)
            ctx.note("eggs", info)
            ctx.mem["looked"] = True
            if info.get("no_height"):  # no egg could be triangulated (and none was before): look again
                left = None
                continue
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
                if "wall_in" not in ctx.mem:
                    ctx.mem["wall_in"] = RL.episode_value(ctx, "wall_in")
                basket = (b2[0], b2[1], b2[1] - ctx.mem["wall_in"])  # [src:rl] the fingers keep WALL_IN inside the measured rim
            if hd is not None:  # eggs already in the holder are not to be taken from the basket again
                # [src:measured] the holder's cups: the measured cup layout + 1.5 cup radii (an egg standing in a cup, seen off its plane)
                r_hold = max(float(np.linalg.norm(np.asarray(h[:2]) - hd.centre)) for h in hd.holes) + 1.5 * hd.cup_r
                found = [e for e in found if np.linalg.norm(e.xy - hd.centre) > r_hold]
            if not found:
                ctx.note("no eggs left to take")
                break
            eggs = found
            z_def = ctx.mem["egg_z"] = float(np.median([e.z for e in eggs]))
            target = np.r_[np.median(np.array([e.xy for e in eggs]), 0), TZ + 0.04]  # the next look: where the eggs left are
            if "egg_w" not in ctx.mem:
                ctx.mem["egg_w"] = float(np.median([e.width for e in eggs]))
                ctx.mem["egg_l"] = float(np.median([e.length for e in eggs]))
            ranked = []  # the eggs by the room their fingers have (most first)
            act = RL.decide(ctx, tries)  # this attempt's decisions (the grasp choice uses act["radial_w"])
            fails = ctx.mem.get("egg_fails", [])  # (p_fill) (egg position, closing heading) of the failed closes so far
            for e in eggs:
                others = [o for o in eggs if o is not e]
                cs = H.egg_grasps(e, others, basket, radial_w=float(act["radial_w"]), roll_k=float(act["roll_k"]))
                near = [a_ for xy_, a_ in fails if float(np.linalg.norm(np.asarray(xy_) - e.xy)) < H.FAIL_NEAR]
                if near and cs:  # this egg failed before: other closing lines first, and other eggs before it
                    for g_ in cs:
                        if any(abs(math.remainder(g_.ang - a_, math.pi)) < math.radians(10.0) for a_ in near):
                            g_.cost += H.FAIL_ANG_COST
                    cs.sort(key=lambda g_: g_.cost)
                if cs:
                    ranked.append((cs[0].cost + H.FAIL_EGG_COST * len(near), e, cs))
            ranked.sort(key=lambda r: r[0])
            if not ranked:
                ctx.note("no grasp on any egg")
                continue
        held = None
        if again is not None:
            act = RL.decide(ctx, tries)
        ctx.note("act", {k: round(v, 4) for k, v in act.items()})
        for _, egg, cands in (ranked if again is None else [(0.0, egg, cands)]):
            ctx.mem["pick_why"] = None
            u_rel, rel_pre = None, None
            if H.PLACE == "tdrop" and hd is not None:
                if hd.info.get("seen_lid"):  # the closing axis over the cups: along the lid, the fingers lean to it
                    u_rel = np.array([hd.v[1], -hd.v[0], 0.0])
                free0 = [k for k in H.cup_order(hd, A) if k not in ctx.mem["cups_used"]]
                if free0:
                    rel_pre = (hd, hd.holes[free0[0]], [hd.holes[j] for j in ctx.mem["cups_used"]])
            held = yield from H.pick_egg(ctx, A, egg, cands, prompts=item_p, act=act, u_rel=u_rel, rel_pre=rel_pre, fresh=fresh)
            if held is not None or ctx.mem.get("pick_why") != "no reach":  # out of reach: the next egg from the same look
                break
        if held is None:
            fl = ctx.mem.pop("last_fail", None)
            if fl is not None:
                ctx.mem.setdefault("egg_fails", []).append(fl)
            if H.PLACE == "tdrop":
                left = None  # a failed grasp has pushed the eggs about: a fresh look before the next one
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
        if H.PLACE == "tdrop":  # hand down and tilted, opened above the cup (the demonstrations' way)
            standing = [hd.holes[j] for j in ctx.mem["cups_used"]]
            e_off = (float(act["e_app"]), held.y_off, float(act["e_third"]) - held.along)  # [src:rl] the held egg's centre in the hand (_fill_egg_holder_rl)
            done, ch, k = False, None, None
            avoid, last = [], None  # (p_fill) poses whose descent was held up: (cup, lean heading, flip); the last plan tried
            while True:
                for wide in (False, True):
                    for k in free:
                        av = tuple((pa, fa) for ka, pa, fa in avoid if ka == k)
                        ch, n = yield from ctx.call(H.plan_tdrop, ctx.arms, A, ctx.q.clone(), hd, hd.holes[k], egg.width, egg.length, tuple(standing), act["tilt"],
                                                    act["h"], act["dt"], act["dl"], e_off, H.lean_dir(hd, A, hd.holes[k]), held.flip, wide, av, pool="cpu")
                        if ch is not None:
                            break
                    if ch is not None:
                        break
                fresh_plan = ch is not None
                if ch is None and last is not None:  # no other pose after a held-up descent: the last one again, letting go where it stops
                    k, ch = last
                if ch is None:
                    break
                done = yield from H.place_tdrop(ctx, held, hd, hd.holes[k], act, ch, retry=fresh_plan and len(avoid) < H.HELD_RETRY)
                if done == "blocked":
                    avoid.append((k, math.radians(float(ch[5]["lean_deg"])), int(ch[5]["flip"])))
                    last = (k, ch)
                    continue
                break
            if ch is not None:
                ctx.mem["letting_go"] = False
                if done == "lost":
                    ctx.result["lost_carry"] = ctx.result.get("lost_carry", 0) + 1
                    left = None
                    continue
                ctx.mem["cups_used"].append(k)
                ctx.mem["placed"] += 1
                ctx.result["placed"] = ctx.mem["placed"]
                continue
            ctx.note("no tilted pose over any cup: the level way")  # (rare) the placement of the earlier versions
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
    if H.LID_EARLY and ctx.mem["placed"] >= n_want:  # (p_fill) its eggs are in: out of the lid's way at once (the lid hand is on its way)
        yield from S.go_home(ctx, arms=(A,))


def lid_arm(ctx, B, holder_f, dst_p, n_want, again=False, into=None):
    """The other hand: measure the holder (cups by stereo, the open lid), then keep out of the way. again: a second measurement (the
    first one found no cups in both top looks, or saw no lid): the looks are taken from other spots. into: the holder measured before
    (its cups keep their numbering): only the lid's measurement is taken over from the new one."""
    c = _mask_xy(holder_f)
    target = np.r_[c, TZ + 0.05]  # [src:hand-set] the looks aim 5 cm above the table at the holder's head-mask centre
    if ctx.shell.hook:  # development records only (the head frame and the holder's mask)
        from ..hull import View

        ctx.shell.hook("look", ctx, {"rgb": ctx.mem["head0"][0], "cam": ctx.head, "view": View(ctx.head, holder_f.mask, None), "kind": "head_holder", "arm": -1})
    looks = []
    # [src:hand-set] camera heights and offsets of the two top looks (a second measurement starts from other offsets)
    offs1 = ((0.0, 0.0), (0.0, -0.04), (0.03, 0.0), (-0.03, 0.0)) if not again else ((0.0, -0.03), (0.03, -0.02), (-0.03, -0.02), (0.0, 0.03))
    p1 = H.top_plan(ctx, B, target, heights=(0.25, 0.28, 0.22, 0.31), offsets=offs1)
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
        # the cups are sized by the measured egg: wait for the other hand's first look at the eggs ([src:hand-set] at most 120 steps)
        yield from S.wait_until(ctx, lambda: "egg_w" in ctx.mem or ctx.mem.get("a_done"), max_steps=120)
        hd, info = yield from ctx.call(H.holder_job, ctx.head, holder_f.mask, looks, dst_p, ctx.mem.get("egg_w"), n_want, side)
        ctx.note("holder", info)
    if hd is None:
        ctx.mem["holder_failed"] = True
        yield from S.retreat(ctx, B)
        return
    if into is not None:
        if hd.info.get("seen_lid"):
            for k in ("v", "u", "lid_back", "lid_front", "lid_top", "lid_half"):
                setattr(into, k, getattr(hd, k))
            into.info.update(seen_lid=True, box=hd.info["box"])
        ctx.note("lid measured again", {"seen": bool(hd.info.get("seen_lid"))})
        yield from S.retreat(ctx, B)
        return
    if not hd.info.get("seen_lid") and not again:  # (p_fill) no lid seen: measure it once more right away, before the eggs come
        # (V5R funnel: all 3 such episodes failed, the leaning hand ran into the lid it did not know of)
        ctx.mem["lid_relooked"] = True
        yield from lid_arm(ctx, B, holder_f, dst_p, n_want, again=True, into=hd)
    hd.info["rim"] = RL.rim(ctx)
    ctx.mem["holder"] = hd
    ctx.mem["holder_failed"] = False
    plan = H.observe_pose_plan(ctx, B, hd) if H.OBSERVE else None
    if plan is not None:  # watch the cups from the side while the other hand places the eggs
        yield from H.look_at(ctx, B, plan, "watch")
        ctx.mem["observer"] = B
    else:
        yield from S.retreat(ctx, B)
    if H.LID_EARLY and hd.info.get("seen_lid"):
        yield from lid_early(ctx, B, hd, n_want)


def lid_early(ctx, B, hd, n_want):
    """(p_fill) The lid hand gets behind the open lid while the egg hand lets go of the last egg and leaves: the push itself still
    waits until the egg hand is clear of the holder (close_lid). The lid stands between the two hands meanwhile."""
    yield from S.wait_until(ctx, lambda: ctx.mem["placed"] + int(bool(ctx.mem.get("letting_go"))) >= n_want or ctx.mem.get("a_done"))
    if ctx.mem.get("a_done") and ctx.mem["placed"] < n_want:
        return
    plan = yield from ctx.call(H.lid_push_plan, ctx.arms, B, ctx.q.clone(), hd, pool="cpu")
    if plan is None:
        return
    ok = yield from H.lid_approach(ctx, B, plan)
    if ok:
        ctx.mem["lid_ready"] = (B, plan)


def close_lid(ctx, A, B, hd):
    """The lid, once the eggs are in: pushed shut by the free hand if it reaches, else by the egg hand; the other one goes home. The
    pushing hand does not: it backs out of the head camera's view, and the reset comes after the script's own check."""
    if not hd.info.get("seen_lid"):
        ctx.note("lid: none seen standing open")
        return False
    plans = {}
    ready = ctx.mem.pop("lid_ready", None)  # (arm, plan): that hand is already behind the lid (lid_early)
    if ready is not None and float((ctx.q[ready[0]] - ctx.tq[ready[0]]).abs().max()) < 0.05:
        plans[ready[0]] = ready[1]
        ctx.note("lid: hand already behind the lid", ready[0])
    else:
        ready = None
        for arm in (B, A):
            plans[arm] = yield from ctx.call(H.lid_push_plan, ctx.arms, arm, ctx.q.clone(), hd, pool="cpu")
            if plans[arm] is not None:
                break
    arm = next((a for a in (B, A) if plans.get(a) is not None), None)
    if arm is None:
        ctx.note("lid: no plan for either hand")
        return False

    def push():
        clear = lambda: S.other_far(ctx, arm, hd.centre, 0.22)  # noqa: E731
        if ready is None:
            yield from S.wait_until(ctx, clear, max_steps=40)
            ok = yield from H.push_lid(ctx, arm, hd, plans[arm])
        else:  # behind the lid already: only the push waits for the other hand
            ok = yield from H.push_lid(ctx, arm, hd, plans[arm], placed=True, wait=lambda: S.wait_until(ctx, clear, max_steps=40))
        ctx.mem["lid_pushed"] = ctx.mem.get("lid_pushed", 0) + 1
        # on the way home, stopped as soon as the head camera sees the lid and the cups again (the check looks from there), and short
        # of the start pose in any case: the reset comes after the script's check ([src:hand-set] 0.15 rad short)
        pts = np.concatenate([H.lid_points(hd), np.array([np.r_[np.asarray(h_[:2]), hd.plate_z] for h_ in hd.holes])]) if hd.info.get("seen_lid") \
            else np.array([np.r_[np.asarray(h_[:2]), hd.plate_z] for h_ in hd.holes])
        q0 = ctx.q_start[arm]

        def stop():
            if float((ctx.q[arm] - q0).abs().max()) < 0.15:
                return "near home"
            return "seen" if S.head_sees(ctx, pts)[0] else None

        m = safe_joint_move(ctx.arms, arm, ctx.q[arm], q0, 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.02, cap=80, what="clear_view")
        why = yield from ctx.run({arm: m}, "clear_view", until=stop)
        if why:
            ctx.tq[arm] = ctx.q[arm].clone()
        return ok

    got = yield from ctx.parallel(push(), S.go_home(ctx, arms=(1 - arm,)))
    return got[0]


def _see_scene(ctx, item_p, src_p, dst_p, n_want):
    """The start frame and SAM 3 on the head image: eggs, the holder, the basket. -> (eggs, holder_f, basket_f)."""
    # the start frame: the hands are at their start pose, at the edges of the head camera's view (the robot model masks them out)
    ctx.mem["head0"] = (ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q))
    eggs = yield from S.see(ctx, item_p, threshold=0.2, max_area=5000)
    if n_want is None or len(eggs) < n_want:  # the hands at their start pose hide the table's sides from the head camera: move them out and look again
        yield from S.observe_pose(ctx)
        ctx.mem["head0"] = (ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q))
        eggs = yield from S.see(ctx, item_p, threshold=0.2, max_area=5000)
    holders = yield from S.see(ctx, dst_p, consensus=True, threshold=0.1, min_area=400, max_area=40000)
    baskets = yield from S.see(ctx, src_p, threshold=0.1, min_area=400, max_area=60000)
    holder_f, basket_f = _choose(holders, baskets, eggs)
    return eggs, holder_f, basket_f


def _clear_view(ctx, pts):
    """A check looks from where the hands are when the head camera sees these places; otherwise the hands move out of its way first."""
    ok, share = S.head_sees(ctx, pts)
    if not ok:
        ctx.note("check: head view blocked", round(share, 2))
        yield from S.observe_pose(ctx)


def eggs_outside(ctx, hd, basket_f, item_p):
    """The head camera's eggs that are not in a cup of the holder (in the basket, on the table, lying on the holder). -> [Found]."""
    pts = [np.r_[np.asarray(h[:2]), hd.plate_z] for h in hd.holes] + [np.r_[_mask_xy(basket_f), TZ + 0.02]]  # [src:hand-set] basket: 2 cm up
    yield from _clear_view(ctx, np.array(pts))
    founds = yield from S.see(ctx, item_p, threshold=0.2, max_area=5000)
    # an egg standing in a cup: its mask's centre lies about half its measured length above the plate
    z_in = hd.plate_z + 0.5 * float(ctx.mem["egg_l"]) if "egg_l" in ctx.mem else hd.plate_z
    out = []
    for f in founds:
        u, v = H.centroid_px(f.mask)
        P = ctx.head.to_plane(np.array([u]), np.array([v]), z_in)[0]
        if np.isfinite(P).all() and min(float(np.linalg.norm(P[:2] - np.asarray(h[:2]))) for h in hd.holes) < IN_CUP * hd.cup_r:
            continue
        out.append(f)
    ctx.note("check: eggs seen", len(founds), "outside the cups", len(out))
    return out


@script(r"place the (?P<count>\w+) (?P<item>[a-z]+?)s? from the (?P<src>[a-z ]+?) into the (?P<dst>[a-z ]+?),? then close the (?P<lid>[a-z]+)")
def fill_and_close(ctx, count, item, src, dst, lid):
    n_want = WORDS.get(count.lower()) or (int(count) if count.isdigit() else None)  # [src:instruction] how many eggs
    item_p = [item.lower()]
    src_p = phrase_prompts(src)
    dst_p = phrase_prompts(dst) + [w for w in ("box", "container") if w not in phrase_prompts(dst)]
    eggs, holder_f, basket_f = yield from _see_scene(ctx, item_p, src_p, dst_p, n_want)
    nap = 8  # [src:hand-set] nothing found: look again after 8 steps, then 16, 32 ... (at most 200), never giving up
    while holder_f is None or basket_f is None:
        ctx.note("not found", {"holder": holder_f is not None, "basket": basket_f is not None})
        ctx.result["fail"] = "scene"
        yield from ctx.steps(nap)
        nap = min(2 * nap, 200)
        eggs, holder_f, basket_f = yield from _see_scene(ctx, item_p, src_p, dst_p, n_want)
    ctx.result.pop("fail", None)
    if n_want is None:  # no number in the instruction: the eggs the head camera sees
        n_want = len(eggs)
    A = 0 if basket_f.xy[0] < holder_f.xy[0] else 1
    ctx.note("arms", {"eggs": A, "lid": 1 - A, "basket": np.round(basket_f.xy[:2], 3).tolist(), "holder": np.round(holder_f.xy[:2], 3).tolist()})
    ctx.mem.update(placed=0, cups_used=[], a_done=False, lid_pushed=0, lid_unpushable=False, eggs_stuck=False, egg_rounds=0, item_p=item_p)
    ref_top = int(np.nonzero(holder_f.mask.any(1))[0].min())
    yield from ctx.parallel(egg_arm(ctx, A, basket_f, item_p, src_p, n_want, eggs), lid_arm(ctx, 1 - A, holder_f, dst_p, n_want))

    def check(c):
        """Done = every egg the script could put in is in and the lid is shut. Eggs: while fewer than wanted are in (the script's own
        count of releases over a cup) and the lid is still open, the head camera looks for eggs outside the cups. Lid: measured
        standing open and not pushed yet = not done; after a push (or when no hand can push it) the head camera says whether
        something of the holder still stands high (lid_open_px)."""
        hd = c.mem.get("holder")
        if hd is None:
            return False, ("holder", None)
        if c.mem["placed"] < n_want and not c.mem["eggs_stuck"] and not c.mem["lid_pushed"]:
            out = yield from eggs_outside(c, hd, basket_f, item_p)
            if out:
                return False, ("eggs", out)
        if not hd.info.get("seen_lid") and not c.mem.get("lid_relooked"):
            # the measurement saw no lid standing: the head camera compares the holder's top row with the start frame's
            yield from _clear_view(c, np.array([np.r_[np.asarray(h[:2]), hd.plate_z] for h in hd.holes]))
            still, info = yield from H.lid_open_px(c, dst_p, ref_top)
            c.note("lid check (none measured)", still, info)
            if still:
                return False, ("lid unmeasured", info)
        if hd.info.get("seen_lid"):
            if not c.mem["lid_pushed"] and not c.mem["lid_unpushable"]:
                return False, ("lid", "measured open, not pushed yet")
            pts = H.lid_points(hd)
            yield from _clear_view(c, np.concatenate([pts, np.array([np.r_[np.asarray(h[:2]), hd.plate_z] for h in hd.holes])]))
            still, info = yield from H.lid_open_px(c, dst_p, ref_top)
            c.note("lid check", still, info)
            if still:
                return False, ("lid", info)
        return True, None

    def repair(c, what):
        kind = what[0]
        if kind == "holder":  # measure the holder again, from other spots
            yield from lid_arm(c, 1 - A, holder_f, dst_p, n_want, again=True)
            return True
        if kind == "lid unmeasured":  # something stands high: measure the lid once more (the cups keep their numbering)
            c.mem["lid_relooked"] = True
            yield from lid_arm(c, 1 - A, holder_f, dst_p, n_want, again=True, into=c.mem["holder"])
            return True
        hd = c.mem["holder"]
        if kind == "eggs":
            if not [k for k in H.cup_order(hd, A) if k not in c.mem["cups_used"]]:
                c.mem["eggs_stuck"] = True
                return False
            before = c.mem["placed"]
            c.mem["egg_rounds"] += 1
            # the hand on the eggs' side of the holder takes them (an egg dropped beyond the holder is the other hand's)
            side_a = float(basket_f.xy[0] - holder_f.xy[0])
            mine = [f for f in what[1] if (float(f.xy[0]) - float(hd.centre[0])) * side_a >= 0.0]
            other = [f for f in what[1] if (float(f.xy[0]) - float(hd.centre[0])) * side_a < 0.0]
            arm, eggs_r = (A, mine) if len(mine) >= len(other) else (1 - A, other)
            c.note("egg round", {"arm": arm, "eggs": len(eggs_r), "of": len(what[1])})
            yield from egg_arm(c, arm, basket_f, item_p, src_p, before + len(eggs_r), eggs_r)
            if c.mem["placed"] == before:  # the round put nothing in (no egg found or reached): the lid next
                c.mem["eggs_stuck"] = True
            return True
        pushed = c.mem["lid_pushed"]
        ok = yield from close_lid(c, A, 1 - A, hd)
        if c.mem["lid_pushed"] == pushed:  # no hand could push it: from now on the camera judges whether it is shut
            c.mem["lid_unpushable"] = True
        c.result["lid"] = ok
        return ok

    yield from S.work_until_done(ctx, check, repair)
