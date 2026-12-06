"""'Pour all the <things> from the <cup> into the <vase>.' (pour_balls_into_vase): find the source and the target, measure both with
wrist looks, take the source from the side with the hand that can also pour (planned before it moves), carry it upright to beside the
target, tip it with its lip just above the target's mouth until everything has rolled out, turn it back upright, stand it back where it
was and send both hands home. This is the manner of the official human demonstrations (a side grasp, the hand rolling about its own
pointing direction, the cup put back on the table). Everything comes from the instruction and the images: the target's mouth is the top
of its measured hull, the source's lip the top of its own; nothing about which objects these are."""

import math
import os

import numpy as np

from .. import calib, grasp as G, objects as O, pouring as PR, skills as S, tipping as PB
from ..ground import phrase_prompts, script
from ..motion import Grip, JointMove, Line, Path

TZ = calib.TABLE_Z
LOOKS = ("low", "top")
# the target also from another side: with views only from the robot's side its hull runs long along the line of sight near the top,
# and the hand rolled over its mouth then has to keep away from hull that is not there
LOOKS_DST = tuple(os.environ.get("RDSK_PB_LOOKS_DST", "low,top,side").split(","))
# where the fingers close on the source, as a share of its measured height: a cup with loose things in it has its weight low, and a
# hold near the weight keeps it from swinging when it is carried (common sense, not a measured number of any object)
GRASP_FRAC = float(os.environ.get("RDSK_PB_GRASP_FRAC", "0.4"))
LIFT = 0.04
V_CARRY = float(os.environ.get("RDSK_PB_VCARRY", "0.013"))  # m per step with the source in the hand (short and brisk: a pinch slips over time)
# hand pitches (down) to try for the side grasp: near its own base a level hand cannot get low enough (the wrist joint stops)
SIDE_TILTS = tuple(math.radians(float(v)) for v in os.environ.get("RDSK_PB_TILTS", "0,15,30,40").split(","))
GOOD_DZ = float(os.environ.get("RDSK_PB_GOOD_DZ", "0.02"))  # lip at most this much above its aim point where the balls leave: take it
# the turn over the target (tipping.plan_tip): lip this far short of the mouth's middle and this high above it; deg per step where things
# roll out (and that range)
_E = os.environ.get


def tilt_steps(spec, th_end):
    """Cup angles (rad), one per control step, from 'from_deg:deg_per_step,...' (each rate holds from its angle to the next one's)."""
    seg = sorted((float(a), float(r)) for a, r in (x.split(":") for x in spec.split(",")))
    out, th = [], 0.0
    while th < th_end - 1e-6:
        out.append(th)
        th += next(r for a, r in reversed(seg) if th >= a - 1e-9)
    return np.radians(out + [th_end])


# where the balls leave (~85-105 deg: the low wall of a cup that widens upwards slopes down past ~83 deg) the turn is slow, so that they
# trickle out one by one at a walking pace (the official human demonstrations: the cup tips slowly, the balls gather at the lip and roll
# over it one after another); before that it can be brisker. Held-out traces (s101): balls that left fast crossed the mouth 3 cm off.
TIP_PROFILE = _E("RDSK_PB_PROFILE", "0:2.0,45:1.2,80:0.4,105:2.0")
TIP_KW = dict(back=float(_E("RDSK_PB_BACK", "0.018")), lip_up=float(_E("RDSK_PB_LIP_UP", "0.010")),
              profile=tilt_steps(TIP_PROFILE, float(_E("RDSK_PB_TH_END", "130"))))
# the vase's mouth: the middle of its hull's top band, unless that is this far from the middle of its footprint - then the footprint's
# (an upright vase's mouth is over its middle; the top band runs long along the lines of sight and its middle was off by 9-20 mm in a
# third of the held-out layouts, the footprint's by at most 6 mm)
MOUTH_TOL = float(_E("RDSK_PB_MOUTH_TOL", "0.007"))
ROUND_HULL = bool(int(_E("RDSK_PB_ROUND", "1")))


def round_hull(points, c, slab=0.005, n_dir=36, q=30.0, margin=0.006):
    """The target's hull trimmed to what a body of revolution about the vertical through c (its footprint's middle) can be: in each 5 mm
    slab, points farther from the axis than the slab's half-width in its narrower directions (the q-th percentile of the half-widths over
    n_dir directions) + margin are dropped. Common sense about the category: a vase is turned or thrown, round (or nearly) about its axis.
    Why: seen only from a few nearby directions, a visual hull runs long along the lines of sight - near the top (narrow neck, wide body
    below) by 1-2 cm, and a hand rolled over the mouth then keeps away from hull that is not there (held-out: the lip had to pour from
    4.5-6.5 cm above the mouth instead of 1.5-2)."""
    c = np.asarray(c, dtype=np.float64)[:2]
    P = np.asarray(points, dtype=np.float64)
    U = np.stack([np.cos(np.linspace(0.0, 2.0 * np.pi, n_dir, endpoint=False)), np.sin(np.linspace(0.0, 2.0 * np.pi, n_dir, endpoint=False))], 1)
    keep = np.ones(len(P), bool)
    z0 = float(P[:, 2].min())
    k = np.floor((P[:, 2] - z0) / slab).astype(int)
    for j in np.unique(k):
        m = k == j
        if m.sum() < 8:
            continue
        D = P[m, :2] - c
        r = float(np.percentile((D @ U.T).max(0), q)) + margin
        keep[np.flatnonzero(m)[np.linalg.norm(D, axis=1) > r]] = False
    return P[keep]


def _off_edge(f, margin=3):
    """Whether a head-image mask stays off the image's left, right and bottom edges (what touches them is the rig or the room, not a
    thing standing on the table in front of the robot)."""
    m = f.mask
    return not (m[:, :margin].any() or m[:, -margin:].any() or m[-margin:, :].any())


def _truth(ctx, tag):
    """Development record only (the official route has no hook): where everything really is."""
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": tag})


def _hand_note(ctx, a, tag):
    """Where the hand is (FK of the joint readings) - and, in development only, where everything really is at the same moment."""
    p, R = ctx.arms.fk(a, ctx.q[a])
    ctx.note("hand", tag, np.round(p.numpy(), 4).tolist(), np.round(R.numpy(), 4).tolist())
    _truth(ctx, tag)


def _tracer(ctx, every=2):
    """Development record only: where everything is every few steps while the cup turns (the official route has no hook: does nothing)."""
    def f():
        if ctx.shell.hook and ctx.t % every == 0:
            ctx.shell.hook("all", ctx, {"tag": "t%d" % ctx.t})
        return None
    return f


def _overlap(m1, m2):
    return float((m1 & m2).sum()) / max(1.0, float(min(m1.sum(), m2.sum())))


def _pair(f_src, f_dst, items):
    """Source and target together: the pair of different things whose two SAM scores add up highest (a thing can score for both
    phrases, e.g. a dark vase for 'cup' about as high as the cup itself; taking each phrase's best on its own then leaves the target to
    whatever is next). When no target candidate is left, the tallest other thing on the table (from the first coarse look; a container
    one pours into stands up from the table). -> (source Found, target Found, how)"""
    best = None
    for a in f_src:
        for b in f_dst:
            if _overlap(a.mask, b.mask) >= 0.3:
                continue
            if best is None or a.score + b.score > best[0]:
                best = (a.score + b.score, a, b)
    if best is not None:
        return best[1], best[2], "sam pair"
    if not f_src:
        return None, None, None
    src_f = f_src[0]
    tall = [f for f in items if _overlap(f.mask, src_f.mask) < 0.3 and f.coarse is not None and f.coarse.ok and f.coarse.height > 0.06]
    tall.sort(key=lambda f: -f.coarse.height)
    return (src_f, tall[0], "tallest") if tall else (src_f, None, None)


def _lines(ctx, a, legs, grip, v):
    """Run straight legs (name, p0, p1, R0, R1) one after another; a leg the IK cannot follow becomes a joint move to its end."""
    for name, pa, pb, Ra, Rb, q_end in legs:
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        m = Line(ctx.arms, a, ctx.q[a], pa, pb, Ra, grip, v=v, R1=Rb, lim=0.05, eased=name.endswith("carry"), cap=0, what=name)
        if not m.ok:
            if q_end is None:
                Rq = Rb if Rb is not None else Ra
                q_end, ok = ctx.arms.solve(a, pb, Rq, ctx.q[a])
                if not ok:
                    ctx.note(name + ": no way", np.round(pb, 3).tolist())
                    return False
            m = JointMove(q_end, grip, v=0.05, tol=0.02, cap=120, what=name + "_joint")
        yield from ctx.run({a: m}, name)
    return True


def _carry_legs(p, R, p_to, R_to, q_to=None):
    top = max(p[2], p_to[2])
    return (("up", p, np.array([p[0], p[1], top]), R, None, None),
            ("carry", np.array([p[0], p[1], top]), np.array([p_to[0], p_to[1], top]), R, R_to, None),
            ("down", np.array([p_to[0], p_to[1], top]), p_to, R_to, None, q_to))


@script(r"pour all (?:of )?the (?P<stuff>[^,.]+?) (?:out )?from the (?P<src>[^,.]+?) into the (?P<dst>[^,.]+?)\s*\.?\s*$")
def pour_all_into(ctx, stuff, src, dst):
    arms = ctx.arms
    p_src, p_dst = phrase_prompts(src), phrase_prompts(dst)
    yield from S.observe_pose(ctx)
    _truth(ctx, "start")
    f_src = yield from S.see(ctx, p_src, threshold=0.1)
    f_dst = yield from S.see(ctx, p_dst, threshold=0.05)
    items = yield from S.scene(ctx)
    if not f_src:  # the phrase scored low on what is there (a cup seen from above, things in it): look again with a low bar
        f_src = [f for f in (yield from S.see(ctx, p_src, threshold=0.02)) if _off_edge(f)]
        ctx.note("source: second look with a low bar", len(f_src))
    src_f, dst_f, how = _pair(f_src, f_dst, items)
    if src_f is None:
        ctx.result["fail"] = "source not found"
        yield from S.hold(ctx)
    if dst_f is None:
        ctx.result["fail"] = "target not found"
        yield from S.hold(ctx)
    ctx.note("source and target", how, round(src_f.score, 3), np.round(src_f.xy[:2], 3).tolist(), round(dst_f.score, 3), np.round(dst_f.xy[:2], 3).tolist())

    # measure both: one arm each when they are on different sides, at the same time
    a_s = 1 if src_f.xy[0] > 0 else 0
    a_d = 1 if dst_f.xy[0] > 0 else 0
    if a_s != a_d and abs(src_f.xy[0] - dst_f.xy[0]) > 0.25:
        e_src, e_dst = yield from ctx.parallel(S.inspect(ctx, src_f, p_src, looks=LOOKS, arm=a_s, only_arm=True),
                                               S.inspect(ctx, dst_f, p_dst, looks=LOOKS_DST, arm=a_d, only_arm=True))
    else:
        e_src = yield from S.inspect(ctx, src_f, p_src, looks=LOOKS)
        e_dst = yield from S.inspect(ctx, dst_f, p_dst, looks=LOOKS_DST)
    if e_src is None or not e_src.ok or e_dst is None or not e_dst.ok:
        ctx.result["fail"] = "no estimate"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    rim_c, rim_r = O.rim_circle(e_dst)
    foot = np.asarray(e_dst.centre, dtype=np.float64)[:2]
    if float(np.linalg.norm(np.asarray(rim_c[:2]) - foot)) > MOUTH_TOL:
        ctx.note("mouth: top band off the footprint's middle, taking the footprint's", np.round(rim_c[:2], 4).tolist(), np.round(foot, 4).tolist())
        rim_c = foot
    v_pts = round_hull(e_dst.points, foot) if ROUND_HULL else e_dst.points
    if len(v_pts) < 0.5 * len(e_dst.points):  # trimmed away most of it: not a round thing after all
        v_pts = e_dst.points
    ctx.note("target hull", len(e_dst.points), "points, kept", len(v_pts))
    vase = PB.Vase(v_pts, np.array([rim_c[0], rim_c[1], TZ + e_dst.height]), float(rim_r))
    _, lip_r = O.rim_circle(e_src)
    ctx.note("measured", {"source": [round(e_src.centre[0], 4), round(e_src.centre[1], 4), round(e_src.height, 4), round(float(lip_r), 4)],
                          "target_mouth": np.round(vase.mouth, 4).tolist(), "target_rim_r": round(vase.rim_r, 4)})
    cands = PR.side_grasps(e_src, height=GRASP_FRAC * e_src.height)
    for g in cands:
        g.tilts = SIDE_TILTS
    if not cands:
        ctx.result["fail"] = "source too wide for a side grasp"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    _, other = S.obstacles_except(ctx, src_f.mask)

    # plan before moving: grasp and tip together. The arm on the source's side first, the hand as level as it can be (a hand pitched
    # down reaches low near its own base, but rolled over the target its body comes down too, and the lip has to pour from higher up);
    # the first plan whose lip stays low where the balls leave is taken, else the lowest of all
    chosen, tried = None, []
    for a in ((1, 0) if e_src.centre[0] > 0 else (0, 1)):
        for tilt in SIDE_TILTS:
            for g in cands:
                g.tilts = (tilt,)
            pp = yield from ctx.call(G.plan_pick, arms, cands, ctx.q.clone(), (a,), (), lift=LIFT, cam=ctx.head, other_mask=other, obstacles=vase.sub, pool="cpu")
            if pp is None:
                tried.append((a, round(math.degrees(tilt)), "no grasp"))
                continue
            cup = PB.cup_in_hand(e_src, pp.pos, pp.R, pp.g.cw, lip_r)
            tip = yield from ctx.call(PB.plan_tip, arms, a, pp.q_lift, pp.R, cup, vase, pool="cpu", **TIP_KW)
            if tip is None:
                tried.append((a, round(math.degrees(tilt)), "no tip", getattr(PB.plan_tip, "why", None)))
                continue
            tried.append((a, round(math.degrees(tilt)), tip.info["lip_dz_pour"]))
            if chosen is None or tip.info["lip_dz_pour"] < chosen[2].info["lip_dz_pour"] - 1e-6:
                chosen = (a, pp, tip)
            if tip.info["lip_dz_pour"] <= GOOD_DZ:
                break
        if chosen is not None and chosen[2].info["lip_dz_pour"] <= GOOD_DZ:
            break
    ctx.note("plans tried", tried)
    for g in cands:
        g.tilts = SIDE_TILTS
    if chosen is None:
        ctx.result["fail"] = "no plan"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    a, pp, tip = chosen
    pp.g.tilts = (pp.tilt,)  # the pick below plans this one grasp again: with the lean the tip was planned for
    ctx.note("plan", {"arm": a, "grasp": pp.info, "tip": tip.info})
    ctx.result["arm"] = a

    # take it (the other hand waits at the observation pose, high and back: its home is low over the table near its base, in the way
    # of a hand that works on that side)
    held, _ = yield from ctx.parallel(S.pick(ctx, e_src, arm=a, only_arm=True, cands=[pp.g], lift=LIFT, retries=0, other_mask=other, obstacles=vase.sub),
                                      S.retreat(ctx, 1 - a))
    if held is None:  # missed: one more try with any side grasp of this arm, then the tip is planned again for it
        held = yield from S.pick(ctx, e_src, arm=a, only_arm=True, cands=cands, lift=LIFT, retries=1, other_mask=other, obstacles=vase.sub)
        if held is not None:
            cup = PB.cup_in_hand(e_src, held.plan.pos, held.plan.R, held.plan.g.cw, lip_r)
            tip = yield from ctx.call(PB.plan_tip, arms, a, ctx.q[a].clone(), held.plan.R, cup, vase, pool="cpu", **TIP_KW)
    if held is None or tip is None:
        ctx.result["fail"] = "source not grasped" if held is None else "no tip after a regrasp"
        if held is not None:
            yield from _put_back(ctx, held)
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    cg = float(ctx.tg[a])
    _hand_note(ctx, a, "picked")

    # carry upright to above the target, its lip over the aim point; if the straight carry ends on another IK branch than the planned
    # tip, the tip is planned again from where the carry ends
    p, R = arms.fk(a, ctx.q[a])
    legs = _carry_legs(p.numpy().astype(np.float64), held.plan.R, tip.p_start, tip.R_start, None)
    q_probe = ctx.q[a].clone()
    for name, pa, pb, Ra, Rb, _ in legs:
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        m = Line(arms, a, q_probe, pa, pb, Ra, cg, v=V_CARRY, R1=Rb, lim=0.05)
        q_probe = m.goal_q
    if float((q_probe - tip.q_start).abs().max()) > 0.15:
        cup = PB.cup_in_hand(e_src, held.plan.pos, held.plan.R, held.plan.g.cw, lip_r)
        tip2 = yield from ctx.call(PB.plan_tip, arms, a, ctx.q[a].clone(), held.plan.R, cup, vase, start_near=q_probe, pool="cpu", **TIP_KW)
        if tip2 is not None:
            ctx.note("tip planned again from the carry's end", tip2.info)
            tip = tip2
    ok = yield from _lines(ctx, a, _carry_legs(p.numpy().astype(np.float64), held.plan.R, tip.p_start, tip.R_start, tip.q_start), cg, V_CARRY)
    if not ok:
        ctx.result["fail"] = "carry"
    else:
        if float((ctx.q[a] - tip.q_start).abs().max()) > 0.05:
            yield from ctx.run({a: JointMove(tip.q_start, cg, v=0.04, tol=0.015, cap=60, what="to_tip_start")}, "to_tip_start")
        _hand_note(ctx, a, "tip_start")
        trace = _tracer(ctx)
        yield from ctx.run({a: Path(tip.out, cg, settle_tol=0.03, cap=6, what="tip")}, "tip", until=trace)
        yield from ctx.run({a: Path(tip.up, cg, settle_tol=0.03, cap=4, what="tip_rise")}, "tip_rise", until=trace)
        yield from ctx.run({a: Path(tip.back, cg, settle_tol=0.03, cap=6, what="tip_back")}, "tip_back", until=trace)
        ctx.result["poured"] = True
        ctx.note("grip after the tip", round(float(ctx.grip[a]), 3))
        _truth(ctx, "poured")
    yield from _put_back(ctx, held, away=vase.mouth[:2])
    yield from S.go_home(ctx)
    _truth(ctx, "end")
    yield from S.hold(ctx)


def _put_back(ctx, held, v=V_CARRY, v_down=0.016, away=None, tries=2):
    """Stand the held source where it was taken: over the grasp spot, down until it meets the table, open, out along the hand.
    Held up well above the table on the way down (it met something else: the target beside it, a source that turned in the fingers),
    it does not let go there: up again, a few cm further from `away` (the target's middle), down again."""
    arms, a = ctx.arms, held.arm
    cg = float(ctx.tg[a])
    pos0 = np.asarray(held.plan.pos, dtype=np.float64)
    for k in range(tries + 1):
        spot = pos0.copy()
        if k and away is not None:
            d = pos0[:2] - np.asarray(away, dtype=np.float64)[:2]
            spot[:2] += 0.025 * k * d / max(1e-6, float(np.linalg.norm(d)))
        why, z = yield from _set_down(ctx, held, spot, v, v_down)
        if why != "held up" or z - spot[2] < 0.02 or k == tries:
            break
        ctx.note("put back: held up above the table, again further from the target", k + 1, round(z - spot[2], 3))
        p, R = arms.fk(a, ctx.q[a])
        p = p.numpy().astype(np.float64)
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.04]), R, cg, v, cap=12, what="put_back_up")}, "put_back_up")
    yield from ctx.run({a: Grip(None, G.open_cmd(held.plan.g.half), min_t=3, cap=10, ramp=0.25, what="open")}, "open")
    p, R = arms.fk(a, ctx.q[a])
    p, Rn = p.numpy().astype(np.float64), np.asarray(R.numpy(), dtype=np.float64)
    out = p - 0.08 * Rn[:, 0] + np.array([0.0, 0.0, 0.01])
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, out, R, 1.0, 0.012, cap=12, what="back_out")}, "back_out")


def _set_down(ctx, held, pos0, v, v_down):
    """Over pos0 (the TCP where the source was grasped), down until it meets the table. -> (why it stopped, TCP height there)"""
    arms, a = ctx.arms, held.arm
    cg = float(ctx.tg[a])
    p, R = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    above = pos0 + np.array([0.0, 0.0, 0.025])
    top = max(p[2], pos0[2] + 0.06)
    legs = (("back_up", p, np.array([p[0], p[1], top]), R, None, None),
            ("back_carry", np.array([p[0], p[1], top]), np.array([above[0], above[1], top]), R, held.plan.R, None),
            ("back_down", np.array([above[0], above[1], top]), above, held.plan.R, None, None))
    yield from _lines(ctx, a, legs[:2], cg, v)
    yield from _lines(ctx, a, legs[2:], cg, v_down)
    p, _ = arms.fk(a, ctx.q[a])
    if float(p[2]) > above[2] + 0.03:  # held up on the way down (by the other arm, the target): never let go in the air
        ctx.note("put back: blocked above the spot", round(float(p[2] - above[2]), 3))
        q_end, ok = arms.solve(a, above, held.plan.R, ctx.q[a])
        if ok:
            yield from ctx.run({a: JointMove(q_end, cg, v=0.05, tol=0.015, cap=60, what="back_down_joint")}, "back_down_joint")
    why, z = yield from S.lower_until_contact(ctx, a, held.plan.R, pos0[2] - 0.012, cg, v=0.004, use_reading=False, what="set_down")
    ctx.note("set down", why, round(z - pos0[2], 4))
    return why, z
