"""'Pick up the two T-shaped blocks, swap their positions, and place them back with the correct orientations.'

Two look-alike flat things change places: each one ends where the other one stood, turned the way the other one was turned.
Everything comes from the cameras, the joints and the robot model:
  1. find the two things in the head image (SAM 3 with the noun of the instruction);
  2. measure both at once with a top-down wrist look each (the two look poses are chosen together so the arms stay apart): the
     outline (footprint raster) and the height that best explains the head and wrist silhouettes. These two outlines are the memory
     of the start poses; nothing later re-derives them;
  3. "A goes where B was" = the rigid motion that lays A's outline on B's (shape registration, both ways, angles averaged);
  4. one arm picks its thing (closing square to the outline's axis) and waits with it out of the way; the other arm picks the second
     thing and puts it down at the first one's start pose, turned on the way; then the first arm puts its thing down at the second
     one's start pose;
  5. each arm looks again from exactly the pose it measured its start spot from: the outline now there is registered to the remembered
     one; a thing that is off by more than a small tolerance is picked again and moved by the residual; both arms go home.
"""

import math

import numpy as np

from .. import calib, grasp as G, planar as PL, skills as S
from ..ground import phrase_prompts, script
from ..hull import View
from ..motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move
from . import _swap_T_geo as GEO

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
REACH_X, REACH_Y = 0.45, (-0.40, 0.22)  # the part of the table the hands can work on (robot geometry)
TOL_DEG, TOL_MM = 1.2, 8.0  # residual after placing that is put right (the instruction asks for the other one's exact pose)
LATE_REPAIR = 310  # no repair starts after this step (a repair takes ~70 steps, going home ~20; the episode has 400)
RELEASE_GAP = 0.003  # the thing's underside above the table when the hand lets go


def _centre(ctx, mask, z=0.008):
    P = ctx.head.mask_points_on_plane(mask, TZ + z)
    return np.nanmedian(P, 0)[:2]


def _find_two(ctx, prompts, threshold=0.1):
    """The two best head-image candidates for the prompts that are similar in size and apart, within reach. -> [Found, Found] or None."""
    found = yield from S.see(ctx, prompts, threshold=threshold)
    good = []
    for f in found:
        c = _centre(ctx, f.mask)
        if np.isfinite(c).all() and abs(c[0]) < REACH_X and REACH_Y[0] < c[1] < REACH_Y[1]:
            good.append((f, c))
    for i in range(len(good)):
        for j in range(i + 1, len(good)):
            (a, ca), (b, cb) = good[i], good[j]
            inter = float((a.mask & b.mask).sum())
            ratio = float(b.mask.sum()) / max(1.0, float(a.mask.sum()))
            if inter < 0.2 * min(a.mask.sum(), b.mask.sum()) and 0.5 < ratio < 2.0 and np.linalg.norm(ca - cb) > 0.04:
                return [a, b]
    return None


def _measure(ctx, arm, near_xy, prompts, lab_ref, head_mask, h_fixed=None, tag="look"):
    """A top-down wrist image from where the arm is now -> GEO.measure_job result (footprint, height, mask, colour) or None."""
    rgb = ctx.rgb(WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    m = yield from ctx.call(GEO.measure_job, cam, rgb, list(prompts), S.wrist_self_mask(ctx, arm), np.asarray(near_xy, dtype=np.float64), lab_ref, ctx.head,
                            head_mask, h_fixed)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None if m is None else View(cam, m["mask"], None), "kind": tag, "arm": arm})
    ctx.note(tag, arm, None if m is None else m["info"])
    return m


def _go(ctx, moves, name, v=0.18):
    """Joint moves for one or both arms {arm: q} at once (through the observation pose if the straight path is not clear)."""
    ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], q, float(ctx.tg[a]), via=ctx.shell.q_wide[a], v=v, tol=0.012, cap=60, what=name) for a, q in moves.items()}
    yield from ctx.run(ms, name)
    yield from ctx.steps(2)


def _tcp(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64), R


def _pick(ctx, arm, o):
    """Pre-grasp, straight down, close, squeeze, lift (GEO.plan_move option o). -> gripper reading, or None (missed / slipped: the hand is
    open and back up)."""
    arms = ctx.arms
    oc = G.open_cmd(o["g"].half)
    yield from ctx.run({arm: safe_joint_move(arms, arm, ctx.q[arm], o["q_pre"], oc, via=ctx.shell.q_wide[arm], v=0.18, tol=0.02, cap=70, what="to_pre")}, "to_pre")
    yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], o["pre"], o["pos"], o["R"], oc, o["q"], v=0.012, lim=0.08, v_end=0.005, end_len=0.02,
                                          settle_tol=0.01, cap=40, what="down")}, "down")
    yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.3, what="close")}, "close")
    yield from ctx.run({arm: Hold(None, 0.0, n=2, what="squeeze")}, "squeeze")
    r = float(ctx.grip[arm])
    why = "missed" if r < S.SLIP_READ else None
    if why is None:
        why = yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], o["pos"], o["up"], o["R"], 0.0, o["q_up"], v=0.014, lim=0.06, cap=60, what="lift")},
                                 "lift", until=lambda: "slipped" if float(ctx.grip[arm]) < S.SLIP_READ else None)
    if why:
        ctx.note("pick", arm, why, round(float(ctx.grip[arm]), 3))
        p, R = _tcp(ctx, arm)
        yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.06]), R, 1.0, 0.012, cap=14, what="up")}, "up")
        return None
    ctx.note("pick", arm, "holding", round(float(ctx.grip[arm]), 3))
    return float(ctx.grip[arm])


def _line_or_joint(ctx, arm, p1, R1, grip, v, lim, what, R0=None, eased=False, v_end=None, end_len=0.015, cap=200):
    """A Cartesian line from the hand's pose now (turning to R1); if the IK cannot follow it, a slow joint move to a solution there."""
    arms = ctx.arms
    p0, Rn = _tcp(ctx, arm)
    m = Line(arms, arm, ctx.q[arm], p0, p1, Rn if R0 is None else R0, grip, v=v, R1=R1, lim=lim, eased=eased, v_end=v_end, end_len=end_len, cap=cap, what=what)
    if not m.ok:
        q, ok = arms.solve(arm, p1, R1, ctx.q[arm], seeds=24, iters=60)
        ctx.note("line failed", what, "joint move" if ok else "no IK")
        m = JointMove(q, grip, v=0.08, tol=0.015, cap=90, what=what + "_joint")
    yield from ctx.run({arm: m}, what)


def _place(ctx, arm, o):
    """From wherever the hand holds the thing: over the place turned by o['turn'] (to o['Rp']; the planned way round), straight down,
    let go, rise, open."""
    p0, _ = _tcp(ctx, arm)
    m, ok = GEO.turn_lines(ctx.arms, arm, ctx.q[arm], p0, o["pabove"], o["R"], o.get("turn", 0.0), v=0.02, lim=0.15)
    if not ok:
        other = o.get("turn", 0.0) - math.copysign(2 * math.pi, o.get("turn", 0.0) or 1.0)
        m, ok = GEO.turn_lines(ctx.arms, arm, ctx.q[arm], p0, o["pabove"], o["R"], other, v=0.02, lim=0.15)
    if ok:
        yield from ctx.run({arm: m}, "carry")
    else:
        yield from _line_or_joint(ctx, arm, o["pabove"], o["Rp"], 0.0, v=0.016, lim=0.10, what="carry", eased=True)
    yield from _line_or_joint(ctx, arm, o["ppos"], o["Rp"], 0.0, v=0.012, lim=0.06, what="lower", R0=o["Rp"], v_end=0.004, end_len=0.015, cap=60)
    yield from ctx.run({arm: Hold(None, 0.0, n=2, what="settle")}, "settle")
    rel = G.open_cmd(0.5 * o["g"].cw + 0.012)  # just enough to let go: a full opening could touch the other thing nearby
    yield from ctx.run({arm: Grip(None, rel, min_t=2, cap=10, ramp=0.3, what="let_go")}, "let_go")
    yield from ctx.steps(1)
    p, R = _tcp(ctx, arm)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.05]), R, rel, 0.016, cap=12, what="rise")}, "rise")
    yield from ctx.run({arm: Grip(None, 1.0, min_t=1, cap=5, ramp=0.5, what="open")}, "open")


def _gaps(arms, arm, Qa, Qb):
    """Smallest body gap between `arm` at any of Qa and the other arm at any of Qb."""
    return min(GEO.gap_to_many(arms, arm, qa, Qb) for qa in Qa)


def _plan_swap(arms, q, look_q, est, yaw, T, first, clear=0.04, budget=14):
    """Both moves: the second arm's thing straight to the first one's spot, the first arm's thing via a holding spot clear of everything
    the second arm does; every Cartesian leg checked with the IK (at most `budget` checks: each costs ~0.3 s). Timing from body gaps:
    whether the second arm can pick at the same time as the first ('now'), once the first has lifted, or once it holds aside; where the
    second arm waits meanwhile. -> dict (or {fail})."""
    F, Sd = first, 1 - first
    oS = GEO.plan_move(arms, q[Sd], Sd, est[Sd], yaw[Sd], T[Sd])
    oF = GEO.plan_move(arms, q[F], F, est[F], yaw[F], T[F])
    if not oS or not oF:
        return {"fail": "no plan", "nS": len(oS), "nF": len(oF)}
    why, n = [], [0]

    def spend():
        n[0] += 1
        return n[0] <= budget

    for s in oS[:3]:
        if not spend():
            break
        ts = GEO.carry_turn(arms, Sd, s["q_up"], s["up"], s["pabove"], s["R"], s["turn"])
        if ts is None:
            why.append("S carry")
            continue
        s = dict(s, turn=ts)
        S_pick = [s["q_pre"], s["q"], s["q_up"]]
        others = S_pick + [s["q_above"], s["q_place"]] + GEO.line_samples(s["q_up"], s["q_above"], 5)[1:-1]
        for f in oF[:4]:
            tried = 0
            for hp, hq, gap in GEO.hold_spot(arms, F, f["q_up"], f["R"], others):
                if tried >= 2 or not spend():
                    break
                tried += 1
                if not GEO.line_ok(arms, F, f["q_up"], f["up"], hp, f["R"]):
                    why.append("F to hold")
                    continue
                if not spend():
                    break
                tf = GEO.carry_turn(arms, F, hq, hp, f["pabove"], f["R"], f["turn"])
                if tf is None:
                    why.append("F carry")
                    continue
                f = dict(f, turn=tf)
                F_pick = [f["q_pre"], f["q"], f["q_up"]]
                F_away = GEO.line_samples(f["q_up"], hq, 4)
                if _gaps(arms, F, F_pick + F_away, S_pick) >= clear:
                    s_start, s_wait = "now", "look"
                else:
                    s_start = "lifted" if _gaps(arms, F, F_away[1:], S_pick) >= clear else "holding"
                    s_wait = "look" if _gaps(arms, F, F_pick, [look_q[Sd]]) >= clear else ("pre" if _gaps(arms, F, F_pick, [s["q_pre"]]) >= clear else "wide")
                return {"S": s, "F": f, "hold": hp, "hold_q": hq, "hold_gap": gap, "first": F, "s_start": s_start, "s_wait": s_wait, "checks": n[0]}
    return {"fail": "no holding spot", "nS": len(oS), "nF": len(oF), "why": why[:8], "checks": n[0]}


def _plan_checks(arms, rig, plan, Fp, q_home, clear=0.04):
    """Where each arm looks straight down at the thing it has just put down (the camera above the spot, chosen near the place pose and
    clear of the other arm's pose at that time), and whether the second arm can go straight home afterwards (clear of the first
    arm's carry and place). -> dict."""
    F, Sd = plan["first"], 1 - plan["first"]
    oF, oS = plan["F"], plan["S"]
    out = {}
    for a, o, tgt, other in ((Sd, oS, Fp[F].centroid(), [plan["hold_q"]]), (F, oF, Fp[Sd].centroid(), [q_home[Sd]])):
        opts = GEO.look_options(arms, rig, a, np.array([tgt[0], tgt[1], TZ + 0.01]), o["q_above"], (0.20, 0.235, 0.17), tuple(np.linspace(-math.pi, math.pi, 13)[:-1]))
        best = next((x for _, x in opts if GEO.gap_to_many(arms, a, x["q"], other) >= clear), None)
        out[a] = best
    F_carry = [plan["hold_q"], oF["q_above"], oF["q_place"]] + GEO.line_samples(plan["hold_q"], oF["q_above"], 5)[1:-1]
    out["home_ok"] = GEO.gap_to_many(arms, Sd, q_home[Sd], F_carry) >= clear
    if out[F] is not None:
        out["home_ok"] &= GEO.gap_to_many(arms, Sd, q_home[Sd], [out[F]["q"]]) >= clear
    return out


def _check_here(ctx, a, look, target, h, lab, prompts, tag):
    """Look straight down at the spot the thing was just put on; if it lies off the remembered outline by more than the tolerance, pick
    it again and move it by the residual (twice at most, not after LATE_REPAIR). -> number of repairs."""
    fixes = 0
    while True:
        if look is None:
            break
        Tr, m = yield from _verify(ctx, a, look["q"], target, h, lab, prompts, tag=f"{tag}_{fixes}")
        if Tr is None:
            ctx.result[f"{tag}"] = "not seen"
            break
        deg, mm = abs(math.degrees(Tr["theta"])), 1000.0 * float(np.linalg.norm(Tr["t"]))
        ctx.result[f"{tag}_res"] = [round(deg, 2), round(mm, 1)]
        if (deg <= TOL_DEG and mm <= TOL_MM) or fixes >= 2 or ctx.t > LATE_REPAIR:
            break
        ok = yield from _repair(ctx, a, m, Tr, h, prompts)
        fixes += 1
        ctx.result[f"{tag}_fixes"] = fixes
        if not ok:
            break
    return fixes


def _verify(ctx, arm, look_q, target, h, lab_ref, prompts, tag):
    """Look from look_q (straight above the spot); register the outline now there onto the remembered one.
    -> (residual registration (now -> target) or None, measurement or None)."""
    yield from _go(ctx, {arm: look_q}, "verify_look")
    m = yield from _measure(ctx, arm, target.centroid(), prompts, lab_ref, None, h_fixed=h, tag=tag)
    if m is None:
        return None, None
    Tr = yield from ctx.call(GEO.register, m["raster"], target, 0.0, math.radians(60.0), pool="cpu")
    if Tr is None:
        return None, m
    err_mm = 1000.0 * float(np.linalg.norm(Tr["t"]))
    ctx.note("residual", arm, {"deg": round(math.degrees(Tr["theta"]), 2), "mm": round(err_mm, 2), "iou": round(Tr["iou"], 3)})
    if ctx.shell.hook:  # development: the harness logs the true pose beside this one
        ctx.shell.hook("pose", ctx, {"c": m["raster"].centroid(), "theta": GEO.axis_yaw(m["raster"])})
    return Tr, m


def _repair(ctx, arm, m, Tr, h, prompts):
    """Pick the thing again where it lies (outline m) and move it by the residual Tr."""
    est = GEO.estimate_from(m["raster"], h)
    yaw = GEO.axis_yaw(m["raster"])
    opts = yield from ctx.call(GEO.plan_move, ctx.arms, ctx.q.clone()[arm], arm, est, yaw, Tr, RELEASE_GAP, 0.03, 0.03, pool="cpu")
    if not opts:
        ctx.note("repair: no plan", arm)
        return False
    o = opts[0]
    r = yield from _pick(ctx, arm, o)
    if r is None:
        return False
    yield from _place(ctx, arm, o)
    return True


def _fetch(ctx, a, o, look_qa, m0, dest, prompts, tries=2):
    """Pick the thing with plan o; after a miss or a slip look again from the start look pose (the thing may have been nudged), register
    what is seen to the destination outline and plan again. -> the option that is being held, or None."""
    for i in range(tries):
        r = yield from _pick(ctx, a, o)
        if r is not None:
            return o
        if i + 1 >= tries:
            break
        yield from _go(ctx, {a: look_qa}, "relook")
        m = yield from _measure(ctx, a, m0["raster"].centroid(), prompts, m0["lab"], None, h_fixed=m0["h"], tag="relook")
        if m is None:
            break
        Tn = yield from ctx.call(GEO.register, m["raster"], dest, pool="cpu")
        if Tn is None:
            break
        est = GEO.estimate_from(m["raster"], m0["h"])
        opts = yield from ctx.call(GEO.plan_move, ctx.arms, ctx.q.clone()[a], a, est, GEO.axis_yaw(m["raster"]), Tn, pool="cpu")
        if not opts:
            break
        o = opts[0]
    return None


@script(r"pick up the (?:two|both|2) (?P<obj>.+?),? swap their (?:positions|places)")
def swap_two(ctx, obj):
    prompts = phrase_prompts(GEO.singular(obj))
    res = ctx.result
    # ---- 1. the two things in the head image (the hands start low at the sides; the middle of the table is in view)
    pair = yield from _find_two(ctx, prompts[:1])
    if pair is None:
        yield from S.observe_pose(ctx)
        pair = yield from _find_two(ctx, prompts, threshold=0.06)
    if pair is None:
        res["fail"] = "two things not found"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    pair.sort(key=lambda f: _centre(ctx, f.mask)[0])  # the left arm measures the left one
    centres = [_centre(ctx, f.mask) for f in pair]
    labs = [S.lab_of(ctx.rgb("cam_head"), f.mask) for f in pair]
    ctx.note("pair", [np.round(c, 4).tolist() for c in centres], [f.info.get("colour") for f in pair])

    # ---- 2. both measured at once from top-down wrist looks (the start poses: the memory)
    targets = {k: np.array([centres[k][0], centres[k][1], TZ + 0.01]) for k in (0, 1)}
    looks = yield from ctx.call(GEO.plan_looks, ctx.arms, ctx.rig, ctx.q.clone(), targets, pool="cpu")
    if 0 not in looks or 1 not in looks:
        res["fail"] = "no look pose"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    meas = [None, None]
    if looks.get("seq"):  # the two looks clash: one after the other
        for k in (0, 1):
            yield from _go(ctx, {k: looks[k]["q"]}, "look")
            meas[k] = yield from _measure(ctx, k, centres[k], prompts, labs[k], pair[k].mask, tag=f"start{k}")
            yield from _go(ctx, {k: ctx.q_start[k]}, "clear")
    else:
        yield from _go(ctx, {0: looks[0]["q"], 1: looks[1]["q"]}, "look")
        for k in (0, 1):
            meas[k] = yield from _measure(ctx, k, centres[k], prompts, labs[k], pair[k].mask, tag=f"start{k}")
    if meas[0] is None or meas[1] is None:
        res["fail"] = "not measured"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    Fp = [m["raster"] for m in meas]
    hs = [m["h"] for m in meas]
    look_q = [ctx.q[0].clone(), ctx.q[1].clone()] if not looks.get("seq") else [looks[0]["q"], looks[1]["q"]]
    if ctx.shell.hook:
        for k in (0, 1):
            ctx.shell.hook("pose", ctx, {"c": Fp[k].centroid(), "theta": GEO.axis_yaw(Fp[k])})

    # ---- 3. the swap motions: thing k goes onto the other one's outline
    T01 = yield from ctx.call(GEO.register, Fp[0], Fp[1], pool="cpu")
    T10 = yield from ctx.call(GEO.register, Fp[1], Fp[0], pool="cpu")
    if T01 is None or T10 is None:
        res["fail"] = "outlines not registered"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    th = 0.5 * (T01["theta"] - T10["theta"])  # the two directions should agree; their mean halves the noise
    res["swap_deg"] = round(math.degrees(th), 2)
    res["swap_disagree_deg"] = round(math.degrees(GEO.wrap(T01["theta"] + T10["theta"])), 2)
    res["iou"] = [round(T01["iou"], 3), round(T10["iou"], 3)]
    T01["theta"], T10["theta"] = th, -th
    T = [T01, T10]
    est = [GEO.estimate_from(Fp[k], hs[k]) for k in (0, 1)]
    yaws = [GEO.axis_yaw(Fp[k]) for k in (0, 1)]
    ctx.note("swap", {"deg": res["swap_deg"], "disagree": res["swap_disagree_deg"], "iou": res["iou"], "h": [round(h, 4) for h in hs],
                      "t01": np.round(T01["t"], 4).tolist()})
    plan = None
    for first in (0, 1):
        plan = yield from ctx.call(_plan_swap, ctx.arms, ctx.q.clone(), look_q, est, yaws, T, first, pool="cpu")
        if plan and "fail" not in plan:
            break
        ctx.note("plan", first, plan)
    if plan is None or "fail" in plan:
        res["fail"] = "no swap plan"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    F, Sd = plan["first"], 1 - plan["first"]
    oF, oS = plan["F"], plan["S"]
    ctx.note("plan", {"first": F, "hold": np.round(plan["hold"], 3).tolist(), "hold_gap": round(plan["hold_gap"], 3), "s_start": plan["s_start"],
                      "s_wait": plan["s_wait"], "F": [round(math.degrees(oF["g"].ang), 1), round(math.degrees(oF["tilt"])), round(oF["g"].cw, 4), round(oF["g"].half, 4)],
                      "S": [round(math.degrees(oS["g"].ang), 1), round(math.degrees(oS["tilt"])), round(oS["g"].cw, 4), round(oS["g"].half, 4)]})
    checks = yield from ctx.call(_plan_checks, ctx.arms, ctx.rig, plan, Fp, ctx.q_start.clone(), pool="cpu")
    res["t_plan"] = ctx.t
    res["timing"] = [plan["s_start"], plan["s_wait"], bool(checks["home_ok"])]
    flags = {}
    xyF = Fp[F].centroid()  # the first arm's start spot: where the second arm puts its thing

    def first_arm():
        a = F
        if plan["s_start"] != "now" and plan["s_wait"] != "look":  # the second arm leaves its look pose first (a head start is enough)
            yield from S.wait_until(ctx, lambda: flags.get("S_leaving") is not None and ctx.t >= flags["S_leaving"] + 6, max_steps=40)
        o = yield from _fetch(ctx, a, oF, look_q[a], meas[a], Fp[Sd], prompts)
        if o is None:
            flags["F_failed"] = True
            yield from S.go_home(ctx, arms=(a,))
            return "pick failed"
        flags["F_lifted"] = True
        yield from _line_or_joint(ctx, a, plan["hold"], o["R"], 0.0, v=0.022, lim=0.10, what="to_hold", eased=True)
        flags["F_holding"] = True
        # carry once the second arm has let go, checked its thing and is on its way off the first arm's start spot
        yield from S.wait_until(ctx, lambda: flags.get("S_failed") or (flags.get("S_retreating") and S.other_far(ctx, a, xyF, 0.15)
                                                                       and _tcp(ctx, Sd)[0][2] > TZ + 0.09))
        if flags.get("S_failed") and not flags.get("S_placed"):
            # the other thing is still on (or near) the spot this one should go to: put it back where it came from instead
            o = dict(o, ppos=o["pos"] + np.array([0.0, 0.0, RELEASE_GAP]), pabove=o["pos"] + np.array([0.0, 0.0, 0.06]), Rp=o["R"], turn=0.0)
            yield from _place(ctx, a, o)
            yield from S.go_home(ctx, arms=(a,))
            return "put back"
        yield from _place(ctx, a, o)
        flags["F_placed"] = True
        fixes = yield from _check_here(ctx, a, checks[a], Fp[Sd], hs[a], meas[a]["lab"], prompts, tag=f"check{a}")
        yield from S.go_home(ctx, arms=(a,))
        return f"placed, {fixes} fixes"

    def second_arm():
        a = Sd
        if plan["s_start"] != "now":
            flags["S_leaving"] = ctx.t
            if plan["s_wait"] == "wide":  # out of the first arm's way while it picks
                yield from _go(ctx, {a: ctx.shell.q_wide[a]}, "make_room")
            elif plan["s_wait"] == "pre":
                yield from _go(ctx, {a: oS["q_pre"]}, "wait_pre")
            yield from S.wait_until(ctx, lambda: flags.get("F_holding" if plan["s_start"] == "holding" else "F_lifted") or flags.get("F_failed"))
        if flags.get("F_failed"):
            flags["S_failed"] = True
            yield from S.go_home(ctx, arms=(a,))
            return "first failed"
        o = yield from _fetch(ctx, a, oS, look_q[a], meas[a], Fp[F], prompts)
        if o is None:
            flags["S_failed"] = True
            flags["S_retreating"] = True
            yield from S.go_home(ctx, arms=(a,))
            return "pick failed"
        yield from S.wait_until(ctx, lambda: flags.get("F_holding") or flags.get("F_failed"))
        if flags.get("F_failed"):  # the other thing was not taken away: put this one back
            o = dict(o, ppos=o["pos"] + np.array([0.0, 0.0, RELEASE_GAP]), pabove=o["pos"] + np.array([0.0, 0.0, 0.06]), Rp=o["R"], turn=0.0)
            yield from _place(ctx, a, o)
            flags["S_failed"] = True
            yield from S.go_home(ctx, arms=(a,))
            return "put back"
        yield from _place(ctx, a, o)
        flags["S_placed"] = True
        fixes = yield from _check_here(ctx, a, checks[a], Fp[F], hs[a], meas[a]["lab"], prompts, tag=f"check{a}")
        flags["S_retreating"] = True
        if checks["home_ok"]:
            yield from S.go_home(ctx, arms=(a,))
        else:
            yield from _go(ctx, {a: ctx.shell.q_wide[a]}, "out_of_way")
            yield from S.wait_until(ctx, lambda: flags.get("F_placed") or flags.get("F_failed"), max_steps=200)
            yield from S.wait_until(ctx, lambda: S.other_far(ctx, a, Fp[a].centroid(), 0.16), max_steps=60)
            yield from S.go_home(ctx, arms=(a,))
        return f"placed, {fixes} fixes"

    out = yield from ctx.parallel(first_arm(), second_arm())
    res["moves"] = out
    res["t_end"] = ctx.t
    ctx.note("moves", out)
    if flags.get("F_failed") or flags.get("S_failed"):
        res["fail"] = "swap not completed"
    yield from S.go_home(ctx)
    yield from S.hold(ctx)
