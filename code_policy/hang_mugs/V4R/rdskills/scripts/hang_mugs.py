"""'Hang all the <cups> on the <rack>.': find the rack and the cups (head camera), measure the rack's pole and pegs from a visual hull of
the head view and two wrist views, measure each cup (body circle, handle heading, reach and height) with a low and a top wrist look,
then cup by cup: the arm on the cup's side pinches the rim (about 72 deg around from the handle, as people do), turns the cup handle-up
with the mouth toward the robot, brings the handle's hole onto a peg on its own side beyond the tip, slides it in along the peg, lets go
and backs off; lower peg first. Then the script keeps checking with the head camera whether a cup still stands on the table in front
of the rack (skills.work_until_done): such a cup is measured and hung again; once none is left, both arms go home and it keeps
looking from there. Everything comes from the instruction and the images."""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .. import calib, skills as S
from ..ground import phrase_prompts, script
from ..motion import Grip, JointMove, Line
from .. import handover as HO
from . import _hang_mugs_move as HM
from . import _hang_mugs_rl4 as R4
from . import _hang_mugs_see as HS

TZ = calib.TABLE_Z
GENERIC_RACK = ("stand",)
GENERIC_CUP = ("cup",)
LOOK_AZ, LOOK_EL, LOOK_D = 40.0, 25.0, 0.45  # rack looks: from the front left / front right, 25 deg down, 45 cm away
MIN_CUP_SCORE = 0.6  # consensus over the cup prompts (both prompts: 1.0-1.9 on cups; table grain and robot parts 0.25-0.35)
V_TURN = float(os.environ.get("RDSK_HANG_VTURN", "0.07"))  # rad per step while turning the cup toward the peg
ACC_TURN = float(os.environ.get("RDSK_HANG_ACC", "0.008"))  # rad per step^2 for that turn
REFIT = bool(int(os.environ.get("RDSK_HANG_REFIT", "0")))  # look at the cup in the hand before sliding it onto the peg (off: on held-out s101 5-9 the fit never beat the rigid hold by enough, and once it read -40 deg for a 6 deg turn)
V_SLIDE = float(os.environ.get("RDSK_HANG_VSLIDE", "0.005"))  # m per step along the peg
AIM = 0.55  # [src:hand-set] the rack looks aim at this share of the rack's measured height (its pegs reach from ~15 to ~90 % of it)
FRONT = 0.08  # [src:hand-set] (V3R's retry rule) a cup this far in front of the pole stands on the table, not on a peg
UPRIGHT = 0.65  # [src:hand-set] (V3R's retry rule) share of the outline on the body circle for a cup seen again to count as upright


def _singular(w):
    w = w.strip()
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def _view_from(ctx, arm, tgt, az, el, d, side):
    ar = math.radians(az) * side
    horiz = np.array([math.sin(ar), -math.cos(ar), 0.0])
    pos = tgt + d * (math.cos(math.radians(el)) * horiz + np.array([0.0, 0.0, math.sin(math.radians(el))]))
    got = ctx.rig.solve_view(arm, pos, tgt, ctx.q[arm])
    return None if got is None else got[0]


def rack_look_plans(ctx, xy0, z):
    """Joints that put each wrist camera in front of the rack, left arm from the front left, right arm from the front right."""
    tgt = np.array([xy0[0], xy0[1], TZ + z])
    plans = {}
    for arm in (0, 1):
        s = -1.0 if arm == 0 else 1.0
        for az, el, d in ((LOOK_AZ, LOOK_EL, LOOK_D), (LOOK_AZ + 10, LOOK_EL, LOOK_D), (LOOK_AZ - 10, LOOK_EL + 10, LOOK_D), (LOOK_AZ, LOOK_EL, LOOK_D - 0.08)):
            q = _view_from(ctx, arm, tgt, az, el, d, s)
            if q is not None:
                plans[arm] = q
                break
    return plans


def front_look_plan(ctx, xy0, z):
    """A third view, from straight in front and higher (either arm). -> (arm, q) or None."""
    tgt = np.array([xy0[0], xy0[1], TZ + z])
    for arm in ((1, 0) if xy0[0] >= 0 else (0, 1)):
        for az, el, d in ((0.0, 42.0, 0.42), (10.0, 42.0, 0.42), (0.0, 50.0, 0.38), (0.0, 35.0, 0.45)):
            q = _view_from(ctx, arm, tgt, az, el, d, -1.0 if arm == 0 else 1.0)
            if q is not None:
                return arm, q
    return None


def high_look_plans(ctx, xy0, z):
    """Each arm's second view on the rack: from the front, 25 deg toward its own side, 48 deg down (both at once, the two arms at least
    6 cm apart). -> {arm: q} (empty when no such pair is found)."""
    tgt = np.array([xy0[0], xy0[1], TZ + z])
    opts = {}
    for arm in (0, 1):
        s = -1.0 if arm == 0 else 1.0
        opts[arm] = [q for q in (_view_from(ctx, arm, tgt, az, el, d, s) for az, el, d in ((25.0, 48.0, 0.42), (35.0, 45.0, 0.42), (25.0, 55.0, 0.38)))
                     if q is not None]
    for ql in opts[0]:
        for qr in opts[1]:
            if float(ctx.arms.gap(ql, qr)) >= 0.06:
                return {0: ql, 1: qr}
    return {}


def look_at_rack(ctx, rack_found, prompts):
    xy0, binfo = HS.base_xy(ctx.head, rack_found.mask)
    ext = HS.rack_extent(ctx.head, rack_found.mask, xy0)
    ctx.note("rack: head view", {"xy0": np.round(xy0, 4).tolist(), **binfo, **ext})
    z = AIM * ext["h"]
    plans = rack_look_plans(ctx, xy0, z)
    if not plans:
        ctx.note("rack: no look pose")
        return None
    yield from ctx.run({a: JointMove(q, 1.0, v=0.15, tol=0.015, cap=50, what="rack_look") for a, q in plans.items()}, "rack_look")
    yield from ctx.steps(3)
    wr = [(ctx.wrist_cam(a), ctx.rgb(S.WR[a]).copy(), S.wrist_self_mask(ctx, a), S.WR[a]) for a in plans]
    # a second view for each arm, higher and nearer the middle, both at once (4 wrist views: fewer hull ghosts, and a thin peg that one
    # view's mask leaves out is not carved away by the others); one arm from straight in front if those cannot be reached
    high = high_look_plans(ctx, xy0, z)
    if len(high) == 2:
        yield from ctx.run({a: JointMove(q, 1.0, v=0.15, tol=0.015, cap=50, what="rack_look_high") for a, q in high.items()}, "rack_look_high")
        yield from ctx.steps(3)
        wr += [(ctx.wrist_cam(a), ctx.rgb(S.WR[a]).copy(), S.wrist_self_mask(ctx, a), S.WR[a] + "_high") for a in high]
    else:
        front = front_look_plan(ctx, xy0, z)
        if front is not None:
            a, q = front
            yield from ctx.run({a: JointMove(q, 1.0, v=0.15, tol=0.015, cap=50, what="rack_look_front")}, "rack_look_front")
            yield from ctx.steps(3)
            wr.append((ctx.wrist_cam(a), ctx.rgb(S.WR[a]).copy(), S.wrist_self_mask(ctx, a), S.WR[a] + "_front"))
    rack, info, views = yield from ctx.call(HS.rack_job, ctx.head, rack_found.mask, wr, prompts, xy0, ext, head_rgb=ctx.mem.get("head_ref"))
    if ctx.shell.hook:  # development: keep the wrist images and masks the rack was measured from
        rgbs = {n: r for c, r, sm, n in wr}
        for v in views:
            if v.name in rgbs:
                ctx.shell.hook("look", ctx, {"rgb": rgbs[v.name], "cam": v.cam, "view": v, "kind": "rack_" + v.name, "arm": 0})
    if rack is None:
        ctx.note("rack: none", info)
        return None
    ctx.note("rack", {k: v for k, v in rack.info.items() if k != "views"})
    for p in rack.pegs:
        ctx.note("peg", p.row(), p.info)
    return rack


def assign(xys, rack):
    """Which arm takes which cup (by where the head camera sees them): the arm on the cup's side of the robot; a side with more cups than
    it has pegs hands its innermost ones to the other arm. -> [(cup index, arm)] in working order (right arm's first, outer cup first)."""
    n_pegs = {a: len(rack.side_pegs(1 if a == 1 else -1)) for a in (0, 1)}
    arm_of = {k: (1 if xy[0] >= 0 else 0) for k, xy in enumerate(xys)}
    for a in (0, 1):
        mine = sorted([k for k in arm_of if arm_of[k] == a], key=lambda k: abs(xys[k][0]))
        over = len(mine) - n_pegs[a]
        if over > 0 and n_pegs[1 - a] > sum(1 for k in arm_of if arm_of[k] == 1 - a):
            for k in mine[:over]:
                arm_of[k] = 1 - a
    order = []
    for a in (1, 0):
        ks = sorted([k for k in arm_of if arm_of[k] == a], key=lambda k: -abs(xys[k][0]))
        order += [(k, a) for k in ks]
    return order


def _dev_truth(ctx, tag, point):
    """Development records only (no effect on the policy; the official route has no hook): the simulator's pose of the movable thing
    nearest `point`, logged beside the script's own numbers."""
    if ctx.shell.hook:
        ctx.note("dev_truth_tag", tag)
        ctx.shell.hook("pose", ctx, {"c": np.asarray(point, dtype=np.float64)})


LOW_READ = 0.012  # a rim pinch reading below this (with something between the fingers) is on the very edge of the wall: V1R held-out,
#                   6 of the 9 pinches that read 0.006-0.012 lost the cup on the way, against 3 of 175 that hung (tasks_dev/hang_mugs/eval_grasp.py)
INWARD = 0.003  # then the fingers close again this much further in toward the cup's axis


def rim_pick(ctx, cs, est, g, arm, lift=0.10):
    """Pinch the rim with grasp g and lift: to the pre-grasp, straight down, close, squeeze; a reading that says only the outer edge of the
    wall is between the fingers -> open, move INWARD toward the cup's axis, close again; nothing between them -> open and close once more.
    -> skills.Held (its plan.pos = where the fingers finally closed) or None."""
    from .. import grasp as G
    from ..motion import Hold, line_or_move, safe_joint_move

    arms = ctx.arms
    plan = yield from ctx.call(G.plan_pick, arms, [g], ctx.q.clone(), (arm,), (), lift=lift, cam=ctx.head, flips=(0.0,), pool="cpu")
    if plan is None:
        ctx.note("rim pick: no plan")
        return None
    ctx.note("pick plan", plan.info)
    a, oc, R = plan.arm, G.open_cmd(g.half), plan.R
    yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], plan.q_pre, oc, via=ctx.shell.q_wide[a], v=0.13, tol=0.02, cap=70, what="to_pre")}, "to_pre")
    yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pre, plan.pos, R, oc, plan.q, v=0.012, lim=0.08, v_end=0.005, end_len=0.02,
                                        settle_tol=0.01, cap=40, what="down")}, "down")
    pos = np.asarray(plan.pos, dtype=np.float64).copy()
    inward = np.array([cs.centre[0] - pos[0], cs.centre[1] - pos[1], 0.0])
    inward /= max(float(np.linalg.norm(inward)), 1e-9)
    reading = 0.0
    for k in range(2):
        yield from ctx.run({a: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
        yield from ctx.run({a: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
        reading = float(ctx.grip[a])
        ctx.note("rim pick: reading", k, round(reading, 4))
        if reading >= LOW_READ or k == 1:
            break
        # open, shift (in toward the axis if the wall's edge was caught; in place if nothing was), close again
        yield from ctx.run({a: Grip(None, oc, min_t=3, cap=10, ramp=0.25, what="reopen")}, "reopen")
        if reading >= S.EMPTY_READ:
            new = pos + INWARD * inward
            yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], pos, new, R, oc, ctx.q[a], v=0.002, lim=0.05, cap=8, what="shift_in")}, "shift_in")
            pos = new
    if reading < S.EMPTY_READ:
        ctx.note("pick:", "missed", round(reading, 4))
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        p_now, _ = arms.fk(a, ctx.q[a])
        p_now = p_now.numpy().astype(np.float64)
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p_now, p_now + np.array([0.0, 0.0, 0.06]), R, 1.0, 0.012, cap=12, what="up")}, "up")
        return None
    plan.g.cw = float(calib.gap_of_reading(reading))  # [src:measured] the wall between the fingers, from the gripper reading
    p_now, _ = arms.fk(a, ctx.q[a])
    p_now = p_now.numpy().astype(np.float64)
    top = p_now + np.array([0.0, 0.0, lift])

    def slipped():
        return "slipped" if float(ctx.grip[a]) < S.EMPTY_READ else None

    # (V2R stopped the lift and opened the hand when the reading fell below EMPTY_READ. The reading is one finger's position: a thin
    # wall that settles toward the other finger reads "empty" while the cup hangs in the pinch - 15 of 27 such verdicts in V2R's
    # held-out episodes were wrong, and opening the hand then is what lost the cup. Go on; hang_one notes the doubt.)
    keep = bool(R4.knobs(ctx).get("keep_on", True))
    why = yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], p_now, top, R, 0.0, plan.q_lift, v=0.010, lim=0.05, cap=60, what="lift")}, "lift", until=None if keep else slipped)
    if keep and float(ctx.grip[a]) < S.EMPTY_READ:
        ctx.note("pick: reading empty after the lift, going on", round(float(ctx.grip[a]), 4))
        ctx.mem["hang_doubt"] = True
    if why:
        ctx.note("pick:", why, round(float(ctx.grip[a]), 4))
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        return None
    ctx.note("pick: holding", round(float(ctx.grip[a]), 3), "tries", 1)
    plan.pos = pos
    return S.Held(a, plan, est, float(ctx.grip[a]), 1)


def _cup_pred(ctx, arm, rel, cs, peg, tag):
    """Development records: where the script believes the cup is now (from the hand and the hold), with the simulator's truth beside it."""
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    C = HM._T(R, p.numpy()) @ np.linalg.inv(rel)
    ctx.note("hang: cup pred", {"tag": tag, "cup_origin": np.round(C[:3, 3], 4).tolist(), "cup_R": np.round(C[:3, :3], 4).tolist(),
                                "hole_local": np.round(HM.hole_local(cs, _hole_in(ctx)), 4).tolist(), "peg": peg.row(), "grip": round(float(ctx.grip[arm]), 3)})
    _dev_truth(ctx, tag, C[:3, 3] + C[:3, :3] @ np.array([0.0, 0.0, 0.5 * cs.height]))


SLIDE_TRIES = (0.0, 0.004, -0.004)  # the handle's hole raised / lowered this much (square to the peg) for a second / third slide
BLOCK_LAG = 0.004  # the hand this much further behind its command along the slide than in free motion: the handle has met the peg
GRIP_JUMP = 0.02  # or the gripper reading rose this much over its value before the slide
TIP_ZONE = 0.55  # share of the slide in which a hold-up means the handle met the peg's tip


def slide_in(ctx, arm, p0, p1, R, v=None, keep=False):
    """Slide the held cup straight from p0 to p1 (TCP points) and stop if it is held up (joint encoders: the hand falls behind its
    command, as when the handle runs into the peg's tip instead of over it). -> (why: 'blocked' | 'no line' | None, share of the way done)."""
    arms = ctx.arms
    v = V_SLIDE if v is None else v
    m = Line(arms, arm, ctx.q[arm], p0, p1, R, 0.0, v=v, lim=0.05, cap=60, what="slide")
    if not m.ok:
        return "no line", 0.0
    d = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    L = float(np.linalg.norm(d))
    d /= max(L, 1e-9)
    base, r0, odd = [], float(ctx.grip[arm]), [0]

    def blocked():
        # the soft pinch gives way before the arm is held up: the cup, pushed by the peg, turns in the fingers and prises them open (or
        # slips out). The gripper reading tells it (held-out V1R code: 0.016 -> 0.174 and 0.030 -> 0.085 when the handle met the tip;
        # within +-0.011 on every clean slide). Only near the tip: the slide starts OUT beyond it, so the handle is past the tip after
        # ~45 % of the way; a touch after that (the body against the pole or a cup below) is no reason to back out
        pa_, _ = arms.fk(arm, ctx.q[arm])
        if float((pa_.numpy().astype(np.float64) - p0) @ d) > TIP_ZONE * L:
            return None
        r = float(ctx.grip[arm])
        odd[0] = odd[0] + 1 if (r - r0 > max(GRIP_JUMP, 0.6 * r0) or (r < S.EMPTY_READ and not keep)) else 0
        if odd[0] >= 2:
            return "pushed"
        pc, _ = arms.fk(arm, ctx.tq[arm])
        pa, _ = arms.fk(arm, ctx.q[arm])
        behind = float((pc - pa).numpy().astype(np.float64) @ d)
        if len(base) < 4:
            base.append(behind)
            return None
        return "blocked" if behind > max(base) + BLOCK_LAG else None

    why = yield from ctx.run({arm: m}, "slide", until=blocked)
    pa, _ = arms.fk(arm, ctx.q[arm])
    prog = float((pa.numpy().astype(np.float64) - p0) @ d) / max(L, 1e-9)
    if why:
        ctx.tq[arm] = ctx.q[arm].clone()  # stop pushing
    return why, prog


def _hole_in(ctx):
    return float(R4.knobs(ctx).get("hole_in", HM.HOLE_IN))  # (development knob: ctx.mem["rl4"] is never set outside development tools)


def hang_one(ctx, cs, est, arm, pegs, prompts, rk=None):
    """Pick the cup and hang it on the first of `pegs` that works. -> the peg used, or None.
    rk: the rack as measured (its pole, for the way to the peg: _hang_mugs_rl4)."""
    K = R4.knobs(ctx)
    hole_in, pinch_in = _hole_in(ctx), float(K.get("pinch_in", HM.PINCH_IN))
    plan = yield from ctx.call(HM.plan_hang, ctx.arms, cs, arm, pegs, ctx.q[arm].clone(), pinch_in=pinch_in, hole_in=hole_in, pool="cpu")
    if plan is None:
        ctx.note("hang: no plan", arm)
        return None
    ctx.note("hang plan", plan.info)
    held = yield from rim_pick(ctx, cs, est, plan.grasp, arm, lift=0.10)
    if held is None:
        ctx.note("hang: pick failed")
        yield from S.retreat(ctx, arm)
        return None
    # the hang poses from where the hand actually took the cup
    T_grasp = HM._T(held.plan.R, held.plan.pos)
    rel_now = np.linalg.inv(cs.frame()) @ T_grasp  # the hand in the cup frame (rigid hold until a look says otherwise)
    T_pre, T_goal = HM.hang_poses_rel(cs, rel_now, plan.peg, plan.mouth_up, hole_in=hole_in)
    R_pre = torch.tensor(T_pre[:3, :3], dtype=torch.float32)
    if ctx.shell.hook:
        _cup_pred(ctx, arm, rel_now, cs, plan.peg, "after_lift")
    q_pre, ok = ctx.arms.solve(arm, torch.tensor(T_pre[:3, 3], dtype=torch.float32), R_pre, plan.q_pre, seeds=16, iters=60)
    if not ok:
        q_pre = plan.q_pre
    ctx.note("hang: to pre", np.round(T_pre[:3, 3], 4).tolist(), "ok", ok)
    g0 = float(ctx.grip[arm])
    # low acceleration: a pinch on a rim is a hinge about the closing axis, and a jerk swings the cup in it
    # (V2R: one straight joint-space move; it swept cups taken from the far side of the pole through the pole)
    if rk is None or K.get("route") == "v2r":
        legs = [("to_peg", JointMove(q_pre, 0.0, v=V_TURN, acc=ACC_TURN, tol=0.01, cap=110, what="to_peg"))]
    else:
        route = yield from ctx.call(R4.plan_route, ctx.arms, arm, ctx.q[arm].clone(), T_pre, q_pre, rel_now, cs, rk, plan.peg, K, pool="cpu")
        ctx.note("hang: route", route.kind, route.info)
        legs = R4.motions(ctx.arms, arm, route, T_pre, q_pre, V_TURN, ACC_TURN, K)
    for leg, m in legs:
        yield from ctx.run({arm: m}, leg)
    ctx.note("hang: grip before/after the turn", round(g0, 3), round(float(ctx.grip[arm]), 3))
    keep = bool(K.get("keep_on", True))
    if float(ctx.grip[arm]) < S.EMPTY_READ:
        if not keep:
            ctx.note("hang: dropped on the way", round(float(ctx.grip[arm]), 3))
            yield from S.retreat(ctx, arm)
            return None
        ctx.note("hang: reading empty after the turn, going on", round(float(ctx.grip[arm]), 4))  # see rim_pick: the reading cannot tell
        ctx.mem["hang_doubt"] = True
    if ctx.shell.hook:
        _cup_pred(ctx, arm, rel_now, cs, plan.peg, "at_pre")
    if REFIT:
        # how the cup sits in the fingers now: the head camera's view of it against its measured shape turned about the closing axis
        p_now, R_now = ctx.arms.fk(arm, ctx.q[arm])
        T_now = HM._T(R_now, p_now.numpy())
        closing = T_now[:3, 1].copy()
        h2 = yield from HO.refit(ctx, held, prompts, about=closing, span_deg=40.0)
        fit = h2.info_fit or {}
        if fit.get("moved"):
            rel = HM.turned_rel(cs, T_grasp, T_now, closing, float(fit["yaw"]))
            T_pre2, T_goal2 = HM.hang_poses_rel(cs, rel, plan.peg, plan.mouth_up, hole_in=hole_in)
            q2, ok2 = ctx.arms.solve(arm, torch.tensor(T_pre2[:3, 3], dtype=torch.float32), torch.tensor(T_pre2[:3, :3], dtype=torch.float32), ctx.q[arm], seeds=16, iters=60)
            ctx.note("hang: refit", {"yaw_deg": round(math.degrees(float(fit["yaw"])), 1), "iou": fit.get("iou"), "ik": ok2,
                                     "shift_mm": round(1000 * float(np.linalg.norm(T_pre2[:3, 3] - T_pre[:3, 3])), 1)})
            if ok2 and float((q2 - ctx.q[arm]).abs().max()) < 0.8:
                yield from ctx.run({arm: JointMove(q2, 0.0, v=0.04, acc=ACC_TURN, tol=0.01, cap=40, what="re_aim")}, "re_aim")
                T_pre, T_goal, R_pre = T_pre2, T_goal2, torch.tensor(T_pre2[:3, :3], dtype=torch.float32)
                rel_now = rel
    # slide in along the peg; if the handle is held up at the tip, back out beyond it and try with the hole a little higher, then lower
    _, hz, _ = HM.peg_frame(plan.peg)
    slides = []
    for k, off in enumerate(SLIDE_TRIES):
        start, goal = T_pre[:3, 3] + off * hz, T_goal[:3, 3] + off * hz
        p_now, _ = ctx.arms.fk(arm, ctx.q[arm])
        p_now = p_now.numpy().astype(np.float64)
        if float(np.linalg.norm(p_now - start)) > 0.002:
            back = Line(ctx.arms, arm, ctx.q[arm], p_now, start, R_pre, 0.0, v=0.006, lim=0.05, cap=30, what="back_out")
            if not back.ok:
                break
            yield from ctx.run({arm: back}, "back_out")
        why, prog = yield from slide_in(ctx, arm, start, goal, R_pre, keep=keep)
        slides.append((round(1000 * off, 1), why, round(prog, 2)))
        if why == "no line" and k == 0:
            q_goal, okg = ctx.arms.solve(arm, torch.tensor(goal, dtype=torch.float32), R_pre, ctx.q[arm], seeds=16, iters=60)
            yield from ctx.run({arm: JointMove(q_goal, 0.0, v=0.03, tol=0.01, cap=60, what="slide_joint")}, "slide_joint")
            break
        if not why or prog > 0.6 or (float(ctx.grip[arm]) < S.EMPTY_READ and not keep):
            break
    ctx.note("hang: slides", slides)
    yield from ctx.steps(2)
    C_goal = T_goal @ np.linalg.inv(rel_now)  # where the cup frame should be now
    ctx.note("hang: at goal", {"cup_origin": np.round(C_goal[:3, 3], 4).tolist(), "cup_R": np.round(C_goal[:3, :3], 4).tolist(),
                               "hole_local": np.round(HM.hole_local(cs, hole_in), 4).tolist(), "peg": plan.peg.row(), "grip": round(float(ctx.grip[arm]), 3)})
    _dev_truth(ctx, "before_release", C_goal[:3, 3] + C_goal[:3, :3] @ np.array([0.0, 0.0, 0.5 * cs.height]))
    yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="let_go")}, "let_go")
    yield from ctx.steps(3)
    # back the fingers off the rim along the hand's approach axis, then up and toward the robot
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    a = R[:, 0].numpy().astype(np.float64)
    back = p - 0.07 * a
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, back, R, 1.0, v=0.006, lim=0.06, cap=20, what="back_off")}, "back_off")
    p2, _ = ctx.arms.fk(arm, ctx.q[arm])
    p2 = p2.numpy().astype(np.float64)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p2, p2 + np.array([0.0, -0.06, 0.04]), R, 1.0, v=0.012, lim=0.08, cap=12, what="exit")}, "exit")
    _dev_truth(ctx, "after_exit", C_goal[:3, 3] + C_goal[:3, :3] @ np.array([0.0, 0.0, 0.5 * cs.height]))
    yield from S.retreat(ctx, arm)
    return plan.peg


def measure_and_hang(ctx, f, arm, rk, used, cup_prompts, upright=None):
    """Measure one cup (a low and a top wrist look) and hang it on a free peg on its arm's side (else the other side's).
    -> "hung" | "hung?" (hung as far as the script can tell, but the gripper read empty on the way) | "failed" (picked or tried and
    lost) | "skip" (no estimate) | "not_cup" (no handle, or lying on its side: nothing to hang by) | "stop" (no free peg left)."""
    if all(float((ctx.q[a] - ctx.shell.q_wide[a]).abs().max()) < 0.06 for a in (0, 1)):
        ctx.mem["head_ref"] = ctx.rgb("cam_head").copy()  # the scene as it is now, arms out of view: what the in-hand look compares with
    est = yield from S.inspect(ctx, f, cup_prompts, looks=("low", "top"), arm=arm)
    if est is None or not est.ok:
        return "skip"
    cs = HS.cup_shape(est)
    ctx.note("cup", {"xy": np.round(cs.centre, 4).tolist(), "r": round(cs.r, 4), "h": round(cs.height, 4),
                     "handle_deg": None if cs.handle is None else round(math.degrees(cs.handle), 1), "reach": round(cs.reach, 4),
                     "h_lo": round(cs.h_lo, 4), "h_hi": round(cs.h_hi, 4), **cs.info})
    if not cs.ok:  # nothing sticks out: no handle to hang it by (not one of the things to hang)
        return "not_cup"
    if upright is not None and cs.info.get("inliers", 0.0) < upright:  # the outline is not a round body seen from above: it lies on its side
        ctx.note("cup: not upright", cs.info.get("inliers"))
        return "not_cup"
    side = 1 if arm == 1 else -1
    pegs = [p for p in rk.side_pegs(side) if id(p) not in used]
    if not pegs:
        side, arm = -side, 1 - arm
        pegs = [p for p in rk.side_pegs(side) if id(p) not in used]
    if not pegs:
        return "stop"
    ctx.mem["hang_doubt"] = False
    peg = yield from hang_one(ctx, cs, est, arm, pegs, cup_prompts, rk=rk)
    if peg is None:
        return "failed"
    used.add(id(peg))
    return "hung?" if ctx.mem.get("hang_doubt") else "hung"


SAME = 0.03  # [src:hand-set] a cup seen this near (head view, on the table) to a place measured as having nothing to hang by is that thing


def table_cups(ctx, W, prompts):
    """The cups the head camera sees standing on the table in front of the rack (not on a peg), within reach, and not where a measurement
    already found nothing to hang them by. -> [Found]."""
    rk = W["rk"]
    found = yield from S.see(ctx, prompts, consensus=True, threshold=0.1)
    out = []
    for f in found:
        if f.score < MIN_CUP_SCORE or not HM.reachable_xy(f.xy) or float(f.xy[1]) >= float(rk.pole[1]) - FRONT:
            continue
        if any(math.hypot(float(f.xy[0]) - x, float(f.xy[1]) - y) < SAME for x, y in W["not_cups"]):
            continue
        out.append(f)
    return out


@script(r"^hang all the (?P<things>[a-z ]+?) on the (?P<rack>[a-z ]+?)\.?$")
def hang_all(ctx, things, rack):
    cup_prompts = phrase_prompts(_singular(things))
    cup_prompts += [g for g in GENERIC_CUP if g not in cup_prompts]
    rack_prompts = phrase_prompts(rack) + [g for g in GENERIC_RACK if g not in phrase_prompts(rack)]
    W = {"rk": None, "used": set(), "not_cups": [], "places": None, "hung": 0}

    def first_pass(ctx):
        """Find the rack and the cups, measure the rack, then measure and hang every cup in turn. -> False if nothing was seen."""
        yield from S.observe_pose(ctx)
        racks = yield from S.see(ctx, rack_prompts, threshold=0.1, max_area=120000)
        racks = [f for f in racks if f.info.get("area_px", 0) >= 2500]
        cups = yield from S.see(ctx, cup_prompts, consensus=True, threshold=0.1)
        cups = [f for f in cups if f.score >= MIN_CUP_SCORE and HM.reachable_xy(f.xy) and not any((f.mask & r.mask).sum() > 0.5 * f.mask.sum() for r in racks[:1])]
        ctx.result["n_cups_seen"] = len(cups)
        if not racks or not cups:
            ctx.note("nothing to do", len(racks), len(cups))
            ctx.result["fail"] = "no rack" if not racks else "no cups"
            return False
        rk = yield from look_at_rack(ctx, racks[0], rack_prompts)
        yield from S.observe_pose(ctx)
        if rk is None or not (rk.side_pegs(-1) or rk.side_pegs(1)):
            ctx.result["fail"] = "no pegs"
            return True
        ctx.result.pop("fail", None)
        ctx.result["pegs"] = {"left": len(rk.side_pegs(-1)), "right": len(rk.side_pegs(1))}
        W["rk"] = rk
        # where the check has to see the table: where the cups stood ([src:hand-set] 2 cm up, as Found.xy), and the pole's foot
        W["places"] = np.array([[float(f.xy[0]), float(f.xy[1]), TZ + 0.02] for f in cups] + [[float(rk.pole[0]), float(rk.pole[1]), TZ]])
        yield from S.scene(ctx)
        for k, arm in assign([f.xy for f in cups], rk):
            got = yield from measure_and_hang(ctx, cups[k], arm, rk, W["used"], cup_prompts)
            if got == "stop":
                break
            W["hung"] += got in ("hung", "hung?")
        ctx.result["hung_tries"] = W["hung"]
        return True

    def check(ctx):
        """Done when the head camera sees no cup left standing on the table in front of the rack (a cup that slipped out of the
        fingers on the way, or one that has not been hung yet). Looks from where the hands are when they leave that view free."""
        if W["rk"] is None:
            return False, "rack"
        if not S.head_sees(ctx, W["places"])[0]:
            yield from S.observe_pose(ctx)
        left = yield from table_cups(ctx, W, cup_prompts)
        ctx.note("check: cups on the table", [np.round(f.xy[:2], 3).tolist() for f in left])
        return (not left), left

    def repair(ctx, what):
        """Find and measure the rack again if it was not measured; else measure and hang the cups still on the table on free pegs.
        -> False when there is nothing it can do (no free peg left)."""
        if what == "rack":
            return (yield from first_pass(ctx))
        rk, used = W["rk"], W["used"]
        if not any(id(p) not in used for sd in (-1, 1) for p in rk.side_pegs(sd)):
            ctx.note("repair: no free peg")
            return False
        for k, arm in assign([f.xy for f in what], rk):
            got = yield from measure_and_hang(ctx, what[k], arm, rk, used, cup_prompts, upright=UPRIGHT)
            if got == "stop":
                break
            if got == "not_cup":
                W["not_cups"].append((float(what[k].xy[0]), float(what[k].xy[1])))
            W["hung"] += got in ("hung", "hung?")
        ctx.result["hung_tries"] = W["hung"]
        return True

    yield from first_pass(ctx)
    yield from S.work_until_done(ctx, check, repair)
