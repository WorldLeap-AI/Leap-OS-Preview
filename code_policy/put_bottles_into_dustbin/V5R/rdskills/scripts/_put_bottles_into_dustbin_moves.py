"""Helpers of scripts/put_bottles_into_dustbin.py: moves that keep clear of what stands on the table, a pinch grasp executed from a
grasp.plan_pick plan, carrying a held thing over an opening and letting go, and the hand-to-hand handover in the air (planning for both
arms; one sub-script per arm: `give` and `receive`, which meet through a shared dict).

Generic two-arm pieces wanted in the library (requests/put_bottles_into_dustbin.md): transit (high route), grab (pick with an
obstacle-aware approach), plan_handover / give / receive."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from .. import calib, grasp as G, objects as O, skills as S
from ..hull import View
from ..kin import hand_rot, side_rot
from ..motion import Grip, Hold, JointMove, Line, Path, densify, line_or_move, safe_joint_move, slerp_R
from . import _put_bottles_into_dustbin_rl as RL
from ._put_bottles_into_dustbin_geom import (HALF_OPEN, MAX_W, SIDE_W, TZ, InHand, as_np, as_t, body_clear_of, hand_clear, in_hand, plan_drop,
                                              rot_z)

MISS = 0.03  # gripper reading after closing on a round body 5-8 cm wide: < this = nothing between the fingers (empty hand < 0.006)
WIDE_W = 0.081  # widest body the receiving hand takes when nothing narrower is on its side (open gap 8.9 cm)
HIGH_Z = 1.08  # TCP height of the route over the table when a straight joint move would sweep something


def fk(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64), R.numpy().astype(np.float64)


def obstacle_cloud(bodies, exclude=(), max_pts=1200):
    """Clearance points of the bodies still on the table (their hull points, thinned; an upright one not yet measured from close by
    is made 7 cm taller: its top from the head view and monocular depth runs low)."""
    pts = []
    for b in bodies:
        if b in exclude or b.state != "table":
            continue
        P = b.est.points
        pts.append(P[:: max(1, len(P) // 250)])
        if b.standing and not b.measured:
            r = 0.5 * b.width
            ring = [(b.centre[0] + r * math.cos(t), b.centre[1] + r * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)
                    for z in np.linspace(b.top, b.top + RL.top_margin(b), 4)]
            pts.append(np.asarray(ring))
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(P) > max_pts:
        P = P[np.random.default_rng(0).choice(len(P), max_pts, replace=False)]
    return P


def _not_touching(arms, arm, q0, pts, margin):
    """The obstacle points the arm is not already within `margin` of at q0. The arm stands at q0 without having pushed anything, so a
    point it is "inside" there is the obstacle model's doing (the coarse hull of a thing not yet measured is fat, and an upright one
    is made 7 cm taller): left in, such a point rules out every route from q0, and the hand takes the 40-70 step way over the top."""
    if pts is None or not len(pts):
        return pts
    P, rad = arms.body(arm, torch.as_tensor(q0, dtype=torch.float32))
    O = torch.as_tensor(np.asarray(pts), dtype=torch.float32)
    d = torch.cdist(P[0], O) - rad[:, None]
    keep = (d > margin).all(0).numpy()
    return np.asarray(pts)[keep]


def _clear(arms, arm, q0, q1, obst, target=None, n=10, upto=0.8):
    """The straight joint move q0 -> q1 keeps clear of `obst` all the way and of `target` (the thing about to be grasped) up to `upto`
    of the way (the hand ends next to it). Obstacle points the arm is already touching at q0 (by the model) do not count."""
    obst = _not_touching(arms, arm, q0, obst, 0.012)
    if not arms.path_clear(arm, q0, q1, n=n, obstacles=obst if obst is not None and len(obst) else None, obstacle_margin=0.012):
        return False
    if target is None or not len(target):
        return True
    q0, q1 = torch.as_tensor(q0, dtype=torch.float32), torch.as_tensor(q1, dtype=torch.float32)
    f = torch.linspace(0.0, upto, n + 1)[1:, None]
    return bool(arms.clear(arm, q0 + (q1 - q0) * f, obstacles=target, obstacle_margin=0.01, static=False).all())


V_MOVE = 0.17  # rad / step for an empty hand's joint moves (V1R 0.13: 77 of 120 official episodes ran out of the 700 steps)


def plan_arc(arms, arm, q0, q_goal, grip, obst, target, p0, R0, pg, Rg, what="transit", r_min=0.15, back=0.05, step=0.045):
    """The hand goes round the thing to the goal's side: from where it is (a look pose beside the thing) along an arc about the
    thing's vertical axis (radius, height and the hand's rotation changing evenly; never nearer the axis than r_min) to a point
    `back` behind the goal on the goal's own bearing, then straight in to the goal. The short way round first, then the long way.
    IK is followed from q0 all along; the arm keeps 1.2 cm clear of the obstacle points and of the thing's own points on the arc.
    -> a motion (motion.Path), or None."""
    T = np.asarray(target, dtype=np.float64)
    c = 0.5 * (T[:, :2].min(0) + T[:, :2].max(0))
    d0, dg = p0[:2] - c, pg[:2] - c
    r0, rg = float(np.linalg.norm(d0)), float(np.linalg.norm(dg))
    if r0 < 0.10 or rg < 0.04:  # right over the thing (a look from above), or a goal on its axis: not a case for going round
        return None
    f0, fg = math.atan2(d0[1], d0[0]), math.atan2(dg[1], dg[0])
    rb = max(rg + back, r_min)
    q_goal = torch.as_tensor(q_goal, dtype=torch.float32)
    of = _not_touching(arms, arm, q0, obst, 0.012)
    turn0 = (fg - f0 + math.pi) % (2 * math.pi) - math.pi
    for turn in (turn0, turn0 - math.copysign(2 * math.pi, turn0)):
        length = max(abs(turn) * 0.5 * (max(r0, r_min) + rb), abs(rb - r0), abs(pg[2] - p0[2]), 1e-6)
        n = max(3, int(math.ceil(length / step)))
        q, traj, ok = q0.clone(), [], True
        for k in range(1, n + 1):
            u = k / n
            w = 0.5 - 0.5 * math.cos(math.pi * u)  # eased
            r = max((1 - w) * r0 + w * rb, min(r0, r_min))
            f = f0 + w * turn
            p = np.array([c[0] + r * math.cos(f), c[1] + r * math.sin(f), (1 - w) * p0[2] + w * pg[2]])
            qn, good = arms.follow(arm, p, torch.tensor(slerp_R(R0, Rg, w), dtype=torch.float32), q)
            if not good or float((qn - q).abs().max()) > 0.35:
                ok = False
                break
            traj.append(qn)
            q = qn
        if not ok:
            continue
        pb = np.array([c[0] + rb * math.cos(fg), c[1] + rb * math.sin(fg), pg[2]])
        m_in = Line(arms, arm, q, pb, pg, Rg, grip, v=0.02, lim=0.08, cap=30, what=what + "_in")
        if not m_in.ok or float((m_in.traj[-1] - q_goal).abs().max()) > 0.15:
            continue
        Q = torch.stack(traj)
        if not bool(arms.clear(arm, Q, obstacles=of if of is not None and len(of) else None, obstacle_margin=0.012).all()):
            continue
        if not bool(arms.clear(arm, Q, obstacles=T, obstacle_margin=0.012, static=False).all()):
            continue
        Qi = torch.stack(m_in.traj)
        if len(obst) and not bool(arms.clear(arm, Qi, obstacles=obst, obstacle_margin=0.012).all()):
            continue
        try:
            full = densify(q0, traj, 0.14) + list(m_in.traj)
        except ValueError:
            continue
        return Path(full, grip, settle_tol=0.015, cap=30, what=what + "_arc")
    return None


def route_kind(arms, arm, q0, q_goal, grip, obst, q_wide, v=V_MOVE, what="transit", high=HIGH_Z, target=None, safe_high=0, arc=0):
    """Which way `transit` goes from q0 to q_goal (the checks of version 3 in the same order): "direct" (a straight joint move is
    clear), "line" (a straight line of the hand is), "via" (through the observation pose), else over the top: "high_safe" (safe_high
    on and a route that comes down behind the goal is clear), "high" (version 3's: up, across at the top height, straight down on the
    goal), "high_noik" (the goal pose raised to the top height has no IK: the last leg is an unchecked joint move).
    -> (kind, what transit needs to carry it out)."""
    q0 = torch.as_tensor(q0, dtype=torch.float32).clone()
    q_goal = torch.as_tensor(q_goal, dtype=torch.float32)
    if _clear(arms, arm, q0, q_goal, obst, target):
        return "direct", None
    allp = np.concatenate((obst, target)) if target is not None and len(target) and len(obst) else (target if target is not None and len(target) else obst)
    p0, R0 = arms.fk(arm, q0)
    p0, R0 = p0.numpy().astype(np.float64), R0.numpy().astype(np.float64)
    pg, Rg = arms.fk(arm, q_goal)
    pg, Rg = pg.numpy().astype(np.float64), Rg.numpy().astype(np.float64)
    if 0.03 < float(np.linalg.norm(pg - p0)) < 0.45:
        m = Line(arms, arm, q0, p0, pg, R0, grip, v=0.03, R1=Rg, lim=0.1, eased=True, cap=60, what=what + "_line")
        if m.ok and float((m.traj[-1] - q_goal).abs().max()) < 0.15:
            Q = torch.stack(m.traj)
            n_free = max(1, int(0.8 * len(Q)))
            of = _not_touching(arms, arm, q0, obst, 0.012)
            if bool(arms.clear(arm, Q, obstacles=of if of is not None and len(of) else None, obstacle_margin=0.012).all()) and (
                    target is None or not len(target) or bool(arms.clear(arm, Q[:n_free], obstacles=target, obstacle_margin=0.01, static=False).all())):
                return "line", {"m": m}
    if arc and target is not None and len(target):
        ma = plan_arc(arms, arm, q0, q_goal, grip, obst, target, p0, R0, pg, Rg, what=what)
        if ma is not None:
            return "arc", {"m": ma}
    if _clear(arms, arm, q0, q_wide, allp) and _clear(arms, arm, q_wide, q_goal, obst, target):
        return "via", None
    zh = max(high, p0[2], pg[2])
    aux = {"p0": p0, "R0": R0, "pg": pg, "Rg": Rg, "zh": zh, "allp": allp}
    if safe_high:
        sp = plan_safe_high(arms, arm, q0, q_goal, grip, obst, target, aux, what=what)
        if sp is not None:
            aux["safe"] = sp
            return "high_safe", aux
    over = np.array([pg[0], pg[1], zh])
    qo, ok = arms.solve(arm, tuple(over), torch.as_tensor(Rg, dtype=torch.float32), q_goal, seeds=16, iters=50)
    aux.update(over=over, qo=qo, ok=bool(ok))
    return ("high" if ok else "high_noik"), aux


def plan_safe_high(arms, arm, q0, q_goal, grip, obst, target, aux, what="transit", backs=(0.10, 0.15, 0.06), tops=(None, 1.04, 1.00)):
    """A route over the top for a level hand that does not come down on the thing: straight up, across (a joint move, checked) to a
    point `back` behind the goal along the hand's approach, straight down there, level in to the goal. The first combination of
    (how far back, how high) whose poses all have IK and whose legs keep the arm 1.2-1.5 cm clear of every obstacle point and of the
    thing's own points. -> the motions' data, or None (then version 3's route is flown)."""
    p0, R0, pg, Rg, zh0, allp = aux["p0"], aux["R0"], aux["pg"], aux["Rg"], aux["zh"], aux["allp"]
    a = np.array([Rg[0, 0], Rg[1, 0], 0.0])
    n = float(np.linalg.norm(a))
    if n < 0.75:  # the hand does not come in level: version 3's route
        return None
    a /= n
    Rt = torch.as_tensor(Rg, dtype=torch.float32)
    q_goal = torch.as_tensor(q_goal, dtype=torch.float32)
    obs_all = allp if allp is not None and len(allp) else None
    why = aux.setdefault("safe_why", {})

    def no(k):
        why[k] = why.get(k, 0) + 1

    for back in backs:
        pb = pg - back * a
        for top in tops:
            zh = zh0 if top is None else max(float(top), p0[2])
            if top is not None and zh >= zh0 - 1e-6:
                continue
            up = np.array([p0[0], p0[1], zh])
            over = np.array([pb[0], pb[1], zh])
            qo, ok = arms.solve(arm, tuple(over), Rt, q_goal, seeds=16, iters=50)
            if not ok:
                no("over_ik")
                continue
            m_up = Line(arms, arm, q0, p0, up, R0, grip, v=0.03, lim=0.1, cap=40, what=what + "_up")
            q_up = m_up.traj[-1]
            if not arms.path_clear(arm, q_up, qo, n=12, obstacles=obs_all, obstacle_margin=0.015):
                no("across")
                continue
            m_dn = Line(arms, arm, qo, over, pb, Rg, grip, v=0.03, lim=0.1, cap=40, what=what + "_down")
            if not m_dn.ok:
                no("down_ik")
                continue
            if not bool(arms.clear(arm, torch.stack(m_dn.traj), obstacles=obs_all, obstacle_margin=0.012).all()):
                no("down_clear")
                continue
            m_in = Line(arms, arm, m_dn.traj[-1], pb, pg, Rg, grip, v=0.02, lim=0.08, cap=30, what=what + "_in")
            if not m_in.ok or float((m_in.traj[-1] - q_goal).abs().max()) > 0.15:
                no("in_ik")
                continue
            Q = torch.stack(m_in.traj)
            if len(obst) and not bool(arms.clear(arm, Q, obstacles=obst, obstacle_margin=0.012).all()):
                no("in_obst")
                continue
            if target is not None and len(target) and not bool(arms.clear(arm, Q, obstacles=target, obstacle_margin=0.008, static=False).all()):
                no("in_target")
                continue
            return {"back": back, "zh": zh, "up": up, "over": over, "pb": pb, "qo": qo}
    return None


def transit(ctx, arm, q_goal, grip, obst, v=V_MOVE, what="transit", high=HIGH_Z, target=None):
    """Joint move to q_goal, keeping the arm (with its open hand) clear of the table, the camera stand and the `obst` points (and of
    the `target` points except at the very end): straight in joint space if that is clear; else a straight line of the hand; else
    through the observation pose (hand up and back) if both legs are clear; else over: straight up to `high`, a joint move to the goal
    pose raised to that height, straight down. (route_kind decides; with RL.PARAMS["safe_high"] the route over the top comes down
    behind the goal and goes in level.)"""
    arms = ctx.arms
    q0 = ctx.q[arm].clone()
    par = RL.params(ctx)
    kind, aux = route_kind(arms, arm, q0, q_goal, grip, obst, ctx.shell.q_wide[arm], v=v, what=what, high=high, target=target,
                           safe_high=int(par.get("safe_high", 0)), arc=int(par.get("arc", 0)))
    if kind == "direct":
        yield from ctx.run({arm: JointMove(q_goal, grip, v=v, tol=0.02, cap=90, what=what)}, what)
        return True
    if kind == "line":
        # a straight line of the hand (its turn spread along it): from a look pose beside the thing to a pre-grasp beside it, the hand
        # goes round less than the joints' straight move does (V2R took the 40-60 step high route 0.65 times an episode)
        yield from ctx.run({arm: aux["m"]}, what + "_line")
        yield from ctx.run({arm: JointMove(q_goal, grip, v=0.08, tol=0.02, cap=30, what=what)}, what)
        return True
    if kind == "arc":
        ctx.note("route round the thing", what, len(aux["m"].traj))
        yield from ctx.run({arm: aux["m"]}, what + "_arc")
        yield from ctx.run({arm: JointMove(q_goal, grip, v=0.08, tol=0.02, cap=30, what=what)}, what)
        return True
    qw = ctx.shell.q_wide[arm]
    if kind == "via":
        ctx.note("route via the observation pose", what)
        yield from ctx.run({arm: JointMove(qw, grip, v=v, tol=0.06, cap=60, what=what + "_via")}, what + "_via")
        yield from ctx.run({arm: JointMove(q_goal, grip, v=v, tol=0.02, cap=90, what=what)}, what)
        return True
    p0, R0, pg, Rg, zh = aux["p0"], aux["R0"], aux["pg"], aux["Rg"], aux["zh"]
    if kind == "high_safe":
        sp = aux["safe"]
        ctx.note("high route, down behind", what, np.round(p0, 3).tolist(), np.round(pg, 3).tolist(), {"back": sp["back"], "zh": round(float(sp["zh"]), 3)})
        m = Line(arms, arm, q0, p0, sp["up"], R0, grip, v=0.03, lim=0.1, cap=40, what=what + "_up")
        yield from ctx.run({arm: m}, what + "_up")
        yield from ctx.run({arm: JointMove(sp["qo"], grip, v=v, tol=0.03, cap=90, what=what + "_over")}, what + "_over")
        m = Line(arms, arm, ctx.q[arm], sp["over"], sp["pb"], Rg, grip, v=0.03, lim=0.1, cap=40, what=what + "_down")
        if m.ok:
            yield from ctx.run({arm: m}, what + "_down")
            m = Line(arms, arm, ctx.q[arm], sp["pb"], pg, Rg, grip, v=0.02, lim=0.08, cap=30, what=what + "_in")
            if m.ok:
                yield from ctx.run({arm: m}, what + "_in")
        yield from ctx.run({arm: JointMove(q_goal, grip, v=0.08, tol=0.02, cap=60, what=what)}, what)
        return True
    up = np.array([p0[0], p0[1], zh])
    over = np.array([pg[0], pg[1], zh])
    f = torch.linspace(0.0, 1.0, 11)[1:, None]
    Qs = q0 + (torch.as_tensor(q_goal, dtype=torch.float32) - q0) * f
    ctx.note("high route", what, np.round(p0, 3).tolist(), np.round(pg, 3).tolist(),
             {"rig": arms.clear(arm, Qs).int().tolist(), "obst": arms.clear(arm, Qs, obstacles=obst if len(obst) else None, obstacle_margin=0.012).int().tolist()})
    if aux.get("safe_why"):
        ctx.note("high route: no way down behind", what, aux["safe_why"])
    m = Line(arms, arm, q0, p0, up, R0, grip, v=0.03, lim=0.1, cap=40, what=what + "_up")
    yield from ctx.run({arm: m}, what + "_up")
    qo, ok = aux["qo"], aux["ok"]
    if ok:
        yield from ctx.run({arm: JointMove(qo, grip, v=v, tol=0.03, cap=90, what=what + "_over")}, what + "_over")
        m = Line(arms, arm, ctx.q[arm], over, pg, Rg, grip, v=0.03, lim=0.1, cap=40, what=what + "_down")
        if m.ok:
            yield from ctx.run({arm: m}, what + "_down")
    yield from ctx.run({arm: JointMove(q_goal, grip, v=0.08, tol=0.02, cap=60, what=what)}, what)
    return True


SIDE_AZIMS = (70.0, 55.0, -55.0, 85.0, -70.0, 40.0, -40.0, 25.0)


def inspect_side(ctx, found, prompts, arm, azims=SIDE_AZIMS, res=0.0025, v=V_MOVE, h_hint=None):
    """skills.inspect with one low look taken from the side (azimuth 40-85 deg off the robot's side) instead of from the front: the head
    camera and a front low look see a tall upright body from nearly the same direction, and their hull runs 3-5 cm long along it
    (held-out: 24 cm bottles 30-47 mm off); a look from the side crosses it. The look is low enough (<= 38 deg) to bound the top.
    Falls back to skills.inspect's own low look. h_hint: the thing's height where the monocular estimate is known to be wrong.
    -> Estimate or None."""
    head = ctx.head
    coarse, h_mono = S.coarse_of(ctx, found.mask)
    if not coarse.ok:
        return None
    if h_hint:  # the caller knows better how tall it is than the monocular depth does (an upright thing taken for a lying one)
        h_mono = float(h_hint)
        if RL.params(ctx).get("upright_h"):  # and the cone is cut there too: the wrist mask is looked for where the whole thing is
            c2 = O.from_head(head, found.mask, height=min(0.25, h_mono + 0.03), res=0.004)
            if c2.ok:
                coarse = c2
    obst, _ = S.obstacles_except(ctx, found.mask)
    P = head.mask_points_on_plane(found.mask, TZ + (0.5 * h_mono if h_mono else 0.03))
    c = np.nanmedian(P, 0)
    h_plan = min(0.25, 1.3 * h_mono + 0.02) if h_mono else 0.06
    target = np.array([c[0], c[1], TZ + min(0.11, 0.5 * h_plan)])
    d_low = max(0.26, 0.9 * h_plan + 0.14)
    plan = ctx.rig.plan_look(arm, target, ctx.q[arm], dists=(d_low, d_low - 0.04, d_low + 0.06), elevs_deg=(30.0, 25.0, 38.0), azims_deg=azims,
                             obstacles=obst if len(obst) else None)
    if plan is None:
        ctx.note("side look: no pose, front look instead")
        est = yield from S.inspect(ctx, found, prompts, looks=("low",), arm=arm, only_arm=True, v=v)
        return est
    Pc = coarse.points[:: max(1, len(coarse.points) // 300)]  # the thing itself too: the hand swings down beside it
    obst_m = np.concatenate((obst, Pc)) if len(obst) else Pc
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], 1.0, via=ctx.shell.q_wide[arm], v=v, tol=0.015, cap=45, what="look_side",
                                             obstacles=obst_m)}, "look_side")
    yield from ctx.steps(2)
    rgb = ctx.rgb(S.WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    view, vinfo = yield from ctx.call(S._wrist_job, cam, rgb, list(prompts), coarse.points, S.wrist_self_mask(ctx, arm), "low")
    vinfo.update(kind="side", arm=arm, elev=plan["elev"], azim=plan["azim"], dist=plan["dist"])
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": view, "kind": "side", "arm": arm})
    hv = View(head, found.mask, None, dilate=1, name="head")
    if view is None:
        ctx.note("side look: not found in the wrist image, front look instead", vinfo)
        est = yield from S.inspect(ctx, found, prompts, looks=("low",), arm=arm, only_arm=True, v=v)
        return est
    else:
        views = [hv, view]
        est = yield from ctx.call(S._hull_job, list(views), res, (1.25 * h_mono + 0.01) if h_mono else 0.05)
    est.views = views
    est.info.update(looks=[vinfo], source=est.source, n_views=len(views), height=round(est.height, 4), seen=round(est.height_seen, 2),
                    rect=[round(est.centre[0], 4), round(est.centre[1], 4), round(est.size[0], 4), round(est.size[1], 4), round(math.degrees(est.yaw), 1)])
    ctx.note("inspect_side", est.info)
    if ctx.shell.hook:
        ctx.shell.hook("estimate", ctx, {"est": est, "found": found})
    return est


def plan_pinch(arms, arm, cands, q_now, used=(), lift=0.10, pre_d=0.08, cam=None, other_mask=None, obstacles=None, lean_ok=None,
               tilt_cost=0.002, clutter_w=0.15, n_cands=10, route=None):
    """grasp.plan_pick for one arm, with a filter on the hand's lean: lean_ok(g, approach) -> bool (e.g. a hand that will meet the other
    hand in the air must lean away from it). Same checks: IK of grasp / pre-grasp / lift on one branch, the arm clear of the obstacle
    points at the pre-grasp, open fingers on other things charged. lean_ok(g, R): R the hand rotation (columns: approach, closing axis,
    wrist-camera side). -> grasp.PickPlan or None."""
    cands = [g for g in cands if not G.similar(g, used)]
    for g in cands:
        g.info["clutter"] = G.clutter(g, cam, other_mask) if cam is not None else 0.0
    ranked = sorted(cands, key=lambda g: g.cost + clutter_w * g.info["clutter"])
    cands = []
    for kind in dict.fromkeys(g.kind for g in ranked):  # the best few of every kind (a level grasp blocked: the neck pinch is still tried)
        cands += [g for g in ranked if g.kind == kind][:n_cands]
    options = []
    for g in cands:
        combos, poses = [], []
        for tilt in (g.tilts or (G.SIDE_PITCH if g.side else G.TILTS)):
            for flip in (0.0, math.pi):
                # side: hand level (pointing down by `tilt`), approach heading g.ang, flip = which way the closing axis (and the wrist
                # camera) faces; top: hand from above, closing axis at heading g.ang
                R = side_rot(g.ang, tilt, bool(flip)) if g.side else hand_rot(g.ang + flip, tilt)
                a = R[:, 0].numpy().astype(np.float64)
                if lean_ok is not None and not lean_ok(g, R.numpy().astype(np.float64)):
                    continue
                pos = g.pos.copy()
                if not g.side:
                    low = pos[2] + a[2] * calib.TIP - 0.011 * abs(math.sin(tilt))
                    need = TZ + min(0.003, g.zt)
                    if low < need:
                        pos[2] += need - low
                combos.append((tilt, R, pos, pos - a * pre_d, pos + np.array([0.0, 0.0, lift]), len(poses)))
                poses += [(pos, R), (pos - a * pre_d, R), (pos + np.array([0.0, 0.0, lift]), R)]
        if not poses:
            continue
        sol = arms.solve_many(arm, poses, q_now[arm])
        for tilt, R, pos, pre, up, k0 in combos:
            (q, ok), (qp, okp), (ql, okl) = sol[k0], sol[k0 + 1], sol[k0 + 2]
            if not (ok and okp and okl) or float((qp - q).abs().max()) > 1.2 or float((ql - q).abs().max()) > 1.2:
                continue
            # the arm clear of the other things at the pre-grasp and at the grasp (a leaning hand's wrist reaches over the next bottle;
            # at the grasp the fingertips are meant to be just above the table, so only the other things count there)
            if obstacles is not None and len(obstacles) and not (bool(arms.clear(arm, qp[None], obstacles=obstacles, obstacle_margin=0.01)[0])
                                                                  and bool(arms.clear(arm, q[None], table_margin=0.005 if g.side else -0.05, obstacles=obstacles,
                                                                                      obstacle_margin=0.008)[0])):
                continue
            if g.side and not bool(arms.clear(arm, q[None], table_margin=0.005)[0]):  # a level hand's beam / camera low over the table
                continue
            move = float((qp - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
            total = g.cost + clutter_w * g.info["clutter"] + tilt_cost * abs(math.degrees(tilt)) + 0.005 * move
            options.append((total, G.PickPlan(arm, g, R, pos, pre, up, q, qp, ql, tilt, total)))
    if not options:
        return None
    if route is None:
        return min(options, key=lambda o: o[0])[1]
    # (route: the options near the best are compared with the route to their pre-grasps charged; RL.route_arg)
    options.sort(key=lambda o: o[0])
    if route.get("pick") is not None:  # development: the option of this rank, whatever its route
        return options[min(int(route["pick"]), len(options) - 1)][1]
    best, pick, pick_score = options[0][0], None, None
    for total, pl in options[: route["max"]]:
        if pick is not None and total > best + route["slack"]:
            break
        kind, _ = route_kind(arms, arm, q_now[arm], pl.q_pre, G.open_cmd(pl.g.half), route["obst"], route["q_wide"], what="to_pre", target=route["target"],
                             safe_high=route["safe_high"], arc=route["arc"])
        score = total + float(route["pen"].get(kind, 0.0))
        if pick is None or score < pick_score - 1e-9:
            pick, pick_score = pl, score
            pick.route = kind
        if score <= total + 1e-9:  # no charge on this route: nothing after it (dearer grasps) can come out cheaper
            break
    return pick


def grab(ctx, arm, body, cands, obst, other_mask=None, lift=0.10, tries=2, lean_ok=None, n_cands=10, quiet=False):
    """Pinch the body with one of the candidates (plan_pinch picks a reachable one), lift straight up by `lift`.
    The gripper reading after closing says whether something is between the fingers.
    -> (InHand, plan), (None, None) after a miss or a slip, (None, "unreachable") when no candidate could be planned at all."""
    arms = ctx.arms
    used = []
    for k in range(tries):
        plan = yield from ctx.call(plan_pinch, arms, arm, cands, ctx.q.clone(), tuple(used), lift=lift, cam=ctx.head, other_mask=other_mask,
                                   obstacles=obst if len(obst) else None, lean_ok=lean_ok, n_cands=n_cands, pool="cpu", route=RL.route_arg(ctx, arm, body, obst))
        if plan is None:
            if not quiet or k:
                ctx.note("grab: no reachable pinch", arm, len(cands))
            return None, (None if k else "unreachable")
        used.append((plan.g.pos, plan.g.ang))
        ctx.note("grab plan", plan.info, plan.g.info)
        if getattr(plan, "route", None):
            ctx.note("grab route", arm, plan.route)
        held, why = yield from grab_exec(ctx, arm, body, plan, obst, k)
        if held is not None:
            return held, plan
        if why == "slipped":
            return None, None  # it fell: where it lies now is for a new look
        if plan.g.kind == "side" and k + 1 >= int(RL.params(ctx).get("side_tries", 2)):
            return None, None  # a level grasp that missed has moved the thing: a new look before the next one
    return None, None


def grab_exec(ctx, arm, body, plan, obst, k=0):
    """Carry out one planned grasp: to the pre-grasp, in, close, lift. -> (InHand, None), or (None, "missed" / "slipped") with the
    hand open again and 6 cm up."""
    arms = ctx.arms
    if True:
        oc = G.open_cmd(plan.g.half)
        P = body.est.points
        yield from transit(ctx, arm, plan.q_pre, oc, obst, what="to_pre", target=P[:: max(1, len(P) // 300)])
        yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], plan.pre, plan.pos, plan.R, oc, plan.q, v=0.02, lim=0.08, v_end=0.006, end_len=0.025,
                                              settle_tol=0.01, cap=40, what="down")}, "down")
        yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
        yield from ctx.run({arm: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
        ref = float(ctx.grip[arm])
        why = None
        if ref < MISS:
            why = "missed"
        else:
            def slipped(ref=ref):
                r = float(ctx.grip[arm])
                return "slipped" if r < MISS else None

            why = yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=0.025, lim=0.1, cap=50, what="lift")},
                                     "lift", until=slipped)
        if not why:
            p, _ = fk(ctx, arm)
            s = float(plan.g.info.get("s", 0.0))
            axis_pt = body.point(s) if not body.standing else np.array([plan.g.info.get("cx", plan.pos[0]), plan.g.info.get("cy", plan.pos[1]), plan.pos[2]])
            held = in_hand(arm, plan.R, plan.pos, body, s=s, width=plan.g.cw, centre_on=axis_pt, kind=plan.g.kind)
            ctx.note("holding", arm, round(float(ctx.grip[arm]), 3), "kind", plan.g.kind, "try", k + 1)
            return held, None
        ctx.note("grab:", why, round(float(ctx.grip[arm]), 3))
        p, R = fk(ctx, arm)
        yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.06]), R, 1.0, 0.015, cap=14, what="up")}, "up")
        return None, why


def corridor_top(bodies, a_xy, b_xy, halfw=0.10, exclude=()):
    """Highest top of the bodies on the table within `halfw` of the segment a-b (xy)."""
    a, b = np.asarray(a_xy, dtype=np.float64), np.asarray(b_xy, dtype=np.float64)
    d = b - a
    L2 = float(d @ d) + 1e-9
    top = TZ
    for o in bodies:
        if o in exclude or o.state != "table":
            continue
        t = float(np.clip((o.centre - a) @ d / L2, 0.0, 1.0))
        if np.linalg.norm(o.centre - (a + t * d)) < halfw + 0.5 * max(o.width, 0.0) + (0.5 * o.length if not o.standing else 0.0):
            top = max(top, o.top + (RL.top_margin(o) if o.standing and not o.measured else 0.0))  # unmeasured upright: the monocular top runs low
    return top


# How fast a hand that holds something moves (rad / step of the largest joint, its acceleration per step; m / step along a line).
# V2R carried everything at 0.13 rad / step with the default acceleration: in its official episodes 56 of 383 carries arrived over the
# opening with an empty hand (a neck pinch 36 %, a thing taken over from the other hand 25 %, an own pinch across 6 %, a level grasp
# around the body 0 of 53); the videos show the swing flinging the thing out of the fingers. A level grasp around the body holds best.
CARRY_FAST = (0.11, 0.012, 0.03)  # a level grasp around an upright body
CARRY_SOFT = (0.075, 0.006, 0.022)  # a pinch from above (the thing hangs from the fingertips)


def carry_speed(held):
    return CARRY_FAST if getattr(held, "kind", "") == "side" else CARRY_SOFT


def carry_line(ctx, arm, p1, R1, grip=0.0, v=0.03, what="carry"):
    """Straight Cartesian move (eased, rotation slerped) of a hand holding something; joint move if the IK cannot follow."""
    p0, R0 = fk(ctx, arm)
    m = Line(ctx.arms, arm, ctx.q[arm], p0, p1, R0, grip, v=v, R1=R1, lim=0.06, eased=True, cap=150, what=what)
    if not m.ok:
        q, ok = ctx.arms.solve(arm, tuple(p1), as_t(R1), ctx.q[arm], seeds=24, iters=60)
        ctx.note("carry: joint fallback", what, bool(ok))
        if not ok:
            return False
        m = JointMove(q, grip, v=0.06, tol=0.02, cap=120, what=what + "_joint")
    yield from ctx.run({arm: m}, what)
    return True


def low_point(ctx, arm, held: InHand):
    """Lowest point of the held thing now (from the hand's pose and the thing's points in the hand)."""
    p0, R0 = fk(ctx, arm)
    return float((p0 + held.rel @ (R0 @ as_np(held.R).T).T)[:, 2].min())


class OnLeave:
    """Wrap a motion: call fn() once, the first step the hand's TCP is past x_edge (side -1: x < x_edge, +1: x > x_edge) or at the end."""

    def __init__(self, motion, arms, arm, x_edge, side, fn):
        self.m, self.arms, self.arm, self.x_edge, self.side, self.fn = motion, arms, arm, x_edge, side, fn
        self.what = motion.what

    def step(self, q, grip):
        target, cmd, done = self.m.step(q, grip)
        if self.fn is not None:
            x = float(self.arms.fk(self.arm, q)[0][0])
            if done or (self.side < 0 and x < self.x_edge) or (self.side > 0 and x > self.x_edge):
                self.fn()
                self.fn = None
        return target, cmd, done

    @property
    def goal_q(self):
        return self.m.goal_q


def swept_clear(arms, arm, q0, q1, held: InHand, obst, n=12, above=0.02, margin=0.02):
    """Does a straight joint move q0 -> q1 keep the arm clear of the obstacle points and the held thing above the table and clear of them?"""
    q0, q1 = torch.as_tensor(q0, dtype=torch.float32), torch.as_tensor(q1, dtype=torch.float32)
    Q = q0 + (q1 - q0) * torch.linspace(0.0, 1.0, n + 1)[1:, None]
    if not bool(arms.clear(arm, Q, obstacles=obst if len(obst) else None, obstacle_margin=0.012).all()):
        return False
    p, Rs, _ = arms.fk_batch(arm, Q)
    Rg = as_np(held.R)
    O = torch.as_tensor(np.asarray(obst), dtype=torch.float32) if len(obst) else None
    for k in range(Q.shape[0]):
        P = p[k].numpy().astype(np.float64) + held.rel @ (Rs[k].numpy().astype(np.float64) @ Rg.T).T
        if P[:, 2].min() < TZ + above:
            return False
        if O is not None and float(torch.cdist(torch.as_tensor(P, dtype=torch.float32), O).min()) < margin:
            return False
    return True


def carry_to(ctx, W, arm, held: InHand, tcp, R, q_goal, what="carry", on_leave=None):
    """Move the hand holding `held` to the pose (tcp, R) (joints q_goal solve it): one straight line when nothing on the table stands
    in the way of what hangs from the hand; else up first (the thing's lowest point 4 cm over the highest thing in the corridor), across
    at that height as far as the arm reaches, then on to the goal. A joint move to q_goal when the IK cannot follow a line.
    A plain joint move (the big joints turn together) when it keeps the arm and the thing clear of everything; gently (carry_speed).
    on_leave: (x_edge, side, fn) called once when the hand has left the middle."""
    obst = obstacle_cloud(W.bodies, exclude=(held.body,))
    q_goal = torch.as_tensor(q_goal, dtype=torch.float32)
    vj, aj, vl = carry_speed(held)
    if swept_clear(ctx.arms, arm, ctx.q[arm], q_goal, held, obst):
        m = JointMove(q_goal, float(ctx.tg[arm]), v=vj, acc=aj, tol=0.015, cap=110, what=what + "_j")
        if on_leave is not None:
            m = OnLeave(m, ctx.arms, arm, *on_leave)
        yield from ctx.run({arm: m}, what + "_j")
        p, _ = fk(ctx, arm)
        if float(np.linalg.norm(p - tcp)) < 0.02:
            return True
    p0, R0 = fk(ctx, arm)
    low = low_point(ctx, arm, held)
    top = corridor_top(W.bodies, p0[:2], tcp[:2], exclude=(held.body,))
    need = top + 0.04 - low  # how much higher the thing must be than now to pass over what stands in the way
    if need > 0.005:
        up = p0 + np.array([0.0, 0.0, need])
        ok = yield from carry_line(ctx, arm, up, R0, v=vl, what=what + "_up")
        over = np.array([tcp[0], tcp[1], up[2]])
        q_over, ok_over = ctx.arms.solve(arm, tuple(over), as_t(R), q_goal, seeds=12, iters=50)
        if ok_over:
            yield from carry_line(ctx, arm, over, R, v=vl, what=what + "_over")
    ok = yield from carry_line(ctx, arm, tcp, R, v=vl, what=what)
    if on_leave is not None:
        on_leave[2]()
    if not ok:
        yield from ctx.run({arm: JointMove(q_goal, float(ctx.tg[arm]), v=0.06, acc=aj, tol=0.02, cap=120, what=what + "_joint")}, what + "_joint")
        p, _ = fk(ctx, arm)
        ok = float(np.linalg.norm(p - tcp)) < 0.02
    return ok


def drop_into(ctx, W, arm, held: InHand, on_leave=None):
    """Carry the held thing over the opening and let go: up to clear what stands on the way, across turning only about the vertical,
    down until its lowest point is just above the table edge, open. -> True if it was let go over the opening."""
    plan = yield from ctx.call(plan_drop, ctx.arms, arm, held, W.opening, ctx.q[arm].clone(), pool="cpu")
    if plan is None:
        ctx.note("drop: no pose over the opening", arm)
        return False
    W.flags["carrying"] = arm
    ok = yield from carry_to(ctx, W, arm, held, plan["tcp"], plan["R"], plan["q"], what="carry", on_leave=on_leave)
    if not ok:
        W.flags["carrying"] = None
        ctx.note("drop: could not get there", arm)
        return False
    lost = float(ctx.grip[arm]) < MISS  # the fingers have closed on nothing: it fell out on the way (where to is for a new look)
    yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="let_go")}, "let_go")
    W.flags["carrying"] = None
    if lost:
        ctx.note("carry: lost it on the way", arm)
        W.dirty = True
        return False
    W.drops += 1
    yield from ctx.steps(3)
    p, R = fk(ctx, arm)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.02, cap=12, what="rise")}, "rise")
    ctx.note("dropped", arm, np.round(plan["target"], 3).tolist(), "psi", plan["psi"])
    return True


# ---------------------------------------------------------------------------------------------------------------- handover


BELOW_DZ = 0.05  # least height between the pads of two level hands on one upright body (the upper hand's fingers are 1.2 cm thick)
GIVE_HEADS = (180.0, 160.0, 200.0, 140.0, 120.0, 220.0)  # headings a giving hand on the +x side points along (mirrored on the other side)


def upright_turn(R0, axis_xy, up_sign, hd):
    """The rotation that stands a lying body up in the hand that pinched it across from above: the body's axis (unit xy; its
    `up_sign` end goes on top) becomes vertical, the closing axis stays level, and the hand (rotation R0 at the grasp) ends pointing
    along heading hd. (What the benchmark's human demos do with a lying bottle before handing it over: the wrist turns until the
    bottle stands in a level hand.) -> Rt (applied to the thing and the hand as they were at the grasp) or None."""
    e = float(up_sign) * np.array([axis_xy[0], axis_xy[1], 0.0])
    u0 = np.asarray(R0[:, 1], dtype=np.float64)
    u0 = u0 - e * float(u0 @ e)
    n = float(np.linalg.norm(u0))
    if n < 0.5:  # the closing axis is not across the body
        return None
    u0 /= n
    F0 = np.stack((e, u0, np.cross(e, u0)), 1)
    z = np.array([0.0, 0.0, 1.0])
    d = np.array([math.cos(hd), math.sin(hd), 0.0])
    for sg in (1.0, -1.0):
        u1 = sg * np.array([-math.sin(hd), math.cos(hd), 0.0])
        Rt = np.stack((z, u1, np.cross(z, u1)), 1) @ F0.T
        if float((Rt @ R0[:, 0]) @ d) > 0.0:
            return Rt
    return None


def giver_turns(held: InHand, toward_giver):
    """How the giving hand may hold the thing out: rotations Rt of the thing and the hand from the way they were at the grasp, best
    first. An upright body in a level hand: turned about the vertical so that the hand points towards the other arm's side. A lying body
    pinched across from above: stood up in a level hand (upright_turn; the end the fingers are nearer to goes on top), then, as a
    fallback, kept lying and turned about the vertical (V1R / V2R). -> [(Rt, cost, tag)]."""
    b = held.body
    R0 = as_np(held.R)
    heads = [math.radians(h if toward_giver > 0 else 180.0 - h) for h in GIVE_HEADS]
    out = []
    if b.standing:
        if held.kind == "side":
            psi0 = math.atan2(R0[1, 0], R0[0, 0])
            for k, hd in enumerate(heads):
                out.append((rot_z(hd - psi0), 0.02 * k, "level"))
        else:
            for k, y in enumerate((0.0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6, 3.14)):
                out.append((rot_z(y), 0.02 * k, "hang"))
        return out
    side = 1.0 if held.s >= 0 else -1.0  # the end the fingers are nearer to
    up = float(b.neck) if getattr(b, "neck", 0) else side  # the end that goes on top: the neck where one end is clearly narrower
    for k, hd in enumerate(heads):
        Rt = upright_turn(R0, b.axis, up, hd)
        if Rt is not None:
            out.append((Rt, 0.02 * k, "stood"))
    e = np.array([b.axis[0], b.axis[1]]) * side
    base = math.atan2(0.0, toward_giver) - math.atan2(e[1], e[0])
    for k, d in enumerate((0.0, 0.35, -0.35, 0.7, -0.7, 1.0, -1.0)):
        out.append((rot_z(base + d), 3.0 + 0.02 * k, "lying"))
    return out


def receiver_grasps(held: InHand, Rt, tcp_g, R_g, toward_giver):
    """Where and how the receiving hand takes the thing the giver holds at TCP tcp_g, turned by Rt from the way it was grasped (R_g: the
    giver's hand rotation there).
    Upright body in the giver's level hand: a level hand around its lower part, at least BELOW_DZ under the giver's pads, coming from
    the side opposite the giver's hand first ("below": what the human demos do; how deep the body sits in the giver's fingers and how
    it swings about their closing axis are the uncertain directions, and for a hand coming from the opposite side both are along its
    own approach or along the body, where a level grasp has centimetres to spare); else a pinch on its neck from above, or a level hand
    higher up on a tall one (V2R).
    Lying body: a pinch across it on the other side of its middle from the giver's hand, leaning towards the giver (its wrist away).
    Upright body the giver pinched at the neck: a level pinch around its lower part, well under the giver's fingertips.
    -> [(TCP, R (np), approach (unit), info with 'cost')], best first."""
    b = held.body
    Rt = np.asarray(Rt, dtype=np.float64)
    R_g = as_np(R_g)
    out = []
    axis0 = np.array([0.0, 0.0, 1.0]) if b.standing else np.array([b.axis[0], b.axis[1], 0.0])
    ax = Rt @ axis0
    upright = abs(float(ax[2])) > 0.96
    if not b.standing and not upright:
        e = ax
        sg = held.s
        sgn = 1.0 if sg >= 0 else -1.0
        dir_g = sgn * e  # from the middle towards the giver's hand
        places = []
        for d in (0.05, 0.065, 0.04, 0.08, 0.035):
            sr = -sgn * d
            if abs(sr) > 0.5 * b.length - 0.018 or abs(sr - sg) < 0.075:  # (the two hands' bodies are checked apart later)
                continue
            places.append((sr, b.width_at(sr)))
        ok_w = [p for p in places if p[1] <= MAX_W]
        # a body wider than MAX_W everywhere on that side (8 cm): the open fingers still pass it with 4 mm a side, and here its pose is
        # known from the giver's hand, not from a look
        places = ok_w or [p for p in places if p[1] <= WIDE_W]
        for sr, w in places:
            p_world0 = b.point(sr) + (held.shift if held.shift is not None else 0.0)  # where that point sits in the giver's hand
            pos = tcp_g + Rt @ (p_world0 - held.tcp)
            pos[2] -= 0.006  # a little under the axis (V tips)
            ang = math.atan2(e[1], e[0]) + 0.5 * math.pi
            for t in (0.0, 20.0, 35.0, 50.0):
                for flip in (0.0, math.pi):
                    for sgn_t in (1.0, -1.0):
                        R = as_np(hand_rot(ang + flip, sgn_t * math.radians(t)))
                        a = R[:, 0]
                        if t > 0 and float(a[:2] @ dir_g[:2]) < 0.0:
                            continue
                        out.append((pos.copy(), R, a, {"kind": "across", "s": round(sr, 3), "tilt": t, "w": round(w, 3), "cost": 0.0}))
                    if t == 0.0:
                        break
        return out
    pts = tcp_g + held.rel @ Rt.T
    zb, top_h = float(pts[:, 2].min()), float(pts[:, 2].max())  # lowest and highest point at the handover
    h = top_h - zb
    mid = tcp_g + Rt @ held.c_rel
    if ax[2] < 0:
        ax = -ax

    def axis_at(z):
        return mid + ax * ((z - mid[2]) / ax[2])

    def width(t):  # the body's width `t` above its lowest point now
        if b.standing:
            return b.width_up(TZ + t)
        sg_up = 1.0 if float((Rt @ axis0)[2]) > 0 else -1.0
        return b.width_at(sg_up * (t - 0.5 * b.length))

    level_giver = abs(float(R_g[2, 0])) < 0.6
    if level_giver and (held.kind == "side" or not b.standing):
        # the giver holds the body in a level hand
        hd_g = math.atan2(R_g[1, 0], R_g[0, 0])
        # as near the body's middle (where its weight is) as the giver's hand leaves room for: a level hand low on a tall bottle
        # carries it top-heavy (held-out: one of ten received bottles turned over in the fingers and fell on the way)
        t_max = tcp_g[2] - BELOW_DZ - zb
        for frac in (0.42, 0.34, 0.26):
            t = min(max(0.045, frac * h), t_max)
            if t < 0.035:
                continue
            w = width(t)
            if w > SIDE_W:
                continue
            w = min(w, 0.086)
            pos = axis_at(zb + t)
            for flip in (False, True):  # the wrist camera on top first
                for dh in (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0, 100.0, -100.0):
                    hr = hd_g + math.pi + math.radians(dh)
                    for pitch in (0.0, 12.0):
                        R = as_np(side_rot(hr, math.radians(pitch), flip))
                        out.append((pos.copy(), R, R[:, 0], {"kind": "below", "z": round(t, 3), "dh": dh, "pitch": pitch, "w": round(w, 3),
                                                             "cost": abs(dh) / 100.0 + 0.002 * pitch + (0.6 if flip else 0.0)}))
            break
        if b.standing:
            # V2R: the receiver pinches its neck from above, or, on a tall one, holds it from the side higher up
            for d in (0.035, 0.028, 0.045):
                zn = top_h - d
                band = [p[1] for p in b.prof if abs((p[0] - TZ) - (zn - zb)) <= 0.013]
                w = max(band) if band else b.width
                if w > MAX_W or zn - tcp_g[2] < 0.05:
                    continue
                pos = np.array([mid[0], mid[1], zn])
                for k in range(6):
                    ang = k * math.pi / 6
                    for t in (0.0, 20.0, -20.0, 35.0, -35.0):
                        R = as_np(hand_rot(ang, math.radians(t)))
                        out.append((pos.copy(), R, R[:, 0], {"kind": "neck", "d": d, "tilt": t, "w": round(w, 3), "cost": 2.0 + 0.004 * abs(t)}))
                break
            for dz in (0.10, 0.12):
                zl = tcp_g[2] + dz
                if zl > top_h - 0.03:
                    continue
                w = width(zl - zb)
                if w > WIDE_W:
                    continue
                pos = np.array([mid[0], mid[1], zl])
                for hd in (30.0, 0.0, 60.0, -30.0, 90.0):
                    hr = math.radians(hd if toward_giver > 0 else 180.0 - hd)
                    for pitch in (0.0, 15.0):
                        for flip in (False, True):
                            R = as_np(side_rot(hr, math.radians(pitch), flip))
                            out.append((pos.copy(), R, R[:, 0], {"kind": "above", "z": round(zl - zb, 3), "head": hd, "pitch": pitch, "w": round(w, 3),
                                                                 "cost": 1.5 + 0.004 * abs(hd)}))
                break
        return out
    if not b.standing:
        return out
    giver_tips = tcp_g[2] - 0.02  # the giver's fingertips (top pinch) are about this low
    for frac in (0.35, 0.25, 0.45):
        zl = zb + max(0.045, frac * h)
        if zl > giver_tips - 0.045:
            zl = giver_tips - 0.045
        if zl < zb + 0.035:
            continue
        w = width(zl - zb)
        if w > WIDE_W and frac != 0.45:
            continue
        w = min(w, 0.086)  # a picked-up bottle is narrower than the open hand: the hull of a few views runs wide
        pos = np.array([mid[0], mid[1], zl])
        # from the receiver's own side first (its wrist away from the giver and from the camera stand behind the middle), then the front
        for k, hd in enumerate((30.0, 0.0, 60.0, -30.0, 90.0, 120.0)):
            hr = math.radians(hd if toward_giver > 0 else 180.0 - hd)
            for pitch in (0.0, 15.0, 30.0):
                for flip in (False, True):
                    R = as_np(side_rot(hr, math.radians(pitch), flip))
                    out.append((pos.copy(), R, R[:, 0], {"kind": "around", "z": round(zl - zb, 3), "head": hd, "pitch": pitch, "w": round(w, 3),
                                                         "cost": 0.05 * k + 0.002 * pitch}))
        break
    return out


def plan_handover(arms, g, r, held: InHand, q_g, q_r, bodies_top, opening, pre_d=0.08, max_giver=110, table_pts=None):
    """Where and how the giving arm `g` holds the thing so that the receiving arm `r` can take it and then reach the opening.
    Spots in the middle of the table (both arms reach), the thing's lowest point above what stands near the spot; the ways the giver may
    hold it out there (giver_turns) x the ways the receiver may take it (receiver_grasps), the cheapest pair at the first spot that
    has one. Every pose has IK; the two arms' bodies stay apart at the receiver's pre-grasp and grasp; the receiver's hand body (not
    its fingers) stays off the thing; the receiver can then hold it over the opening.
    bodies_top(xy, radius) -> highest top on the table near xy. -> dict, or {"fail": counts of what ruled the candidates out}."""
    b = held.body
    toward_giver = 1.0 if calib.ARM_BASE_POS[g][0] > calib.ARM_BASE_POS[r][0] else -1.0  # +x when the giver is the right arm
    R0 = as_np(held.R)
    turns = []
    for Rt, tcost, tag in giver_turns(held, toward_giver):
        rel = held.rel @ Rt.T
        turns.append((Rt, tcost, tag, rel, Rt @ held.c_rel, 0.5 * float(np.ptp(rel[:, :2], axis=0).max()) + 0.06))
    reach0 = min(t[5] for t in turns)
    spots = []
    for x in (0.0, -0.05, 0.05, -0.10, 0.10, 0.15, 0.20):
        for y in (-0.16, -0.21, -0.11, -0.26, -0.06):
            z0 = max(TZ + 0.07, bodies_top((x, y), reach0) + 0.04)
            spots.append((round(z0, 2), math.hypot(x + 0.02, y + 0.17), x, y))
    spots.sort()
    n_g = 0
    why = {"giver_ik": 0, "no_opts": 0, "recv_ik": 0, "clash_grasp": 0, "clash_pre": 0, "body": 0, "drop": 0}
    for _, _, hx, hy in spots:
        for lift in (0.0, 0.06):
            best = None
            for Rt, tcost, tag, rel, c, reach in turns:
                if best is not None and best[0] <= tcost + 0.3:  # nothing this turn offers can be much better
                    continue
                z_need = max(TZ + 0.07, bodies_top((hx, hy), reach) + 0.04)
                if z_need > TZ + 0.30:  # over something tall: the arms do not reach that high in the middle
                    continue
                zb = z_need + lift
                tcp_g = np.array([hx - c[0], hy - c[1], zb - rel[:, 2].min()])
                R_g = Rt @ R0
                n_g += 1
                if n_g > max_giver * 3:
                    return {"fail": why}
                q_gh, ok = arms.solve(g, tuple(tcp_g), as_t(R_g), q_g, seeds=12, iters=50)
                if not ok or not bool(arms.clear(g, q_gh[None])[0]):  # (reachable, and clear of the table and the head camera's stand)
                    why["giver_ik"] += 1
                    continue
                if table_pts is not None and len(table_pts) and not bool(arms.clear(g, q_gh[None], obstacles=table_pts, obstacle_margin=0.02, static=False)[0]):
                    why["giver_table"] = why.get("giver_table", 0) + 1
                    continue
                pts = tcp_g + rel
                opts = receiver_grasps(held, Rt, tcp_g, R_g, toward_giver)
                if not opts:
                    why["no_opts"] += 1
                    continue
                opts.sort(key=lambda o: o[3].get("cost", 0.0))
                poses = []
                for pos, R, a, info in opts:
                    poses += [(pos, as_t(R)), (pos - pre_d * a, as_t(R))]
                sol = arms.solve_many(r, poses, q_r)
                for k, (pos, R, a, info) in enumerate(opts):
                    cost = tcost + float(info.get("cost", 0.0))
                    if best is not None and cost >= best[0]:
                        break
                    (q_rg, okg), (q_rp, okp) = sol[2 * k], sol[2 * k + 1]
                    if not (okg and okp) or float((q_rg - q_rp).abs().max()) > 1.2 or not bool(arms.clear(r, torch.stack((q_rg, q_rp))).all()):
                        why["recv_ik"] += 1
                        continue
                    qa, qb = (q_rg, q_gh) if r == 0 else (q_gh, q_rg)
                    if not hand_clear(arms, qa, qb)[0]:
                        why["clash_grasp"] += 1
                        continue
                    if table_pts is not None and len(table_pts) and not bool(arms.clear(r, torch.stack((q_rg, q_rp)), obstacles=table_pts, obstacle_margin=0.02,
                                                                                    static=False).all()):
                        why["recv_table"] = why.get("recv_table", 0) + 1
                        continue
                    qa, qb = (q_rp, q_gh) if r == 0 else (q_gh, q_rp)
                    if not hand_clear(arms, qa, qb)[0]:
                        why["clash_pre"] += 1
                        continue
                    if not body_clear_of(arms, r, q_rg, pts):
                        why["body"] += 1
                        continue
                    dense = (tcp_g + held.dense @ Rt.T) - pos if held.dense is not None else None
                    rk = "side" if info["kind"] in ("below", "above", "around") else info["kind"]
                    held_r = InHand(r, R, pos.copy(), pts - pos, (tcp_g + c) - pos, b, b.standing, float(info.get("s", 0.0)), float(info.get("w", b.width)), dense,
                                    None, rk)
                    drop = plan_drop(arms, r, held_r, opening, q_rg)
                    if drop is None:
                        why["drop"] += 1
                        continue
                    best = (cost, {"spot": (hx, hy), "zb": zb, "turn": tag, "Rt": Rt, "tcp_g": tcp_g, "R_g": R_g, "q_g": q_gh, "pos_r": pos, "R_r": R, "a_r": a,
                                   "pre_r": pos - pre_d * a, "q_r": q_rg, "q_rpre": q_rp, "pts": pts, "held_r": held_r, "info": dict(info, turn=tag),
                                   "drop": drop, "why": why})
                    break
            if best is not None:
                return best[1]
    return {"fail": why}


def give(ctx, W, g, held: InHand, plan):
    """The giving hand: carry the thing to the handover pose (up over what stands on the table, across), say it is there, wait until the
    other hand has closed on it, open, back off. -> True when the other hand took it."""
    W.ho = {"state": "planned", "plan": plan, "giver": g, "t": ctx.t}  # the receiver may come to its pre-grasp meanwhile
    ok = yield from carry_to(ctx, W, g, held, plan["tcp_g"], plan["R_g"], plan["q_g"], what="give_carry")
    if not ok:
        W.ho["state"] = "abort"
        return False
    yield from refit_held(ctx, W, g, held, plan)
    W.ho.update(state="ready", t=ctx.t)
    if ctx.shell.hook:  # development record only (the true pose of the nearest thing beside the plan's); never changes behaviour
        ctx.shell.hook("pose", ctx, {"c": (plan["tcp_g"] + plan["held_r"].c_rel + plan["pos_r"] - plan["tcp_g"])[:2]})
    ctx.note("handover ready", g, plan["spot"], round(plan["zb"] - TZ, 3), plan["info"])
    yield from wait_for(ctx, lambda: W.ho.get("state") in ("taken", "abort"), 300)
    if W.ho.get("state") != "taken":
        ctx.note("handover not taken", W.ho.get("state"), round(float(ctx.grip[g]), 3))
        return False
    yield from ctx.run({g: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="give_open")}, "give_open")
    yield from ctx.steps(2)
    p, R = fk(ctx, g)
    a = R[:, 0]
    back = p - 0.07 * a + np.array([0.0, 0.0, 0.03])
    m = Line(ctx.arms, g, ctx.q[g], p, back, R, 1.0, v=0.025, lim=0.1, cap=20, what="give_back")
    yield from ctx.run({g: m if m.ok else JointMove(ctx.q[g], 1.0, cap=2)}, "give_back")
    W.ho["state"] = "released"
    return True


REFIT = True  # correct the receiver's grasp by how the thing has turned in the giver's fingers (head-camera fit)
RELOOK = True  # before closing on a lying thing held out in the air, the receiver looks at it with its own wrist camera


def relook_job(cam, rgb, prompts, self_m, pos, e_exp, z_axis, max_off=0.035, max_yaw_deg=25.0):
    """Where is the axis of a lying round body under the receiving hand? Its SAM 3 mask in the receiver's wrist image, projected on
    the horizontal plane at the axis height (for a round body seen from above at any slant the two silhouette edges project
    symmetrically about the axis there), its principal line. -> ((lateral correction xy, yaw correction rad) or None, info)."""
    from .. import seg as SG

    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.2, 300)
    best = None
    for text in prompts:
        sc, ms = res[text]
        for s_, mm in zip(sc, ms):
            if self_m is not None:
                mm = mm & ~self_m
            if mm.sum() < 300:
                continue
            P = cam.mask_points_on_plane(mm, z_axis)
            P = P[np.isfinite(P[:, 0])]
            if len(P) < 50:
                continue
            d = float(np.linalg.norm(np.median(P[:, :2], 0) - pos[:2]))
            if best is None or d < best[0]:
                best = (d, P[:, :2], float(s_))
    if best is None or best[0] > 0.15:
        return None, {"found": best is not None}
    d0, P, s_ = best
    mc = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - mc).T))
    e = V[:, int(np.argmax(w))]
    e2 = np.asarray(e_exp[:2], dtype=np.float64) / max(1e-9, float(np.linalg.norm(e_exp[:2])))
    if float(e @ e2) < 0:
        e = -e
    yaw = math.atan2(e2[0] * e[1] - e2[1] * e[0], float(e2 @ e))
    perp = np.array([-e[1], e[0]])
    off = float((mc - pos[:2]) @ perp)
    info = {"found": True, "sam": round(s_, 3), "off_mm": round(1000 * off, 1), "yaw_deg": round(math.degrees(yaw), 1), "n": int(len(P)),
            "elong": round(float(math.sqrt(max(float(w.max()), 1e-12) / max(float(w.min()), 1e-12))), 1)}
    if abs(off) > max_off or abs(yaw) > math.radians(max_yaw_deg) or info["elong"] < 1.5:
        return None, info
    return (off * perp, yaw), info


def relook_lying(ctx, W, r, plan):
    """The receiver, at its pre-grasp above a lying thing held out in the air, looks at it with its wrist camera and moves its planned
    grasp onto the axis it sees (the thing's pose in the giver's fingers is the least certain part of the plan)."""
    if not RELOOK or plan["info"].get("kind") != "across":
        return
    yield from ctx.steps(1)
    cam = ctx.wrist_cam(r)
    rgb = ctx.rgb(S.WR[r]).copy()
    Rr = as_np(plan["R_r"])
    u = Rr[:, 1]
    e_exp = np.cross(np.array([0.0, 0.0, 1.0]), u)  # the body axis is level and across the closing axis
    got, info = yield from ctx.call(relook_job, cam, rgb, list(W.prompts), S.wrist_self_mask(ctx, r), plan["pos_r"], e_exp, plan["pos_r"][2] + 0.006)
    ctx.note("receive: close look", info)
    if got is None:
        return
    dxy, yaw = got
    Rz = rot_z(yaw)
    pos = plan["pos_r"] + np.array([dxy[0], dxy[1], 0.0])
    R2 = Rz @ Rr
    pre = pos - 0.08 * R2[:, 0]
    (q_g, okg), (q_p, okp) = ctx.arms.solve_many(r, [(pos, as_t(R2)), (pre, as_t(R2))], ctx.q[r])
    if not (okg and okp) or float((q_g - q_p).abs().max()) > 1.2:
        ctx.note("receive: corrected grasp out of reach")
        return
    hr = plan["held_r"]
    # the thing as seen: its points move with the correction (turned about the new grasp point)
    plan["held_r"] = InHand(hr.arm, R2, pos.copy(), hr.rel @ Rz.T, Rz @ hr.c_rel, hr.body, hr.standing, hr.s, hr.width,
                            None if hr.dense is None else hr.dense @ Rz.T, hr.shift, hr.kind)
    plan.update(pos_r=pos, R_r=R2, a_r=R2[:, 0], pre_r=pre, q_r=q_g, q_rpre=q_p, relooked=True)
    yield from ctx.run({r: JointMove(q_p, 1.0, v=0.13, tol=0.012, cap=30, what="recv_adjust")}, "recv_adjust")



def hold_fit_job(cam, rgb, prompts, P, point, approach, closing, robot, yaws=(-24.0, 24.0, 6.0), pitches=(-24.0, 24.0, 6.0), slides=(-0.02, 0.03, 0.01),
                 max_points=2500):
    """How does a held thing hang in a two-finger hand now? Like handover.swing_job (yaw about the approach axis, pitch about the closing
    axis, both through the TCP), plus a slide along the approach axis (a round body held from above settles down between the fingers
    until their V-shaped tips carry it: held-out, lying bottles hung 0-3 cm lower than where they were grasped). Grid search of the
    projection of the thing's points P against its SAM 3 mask in `cam`'s image (robot pixels left out), then a finer one around the best.
    -> (yaw, pitch, slide, iou there, iou at (0, 0, 0), info)."""
    from .. import handover as HO, seg as SG

    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts) + ["object"], 0.1, 30)
    P = np.asarray(P, dtype=np.float64)
    if len(P) > max_points:
        P = P[np.random.default_rng(0).choice(len(P), max_points, replace=False)]
    H, Wd = rgb.shape[:2]
    free = ~robot if robot is not None else np.ones((H, Wd), bool)
    ker = np.ones((7, 7), np.uint8)
    a = np.asarray(approach, dtype=np.float64)

    def raster(y, p, s):
        X = HO.in_hand_motion(P, point, approach, closing, y, p) + s * a
        u, v, d = cam.project(X)
        ok = (d > 0.02) & (u >= 0) & (u < Wd) & (v >= 0) & (v < H)
        r = np.zeros((H, Wd), np.uint8)
        r[v[ok].astype(int), u[ok].astype(int)] = 1
        return cv2.morphologyEx(r, cv2.MORPH_CLOSE, ker).astype(bool) & free

    rng = lambda t: np.arange(t[0], t[1] + 1e-9, t[2])  # noqa: E731
    grid = [(math.radians(y), math.radians(p), s) for y in rng(yaws) for p in rng(pitches) for s in rng(slides)]
    region = np.zeros((H, Wd), bool)
    for y, p, s in grid[:: max(1, len(grid) // 60)]:
        region |= raster(y, p, s)
    region = cv2.dilate(region.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    own = []
    for text in prompts:
        sc, ms = res[text]
        for s_, mm in zip(sc, ms):
            n = int(mm.sum())
            if 60 <= n <= 60000 and float(s_) >= 0.3 and float((mm & region).sum()) / n >= 0.5:
                own.append((float(s_), mm))
    if not own:
        return 0.0, 0.0, 0.0, None, None, {"found": False}
    top_s = max(o[0] for o in own)
    m = np.zeros((H, Wd), bool)
    for s_, mm in own:
        if s_ >= 0.6 * top_s:
            m |= mm
    m &= free

    def iou(r):
        return float((m & r).sum()) / max(1.0, float((m | r).sum()))

    best = max(((iou(raster(*g)), g) for g in grid), key=lambda t: t[0])
    top, (y0, p0, s0) = best
    for dy in np.radians((-3.0, 0.0, 3.0)):
        for dp in np.radians((-3.0, 0.0, 3.0)):
            for ds in (-0.005, 0.0, 0.005):
                sc_ = iou(raster(y0 + dy, p0 + dp, s0 + ds))
                if sc_ > top:
                    top, best_g = sc_, (y0 + dy, p0 + dp, s0 + ds)
    if top > best[0]:
        y0, p0, s0 = best_g
    return float(y0), float(p0), float(s0), float(top), iou(raster(0.0, 0.0, 0.0)), {"found": True, "area": int(m.sum())}


def refit_held(ctx, W, g, held: InHand, plan):
    """At the handover pose: how does the thing hang in the giver's fingers now (hold_fit_job on the head image)? A clear fit moves the
    receiver's planned grasp (and the thing's points, for what comes after) the same way."""
    from .. import handover as HO
    from ..cameras import robot_mask

    if not REFIT or plan["info"].get("kind") in ("below", "neck", "above"):
        return  # (an upright body in a level hand hangs true by its weight; the receiver comes from the side that forgives the rest)
    pg, Rn = fk(ctx, g)
    P = pg + (held.dense if held.dense is not None else held.rel) @ (Rn @ as_np(held.R).T).T
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q, grow=1.0)
    yaw, pitch, slide, iou, iou0, info = yield from ctx.call(hold_fit_job, ctx.head, rgb, list(W.prompts), P, pg, Rn[:, 0], Rn[:, 1], rm)
    moved = iou is not None and iou > max(0.45, iou0 + 0.05) and (abs(yaw) > math.radians(3.0) or abs(pitch) > math.radians(3.0) or abs(slide) > 0.004)
    ctx.note("in hand", {"yaw": round(math.degrees(yaw), 1), "pitch": round(math.degrees(pitch), 1), "slide": round(slide, 3),
                         "iou": None if iou is None else round(iou, 3), "iou0": None if iou0 is None else round(iou0, 3), "moved": bool(moved), **info})
    if not moved:
        return
    a_ax, u_ax = Rn[:, 0], Rn[:, 1]
    turn = lambda X: HO.in_hand_motion(np.atleast_2d(X), pg, a_ax, u_ax, yaw, pitch) + slide * a_ax  # noqa: E731
    pos = turn(plan["pos_r"])[0]
    Rr = as_np(plan["R_r"])
    Rr2 = np.stack([turn(plan["pos_r"] + Rr[:, k])[0] - pos for k in range(3)], 1)  # the hand's axes turned like the thing
    U, _, Vt = np.linalg.svd(Rr2)
    Rr2 = U @ Vt
    pre = pos - 0.08 * Rr2[:, 0]
    (q_rg, okg), (q_rp, okp) = ctx.arms.solve_many(1 - g, [(pos, as_t(Rr2)), (pre, as_t(Rr2))], plan["q_rpre"])
    if not (okg and okp):
        ctx.note("in hand: corrected grasp out of reach, keeping the plan")
        return
    pts = turn(plan["pts"])
    hr = plan["held_r"]
    dense = turn(hr.tcp + hr.dense) - pos if hr.dense is not None else None
    held_r = InHand(hr.arm, Rr2, pos.copy(), pts - pos, turn(hr.tcp + hr.c_rel)[0] - pos, hr.body, hr.standing, hr.s, hr.width, dense, hr.shift, hr.kind)
    plan.update(pos_r=pos, R_r=Rr2, a_r=Rr2[:, 0], pre_r=pre, q_r=q_rg, q_rpre=q_rp, pts=pts, held_r=held_r, refit=True)


def wait_for(ctx, pred, cap):
    for _ in range(cap):
        if pred():
            return True
        yield
    return bool(pred())


def receive(ctx, W, r):
    """The receiving hand: to the pre-grasp (clear of the giving arm and the thing), in, close; tell the giver; wait until it has let go.
    -> InHand or None."""
    plan = W.ho["plan"]
    g = W.ho["giver"]
    arms = ctx.arms
    Pg, _ = arms.body(g, ctx.q[g])
    obst = np.concatenate((Pg[0].numpy().astype(np.float64), plan["pts"]))
    q_pre, ok = arms.solve(r, tuple(plan["pre_r"]), as_t(plan["R_r"]), plan["q_rpre"], seeds=8, iters=40)
    if not ok:
        q_pre = plan["q_rpre"]
    # first to a point further back along the approach (a straight joint move to the pre-grasp itself swings the hand in from the
    # side, through where the thing and the giver's hand are: the route check then sent it the long way over, 55 steps), then in
    stage = np.asarray(plan["pre_r"]) - 0.10 * np.asarray(plan["a_r"])
    q_st, ok_st = arms.solve(r, tuple(stage), as_t(plan["R_r"]), q_pre, seeds=8, iters=40)
    if ok_st and float((q_st - q_pre).abs().max()) < 1.0 and bool(arms.clear(r, q_st[None], obstacles=obst, obstacle_margin=0.012)[0]):
        yield from transit(ctx, r, q_st, 1.0, obst, what="recv_stage")
        yield from ctx.run({r: JointMove(q_pre, 1.0, v=0.10, tol=0.015, cap=30, what="recv_pre")}, "recv_pre")
    else:
        yield from transit(ctx, r, q_pre, 1.0, obst, what="recv_pre")
    yield from wait_for(ctx, lambda: W.ho.get("state") in ("ready", "abort", "idle"), 300)  # the giver may still be on its way
    if W.ho.get("state") != "ready":
        ctx.note("receive: the giver gave up", W.ho.get("state"))
        return None
    plan = W.ho["plan"]
    if plan.get("refit"):  # the thing hangs differently than planned: the corrected pre-grasp first
        yield from ctx.run({r: JointMove(plan["q_rpre"], 1.0, v=0.13, tol=0.015, cap=40, what="recv_repre")}, "recv_repre")
    yield from relook_lying(ctx, W, r, plan)
    level = plan["info"].get("kind") in ("below", "above", "around")
    for k in range(2):
        # second try: a lying thing hangs lower than thought; an upright one sits further along the hand's approach
        pos = plan["pos_r"] + ((0.012 * np.asarray(plan["a_r"]) if level else np.array([0.0, 0.0, -0.008])) if k else 0.0)
        m = line_or_move(arms, r, ctx.q[r], plan["pre_r"], pos, as_t(plan["R_r"]), 1.0, plan["q_r"], v=0.02, lim=0.08, v_end=0.008, end_len=0.02,
                         settle_tol=0.01, cap=40, what="recv_in")
        yield from ctx.run({r: m}, "recv_in")
        yield from ctx.run({r: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="recv_close")}, "recv_close")
        yield from ctx.run({r: Hold(None, 0.0, n=3, what="recv_squeeze")}, "recv_squeeze")
        if float(ctx.grip[r]) >= MISS:
            break
        ctx.note("receive: missed", round(float(ctx.grip[r]), 3))
        yield from ctx.run({r: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="recv_open")}, "recv_open")
        p, R = fk(ctx, r)
        yield from ctx.run({r: Line(arms, r, ctx.q[r], p, plan["pre_r"], R, 1.0, 0.015, cap=16, what="recv_back")}, "recv_back")
    else:
        W.ho["state"] = "abort"
        return None
    W.ho["state"] = "taken"
    yield from wait_for(ctx, lambda: W.ho.get("state") == "released", 40)
    if float(ctx.grip[r]) < MISS:
        ctx.note("receive: lost it when the giver let go", round(float(ctx.grip[r]), 3))
        return None
    ctx.note("received", r, round(float(ctx.grip[r]), 3))
    return plan["held_r"]
