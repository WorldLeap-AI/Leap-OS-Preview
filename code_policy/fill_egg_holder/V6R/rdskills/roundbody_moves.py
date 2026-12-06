"""Moves for round bodies that keep clear of what stands on the table, and the hand-to-hand handover of one in the air.

  transit(ctx, arm, q_goal, grip, obst)        a joint move kept clear of the table, the camera stand and obstacle points: straight if that
                                               is clear, else over a high route
  inspect_side, plan_pinch, grab               a low look from the side for tall upright bodies; grasp.plan_pick with a filter on the
                                               hand's lean and an obstacle check at the grasp; the pinch itself -> (InHand, plan)
  swept_clear, carry_to, carry_line, drop_into   carrying a held body by joint interpolation only if the swept volume is clear, else up
                                               and over; letting it go over an opening
  plan_handover(arms, g, r, held, q_g, q_r, bodies_top, opening)   where the giver holds the body so that the receiver can take it and
                                               then reach the opening, with the receiver's grasp (receiver_grasps) on the free part. -> dict (key 'fail' if nothing works)
  give(ctx, W, g, held, plan), receive(ctx, W, r)   one sub-script per arm (ctx.parallel); they meet through the shared dict W
  hold_fit_job, refit_held                     how the body hangs in the giver's fingers at the handover pose (handover.swing_job plus a
                                               slide along the approach axis), and the receiver's grasp moved the same way
Shapes and poses: roundbody.py. Short names next to the other small-thing handover: handover_small.py.

Merged 2026-11-11 from acct2-put_bottles_into_dustbin's `_put_bottles_into_dustbin_moves.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: frozen V1R, held-out s100 layouts 0-9: 5/9
episodes; handover 10 of 16; the high-route transit and the swept-volume carry in the same runs.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from . import calib, grasp as G, objects as O, skills as S
from .hull import View
from .kin import hand_rot, side_rot
from .motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move
from .roundbody import (HALF_OPEN, MAX_W, TZ, InHand, as_np, as_t, body_clear_of, hand_clear, in_hand, plan_drop,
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
                    for z in np.linspace(b.top, b.top + 0.07, 4)]
            pts.append(np.asarray(ring))
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(P) > max_pts:
        P = P[np.random.default_rng(0).choice(len(P), max_pts, replace=False)]
    return P


def _clear(arms, arm, q0, q1, obst, target=None, n=10, upto=0.8):
    """The straight joint move q0 -> q1 keeps clear of `obst` all the way and of `target` (the thing about to be grasped) up to `upto`
    of the way (the hand ends next to it)."""
    if not arms.path_clear(arm, q0, q1, n=n, obstacles=obst if len(obst) else None, obstacle_margin=0.012):
        return False
    if target is None or not len(target):
        return True
    q0, q1 = torch.as_tensor(q0, dtype=torch.float32), torch.as_tensor(q1, dtype=torch.float32)
    f = torch.linspace(0.0, upto, n + 1)[1:, None]
    return bool(arms.clear(arm, q0 + (q1 - q0) * f, obstacles=target, obstacle_margin=0.01, static=False).all())


def transit(ctx, arm, q_goal, grip, obst, v=0.13, what="transit", high=HIGH_Z, target=None):
    """Joint move to q_goal, keeping the arm (with its open hand) clear of the table, the camera stand and the `obst` points (and of
    the `target` points except at the very end): straight in joint space if that is clear; else through the observation pose (hand up
    and back) if both legs are clear; else over: straight up to `high`, a joint move to the goal pose raised to that height, straight down."""
    arms = ctx.arms
    q0 = ctx.q[arm].clone()
    if _clear(arms, arm, q0, q_goal, obst, target):
        yield from ctx.run({arm: JointMove(q_goal, grip, v=v, tol=0.02, cap=90, what=what)}, what)
        return True
    qw = ctx.shell.q_wide[arm]
    allp = np.concatenate((obst, target)) if target is not None and len(target) and len(obst) else (target if target is not None and len(target) else obst)
    if _clear(arms, arm, q0, qw, allp) and _clear(arms, arm, qw, q_goal, obst, target):
        ctx.note("route via the observation pose", what)
        yield from ctx.run({arm: JointMove(qw, grip, v=v, tol=0.06, cap=60, what=what + "_via")}, what + "_via")
        yield from ctx.run({arm: JointMove(q_goal, grip, v=v, tol=0.02, cap=90, what=what)}, what)
        return True
    p0, R0 = fk(ctx, arm)
    pg, Rg = ctx.arms.fk(arm, q_goal)
    pg, Rg = pg.numpy().astype(np.float64), Rg.numpy().astype(np.float64)
    zh = max(high, p0[2], pg[2])
    up = np.array([p0[0], p0[1], zh])
    over = np.array([pg[0], pg[1], zh])
    ctx.note("high route", what, np.round(p0, 3).tolist(), np.round(pg, 3).tolist())
    m = Line(arms, arm, q0, p0, up, R0, grip, v=0.03, lim=0.1, cap=40, what=what + "_up")
    yield from ctx.run({arm: m}, what + "_up")
    qo, ok = arms.solve(arm, tuple(over), torch.as_tensor(Rg, dtype=torch.float32), q_goal, seeds=16, iters=50)
    if ok:
        yield from ctx.run({arm: JointMove(qo, grip, v=v, tol=0.03, cap=90, what=what + "_over")}, what + "_over")
        m = Line(arms, arm, ctx.q[arm], over, pg, Rg, grip, v=0.03, lim=0.1, cap=40, what=what + "_down")
        if m.ok:
            yield from ctx.run({arm: m}, what + "_down")
    yield from ctx.run({arm: JointMove(q_goal, grip, v=0.08, tol=0.02, cap=60, what=what)}, what)
    return True


SIDE_AZIMS = (70.0, 55.0, -55.0, 85.0, -70.0, 40.0, -40.0, 25.0)


def inspect_side(ctx, found, prompts, arm, azims=SIDE_AZIMS, res=0.0025, v=0.13):
    """skills.inspect with one low look taken from the side (azimuth 40-85 deg off the robot's side) instead of from the front: the head
    camera and a front low look see a tall upright body from nearly the same direction, and their hull runs 3-5 cm long along it
    (held-out: 24 cm bottles 30-47 mm off); a look from the side crosses it. The look is low enough (<= 38 deg) to bound the top.
    Falls back to skills.inspect's own low look. -> Estimate or None."""
    head = ctx.head
    coarse, h_mono = S.coarse_of(ctx, found.mask)
    if not coarse.ok:
        return None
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
        est = yield from S.inspect(ctx, found, prompts, looks=("low",), arm=arm, only_arm=True)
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
        est = yield from S.inspect(ctx, found, prompts, looks=("low",), arm=arm, only_arm=True)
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
               tilt_cost=0.002, clutter_w=0.15, n_cands=10):
    """grasp.plan_pick for one arm, with a filter on the hand's lean: lean_ok(g, approach) -> bool (e.g. a hand that will meet the other
    hand in the air must lean away from it). Same checks: IK of grasp / pre-grasp / lift on one branch, the arm clear of the obstacle
    points at the pre-grasp, open fingers on other things charged. lean_ok(g, R): R the hand rotation (columns: approach, closing axis,
    wrist-camera side). -> grasp.PickPlan or None."""
    cands = [g for g in cands if not G.similar(g, used)]
    for g in cands:
        g.info["clutter"] = G.clutter(g, cam, other_mask) if cam is not None else 0.0
    cands = sorted(cands, key=lambda g: g.cost + clutter_w * g.info["clutter"])[:n_cands]
    options = []
    for g in cands:
        combos, poses = [], []
        for tilt in (g.tilts or G.TILTS):
            for flip in (0.0, math.pi):
                R = hand_rot(g.ang + flip, tilt)
                a = R[:, 0].numpy().astype(np.float64)
                if lean_ok is not None and not lean_ok(g, R.numpy().astype(np.float64)):
                    continue
                pos = g.pos.copy()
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
                                                                  and bool(arms.clear(arm, q[None], table_margin=-0.05, obstacles=obstacles, obstacle_margin=0.008)[0])):
                continue
            move = float((qp - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
            total = g.cost + clutter_w * g.info["clutter"] + tilt_cost * abs(math.degrees(tilt)) + 0.005 * move
            options.append((total, G.PickPlan(arm, g, R, pos, pre, up, q, qp, ql, tilt, total)))
    if not options:
        return None
    return min(options, key=lambda o: o[0])[1]


def grab(ctx, arm, body, cands, obst, other_mask=None, lift=0.10, tries=2, lean_ok=None):
    """Pinch the body with one of the candidates (plan_pinch picks a reachable one), lift straight up by `lift`.
    The gripper reading after closing says whether something is between the fingers. -> (InHand, plan) or (None, None)."""
    arms = ctx.arms
    used = []
    for k in range(tries):
        plan = yield from ctx.call(plan_pinch, arms, arm, cands, ctx.q.clone(), tuple(used), lift=lift, cam=ctx.head, other_mask=other_mask,
                                   obstacles=obst if len(obst) else None, lean_ok=lean_ok, pool="cpu")
        if plan is None:
            ctx.note("grab: no reachable pinch", arm, len(cands))
            return None, None
        used.append((plan.g.pos, plan.g.ang))
        ctx.note("grab plan", plan.info, plan.g.info)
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

            why = yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=0.018, lim=0.08, cap=50, what="lift")},
                                     "lift", until=slipped)
        if not why:
            p, _ = fk(ctx, arm)
            s = float(plan.g.info.get("s", 0.0))
            axis_pt = body.point(s) if not body.standing else np.array([plan.g.info.get("cx", plan.pos[0]), plan.g.info.get("cy", plan.pos[1]), plan.pos[2]])
            held = in_hand(arm, plan.R, plan.pos, body, s=s, width=plan.g.cw, centre_on=axis_pt)
            ctx.note("holding", arm, round(float(ctx.grip[arm]), 3), "kind", plan.g.kind, "try", k + 1)
            return held, plan
        ctx.note("grab:", why, round(float(ctx.grip[arm]), 3))
        p, R = fk(ctx, arm)
        yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.06]), R, 1.0, 0.015, cap=14, what="up")}, "up")
        if why == "slipped":
            return None, None  # it fell: where it lies now is for a new look
    return None, None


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
            top = max(top, o.top + (0.07 if o.standing and not o.measured else 0.0))  # unmeasured upright: the monocular top runs low
    return top


def carry_line(ctx, arm, p1, R1, grip=0.0, v=0.022, what="carry"):
    """Straight Cartesian move (eased, rotation slerped) of a hand holding something; joint move if the IK cannot follow."""
    p0, R0 = fk(ctx, arm)
    m = Line(ctx.arms, arm, ctx.q[arm], p0, p1, R0, grip, v=v, R1=R1, lim=0.08, eased=True, cap=150, what=what)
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
    A plain joint move (faster: the big joints turn together) when it keeps the arm and the thing clear of everything.
    on_leave: (x_edge, side, fn) called once when the hand has left the middle."""
    obst = obstacle_cloud(W.bodies, exclude=(held.body,))
    q_goal = torch.as_tensor(q_goal, dtype=torch.float32)
    if swept_clear(ctx.arms, arm, ctx.q[arm], q_goal, held, obst):
        m = JointMove(q_goal, float(ctx.tg[arm]), v=0.10, tol=0.015, cap=90, what=what + "_j")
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
        ok = yield from carry_line(ctx, arm, up, R0, what=what + "_up")
        over = np.array([tcp[0], tcp[1], up[2]])
        q_over, ok_over = ctx.arms.solve(arm, tuple(over), as_t(R), q_goal, seeds=12, iters=50)
        if ok_over:
            yield from carry_line(ctx, arm, over, R, what=what + "_over")
    ok = yield from carry_line(ctx, arm, tcp, R, what=what)
    if on_leave is not None:
        on_leave[2]()
    if not ok:
        yield from ctx.run({arm: JointMove(q_goal, float(ctx.tg[arm]), v=0.06, tol=0.02, cap=120, what=what + "_joint")}, what + "_joint")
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
    yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="let_go")}, "let_go")
    W.flags["carrying"] = None
    W.drops += 1
    yield from ctx.steps(3)
    p, R = fk(ctx, arm)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.02, cap=12, what="rise")}, "rise")
    ctx.note("dropped", arm, np.round(plan["target"], 3).tolist(), "psi", plan["psi"])
    return True


# ---------------------------------------------------------------------------------------------------------------- handover


def receiver_grasps(held: InHand, Rz, tcp_g, toward_giver):
    """Where and how the receiving hand takes the thing the giver holds at TCP tcp_g, turned by Rz from its grasp rotation.
    Lying body: a pinch across it on the other side of its middle from the giver's hand, leaning towards the giver (its wrist away).
    Upright body: a level pinch around its lower part, coming from the receiver's side or the front, well under the giver's fingertips.
    -> [(TCP, R (np), approach (unit), info)]."""
    b = held.body
    out = []
    if not b.standing:
        e = Rz @ np.array([b.axis[0], b.axis[1], 0.0])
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
            pos = tcp_g + Rz @ (p_world0 - held.tcp)
            pos[2] -= 0.006  # a little under the axis (V tips)
            ang = math.atan2(e[1], e[0]) + 0.5 * math.pi
            for t in (0.0, 20.0, 35.0, 50.0):
                for flip in (0.0, math.pi):
                    for sgn_t in (1.0, -1.0):
                        R = as_np(hand_rot(ang + flip, sgn_t * math.radians(t)))
                        a = R[:, 0]
                        if t > 0 and float(a[:2] @ dir_g[:2]) < 0.0:
                            continue
                        out.append((pos.copy(), R, a, {"kind": "across", "s": round(sr, 3), "tilt": t, "w": round(w, 3)}))
                    if t == 0.0:
                        break
        return out
    h = b.length
    rel_bottom = held.rel[:, 2].min()
    zb = tcp_g[2] + rel_bottom  # lowest point at the handover
    giver_tips = tcp_g[2] - 0.02  # the giver's fingertips (top pinch) are about this low
    axis_xy = (tcp_g + Rz @ held.c_rel)[:2]
    for frac in (0.35, 0.25, 0.45):
        zl = zb + max(0.045, frac * h)
        if zl > giver_tips - 0.045:
            zl = giver_tips - 0.045
        if zl < zb + 0.035:
            continue
        band = [p[1] for p in b.prof if abs((p[0] - TZ) - (zl - zb)) <= 0.012]
        w = max(band) if band else b.width
        if w > WIDE_W and frac != 0.45:
            continue
        w = min(w, 0.086)  # a picked-up bottle is narrower than the open hand: the hull of a few views runs wide
        pos = np.array([axis_xy[0], axis_xy[1], zl])
        # from the receiver's own side first (its wrist away from the giver and from the camera stand behind the middle), then the front
        for hd in (30.0, 0.0, 60.0, -30.0, 90.0, 120.0):
            hr = math.radians(hd if toward_giver > 0 else 180.0 - hd)
            for pitch in (0.0, 15.0, 30.0):
                for flip in (False, True):
                    R = as_np(side_rot(hr, math.radians(pitch), flip))
                    out.append((pos.copy(), R, R[:, 0], {"kind": "around", "z": round(zl - zb, 3), "head": hd, "pitch": pitch, "w": round(w, 3)}))
        break
    return out


def plan_handover(arms, g, r, held: InHand, q_g, q_r, bodies_top, opening, pre_d=0.08, max_giver=110, table_pts=None):
    """Where the giving arm `g` holds the thing so that the receiving arm `r` can take it and then reach the opening.
    Spots in the middle of the table (both arms reach), the thing's lowest point above what stands near the spot; the giver only turns
    its hand about the vertical (the thing keeps its pose in the hand). Every pose has IK; the two arms' bodies stay apart at the
    receiver's pre-grasp and grasp; the receiver's hand body (not its fingers) stays off the thing; the receiver can then hold it over
    the opening. bodies_top(xy, radius) -> highest top on the table near xy. -> dict or None."""
    b = held.body
    toward_giver = 1.0 if calib.ARM_BASE_POS[g][0] > calib.ARM_BASE_POS[r][0] else -1.0  # +x when the giver is the right arm
    R0 = held.R
    reach = 0.5 * (b.length if not b.standing else b.width) + 0.06
    spots = []
    for x in (0.0, -0.05, 0.05, -0.10, 0.10, 0.15, 0.20):
        for y in (-0.16, -0.21, -0.11, -0.26, -0.06):
            z_need = max(TZ + 0.07, bodies_top((x, y), reach) + 0.04)
            spots.append((round(z_need, 2), math.hypot(x + 0.02, y + 0.17), x, y, z_need))
    spots.sort()
    if b.standing:
        yaws = [0.0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6, 3.14]
    else:
        e = np.array([b.axis[0], b.axis[1]]) * (1.0 if held.s >= 0 else -1.0)
        base = math.atan2(0.0, toward_giver) - math.atan2(e[1], e[0])
        yaws = [base + d for d in (0.0, 0.35, -0.35, 0.7, -0.7, 1.0, -1.0)]
    n_g = 0
    why = {"giver_ik": 0, "no_opts": 0, "recv_ik": 0, "clash_grasp": 0, "clash_pre": 0, "body": 0, "drop": 0}
    for _, _, hx, hy, z_need in spots:
        if z_need > TZ + 0.30:  # over something tall: the arms do not reach that high in the middle
            continue
        for zb in (z_need, z_need + 0.06):
            for dyaw in yaws:
                Rz = rot_z(dyaw)
                rel = held.rel @ Rz.T
                c = Rz @ held.c_rel
                tcp_g = np.array([hx - c[0], hy - c[1], zb - rel[:, 2].min()])
                R_g = Rz @ R0
                n_g += 1
                if n_g > max_giver * 3:
                    return {"fail": why}
                q_gh, ok = arms.solve(g, tuple(tcp_g), as_t(R_g), q_g, seeds=12, iters=50)
                if not ok:
                    why["giver_ik"] += 1
                    continue
                if table_pts is not None and len(table_pts) and not bool(arms.clear(g, q_gh[None], obstacles=table_pts, obstacle_margin=0.02, static=False)[0]):
                    why["giver_table"] = why.get("giver_table", 0) + 1
                    continue
                pts = tcp_g + rel
                opts = receiver_grasps(held, Rz, tcp_g, toward_giver)
                if not opts:
                    why["no_opts"] += 1
                    continue
                poses = []
                for pos, R, a, info in opts:
                    poses += [(pos, as_t(R)), (pos - pre_d * a, as_t(R))]
                sol = arms.solve_many(r, poses, q_r)
                for k, (pos, R, a, info) in enumerate(opts):
                    (q_rg, okg), (q_rp, okp) = sol[2 * k], sol[2 * k + 1]
                    if not (okg and okp) or float((q_rg - q_rp).abs().max()) > 1.2:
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
                    dense = (tcp_g + held.dense @ Rz.T) - pos if held.dense is not None else None
                    held_r = InHand(r, R, pos.copy(), pts - pos, (tcp_g + c) - pos, b, b.standing, float(info.get("s", 0.0)), float(info.get("w", b.width)), dense)
                    drop = plan_drop(arms, r, held_r, opening, q_rg)
                    if drop is None:
                        why["drop"] += 1
                        continue
                    return {"spot": (hx, hy), "zb": zb, "dyaw": dyaw, "tcp_g": tcp_g, "R_g": R_g, "q_g": q_gh, "pos_r": pos, "R_r": R, "a_r": a,
                            "pre_r": pos - pre_d * a, "q_r": q_rg, "q_rpre": q_rp, "pts": pts, "held_r": held_r, "info": info, "drop": drop, "why": why}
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
    yield from wait_for(ctx, lambda: W.ho.get("state") in ("taken", "abort"), 400)
    if W.ho.get("state") != "taken":
        ctx.note("handover not taken", W.ho.get("state"))
        return False
    yield from ctx.run({g: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="give_open")}, "give_open")
    yield from ctx.steps(2)
    p, R = fk(ctx, g)
    a = R[:, 0]
    back = p - 0.07 * a + np.array([0.0, 0.0, 0.03])
    m = Line(ctx.arms, g, ctx.q[g], p, back, R, 1.0, v=0.015, lim=0.08, cap=20, what="give_back")
    yield from ctx.run({g: m if m.ok else JointMove(ctx.q[g], 1.0, cap=2)}, "give_back")
    W.ho["state"] = "released"
    return True


REFIT = True  # correct the receiver's grasp by how the thing has turned in the giver's fingers (head-camera fit)


def hold_fit_job(cam, rgb, prompts, P, point, approach, closing, robot, yaws=(-24.0, 24.0, 6.0), pitches=(-24.0, 24.0, 6.0), slides=(-0.02, 0.03, 0.01),
                 max_points=2500):
    """How does a held thing hang in a two-finger hand now? Like handover.swing_job (yaw about the approach axis, pitch about the closing
    axis, both through the TCP), plus a slide along the approach axis (a round body held from above settles down between the fingers
    until their V-shaped tips carry it: held-out, lying bottles hung 0-3 cm lower than where they were grasped). Grid search of the
    projection of the thing's points P against its SAM 3 mask in `cam`'s image (robot pixels left out), then a finer one around the best.
    -> (yaw, pitch, slide, iou there, iou at (0, 0, 0), info)."""
    from . import handover as HO, seg as SG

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
    from . import handover as HO
    from .cameras import robot_mask

    if not REFIT:
        return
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
    held_r = InHand(hr.arm, Rr2, pos.copy(), pts - pos, turn(hr.tcp + hr.c_rel)[0] - pos, hr.body, hr.standing, hr.s, hr.width, dense)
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
    yield from transit(ctx, r, q_pre, 1.0, obst, what="recv_pre")
    yield from wait_for(ctx, lambda: W.ho.get("state") in ("ready", "abort", "idle"), 300)  # the giver may still be on its way
    if W.ho.get("state") != "ready":
        ctx.note("receive: the giver gave up", W.ho.get("state"))
        return None
    plan = W.ho["plan"]
    if plan.get("refit"):  # the thing hangs differently than planned: the corrected pre-grasp first
        yield from ctx.run({r: JointMove(plan["q_rpre"], 1.0, v=0.08, tol=0.015, cap=40, what="recv_repre")}, "recv_repre")
    for k in range(2):
        pos = plan["pos_r"] + (np.array([0.0, 0.0, -0.008]) if k else 0.0)
        m = line_or_move(arms, r, ctx.q[r], plan["pre_r"], pos, as_t(plan["R_r"]), 1.0, plan["q_r"], v=0.02, lim=0.08, v_end=0.006, end_len=0.02,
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
