"""The laptop, once shut, into the vertical laptop stand - the way the human demonstrations do it:
  1. the left hand, flat and pointing forward, pinches the laptop's front edge where it sticks out over its stand and pulls the laptop a
     few cm towards the robot (it slides on its stand), lets go and pinches again deeper;
  2. lifts it, pulls it back and turns so that the laptop's back edge points to the right hand;
  3. the right hand, pointing to the left, pinches the back edge in its middle; the left hand lets go and backs out;
  4. the right hand turns to point down: the laptop now hangs below it, front edge down (held at its back edge's middle, it hangs
     plumb by itself: a two-finger hold is a hinge about the closing axis, and the closing axis is square to the laptop here);
  5. above the stand's slot, the laptop's width along the slot; lowered until its lower edge is just over the stand's top (or it
     meets something); let go, so that it drops into the slot; the hand rises.
Sizes, the slot and the laptop's pose come from the images (the lid's profile measured before it was shut, a head look now, a top
look at the stand); nothing from an asset or a layout.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib, skills as S
from ..cameras import robot_mask
from ..motion import Grip, Hold, JointMove, safe_joint_move
from . import _store_laptop_and_headphones_act as A
from . import _store_laptop_and_headphones_see as V

TZ = calib.TABLE_Z
TIP = calib.TIP
MOVE_V = 0.13
EMPTY = 0.006
LAP_LATE = 500  # the laptop's way to the stand (pinch, lift, hand over, carry, lower, both hands home) takes ~300 of the 800 steps


def _f(x, n=3):
    return [round(float(v), n) for v in np.ravel(x)]


def laptop_now_job(head, rgb, excl, prompts, z_top, lid):
    """The shut laptop in the head image: its mask projected onto its top plane -> rectangle. -> dict(front (2,) middle of the front
    edge, ex, ey, width, depth, centre) or None."""
    from ..seg import segmenter

    seg = segmenter()
    res = seg.many(rgb, list(prompts), 0.2, 200)
    best = None
    for p in prompts:
        sc, ms = res[p]
        for s, m in zip(sc, ms):
            m = m & ~excl if excl is not None else m
            if m.sum() < 500:
                continue
            if best is None or s > best[0]:
                best = (float(s), m)
    if best is None:
        return None
    P = head.mask_points_on_plane(best[1], z_top)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 50:
        return None
    c, L, S_, yaw = V.rect_of(P[:, :2])
    ex = np.array([math.cos(yaw), math.sin(yaw)])
    ey0 = np.asarray(lid["ey"], np.float64)
    # the long side is the width; y keeps the sense measured on the open laptop (front -> hinge)
    if abs(float(ex @ ey0)) > 0.7:  # the rectangle's long side is the depth (should not happen for a laptop): swap
        ex = np.array([-ex[1], ex[0]])
        L, S_ = S_, L
    ey = np.array([-ex[1], ex[0]])
    if float(ey @ ey0) < 0:
        ex, ey = -ex, -ey
    front = c - ey * 0.5 * S_
    return {"centre": c, "ex": ex, "ey": ey, "width": L, "depth": S_, "front": front, "score": best[0], "z_top": z_top}


def closed_from_top(cam, rgb, self_mask, prompts, lid):
    """The laptop in a top-down wrist image after its lid was pushed: SAM 3 'laptop' and 'laptop screen'; the laptop's mask projected
    onto its top plane -> rectangle (front edge, axes, size). A shut laptop shows no screen; an open one shows the screen face.
    -> dict(front, ex, ey, width, depth, centre, open, info) or None."""
    from ..seg import segmenter

    seg = segmenter()
    texts = list(prompts) + ["laptop screen"]
    res = seg.many(rgb, texts, 0.2, 200)
    best = None
    for p in prompts:
        sc, ms = res[p]
        for s, m in zip(sc, ms):
            m = m & ~self_mask if self_mask is not None else m
            if m.sum() < 2000:
                continue
            if best is None or s > best[0]:
                best = (float(s), m)
    sc_s, ms_s = res["laptop screen"]
    screen = max([float(s) for s, m in zip(sc_s, ms_s) if m.sum() > 3000] + [0.0])
    if best is None:
        return {"open": screen > 0.6, "info": {"screen": round(screen, 2), "laptop": None}}
    z_top = lid["deck_z"] + 0.006
    P = cam.mask_points_on_plane(best[1], z_top)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 50:
        return None
    c, L, S_, yaw = V.rect_of(P[:, :2])
    ex = np.array([math.cos(yaw), math.sin(yaw)])
    ey0 = np.asarray(lid["ey"], np.float64)
    if abs(float(ex @ ey0)) > 0.7:
        ex = np.array([-ex[1], ex[0]])
        L, S_ = S_, L
    ey = np.array([-ex[1], ex[0]])
    if float(ey @ ey0) < 0:
        ex, ey = -ex, -ey
    front = c - ey * 0.5 * S_
    shut = S_ < 0.75 * lid["depth"] + 0.06 and screen < 0.6
    if L > 1.25 * 2 * lid["half_w"] + 0.02 or S_ > lid["depth"] + 0.04:
        # the mask took in the stand under the laptop: keep the outline measured on the open laptop
        ex, ey = np.asarray(lid["ex"], np.float64), np.asarray(lid["ey"], np.float64)
        front = np.asarray(lid["front"], np.float64)
        L, S_ = 2 * lid["half_w"], lid["depth"]
        c = front + ey * 0.5 * S_
        shut = screen < 0.6
    return {"centre": c, "ex": ex, "ey": ey, "width": L, "depth": S_, "front": front, "z_top": z_top, "open": not shut,
            "info": {"front": np.round(front, 3).tolist(), "w": round(L, 3), "d": round(S_, 3), "yaw": round(math.degrees(yaw), 1), "screen": round(screen, 2),
                     "sam": round(best[0], 2)}}


def pinch_R(ey):
    """Hand flat, pointing along ey (horizontal), closing axis vertical."""
    return A.hand_R(np.r_[ey, 0.0], np.array([0.0, 0.0, 1.0]))


def plan_front(arms, arm, q_now, lap, z_mid, d1, pull, d2, lift=0.05, back=0.06):
    """Joint paths for the front-edge work. -> dict or None."""
    ey = np.r_[lap["ey"], 0.0]
    best = None
    for dx in (0.0, -0.03, 0.03, -0.05):
        f = np.r_[lap["front"] + lap["ex"] * dx, z_mid]
        for tilt in (0.0, math.radians(8)):
            app = ey * math.cos(tilt) - np.array([0, 0, 1.0]) * math.sin(tilt)
            R = A.hand_R(app, np.array([0.0, 0.0, 1.0]))
            pre = f - ey * 0.07 + ey * (d1 - TIP)
            g1 = f + ey * (d1 - TIP)
            g1p = g1 - ey * pull
            g2 = g1p + ey * (d2 - d1)  # the edge moved back by `pull`: d2 deep from where the edge is now
            up = g2 + np.array([0.0, 0.0, lift])
            out = up - ey * back
            sol = arms.solve(arm, A.T_(pre), A.T_(R), A.T_(q_now), seeds=24, iters=50)
            if not sol[1]:
                continue
            q_pre = sol[0]
            t_in, ok1, _ = A.cart_traj(arms, arm, q_pre, [(pre, R), (g1, R)], ds=0.005)
            t_pull, ok2, _ = A.cart_traj(arms, arm, t_in[-1], [(g1, R), (g1p, R)], ds=0.004)
            t_out = None
            t_deep, ok3, _ = A.cart_traj(arms, arm, t_pull[-1], [(g1p, R), (g2, R)], ds=0.005)
            t_lift, ok4, _ = A.cart_traj(arms, arm, t_deep[-1], [(g2, R), (up, R), (out, R)], ds=0.006)
            if not (ok1 and ok2 and ok3 and ok4):
                continue
            cost = abs(dx) + tilt
            if best is None or cost < best[0]:
                best = (cost, {"q_pre": q_pre, "in": t_in, "pull": t_pull, "deep": t_deep, "lift": t_lift, "R": R, "g2": g2, "out": out, "dx": dx})
        if best is not None:
            break
    return None if best is None else best[1]


def plan_anchor(arms, arm, q_now, lid, d1=0.012, back=0.07):
    """The hand that holds the laptop still while the other one shuts its lid: flat, pointing forward, pinching the front edge where it
    sticks out over the stand (to the left of the middle: the other hand works on the lid's right part). -> dict or None."""
    ey = np.r_[lid["ey"], 0.0]
    ex = np.r_[lid["ex"], 0.0]
    z_mid = lid["deck_z"] - 0.003
    for dx in (-0.04, -0.06, -0.02, -0.075):
        f = np.r_[np.asarray(lid["front"]) + np.asarray(lid["ex"]) * dx, z_mid]
        R = A.hand_R(ey, np.array([0.0, 0.0, 1.0]))
        g = f + ey * (d1 - TIP)
        pre = g - ey * back
        sol = arms.solve(arm, A.T_(pre), A.T_(R), A.T_(q_now), seeds=24, iters=50)
        if not sol[1]:
            continue
        t_in, ok1, _ = A.cart_traj(arms, arm, sol[0], [(pre, R), (g, R)], ds=0.005)
        t_out, ok2, _ = A.cart_traj(arms, arm, t_in[-1], [(g, R), (pre, R)], ds=0.008)
        if ok1 and ok2:
            return {"q_pre": sol[0], "in": t_in, "out": t_out, "dx": dx, "g": g}
    return None


def anchor(ctx, arm, lid, until, on_hold=None):
    """Pinch the front edge, hold until until() is true, let go and back out. -> whether it held."""
    plan = yield from ctx.call(plan_anchor, ctx.arms, arm, ctx.q.clone()[arm], lid, pool="cpu")
    if plan is None:
        ctx.note("anchor: no plan")
        if on_hold is not None:
            on_hold()
        return False
    g_open = calib.open_cmd(0.016)
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q_pre"], g_open, via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.015, cap=60,
                                             what="anchor_pre")}, "anchor_pre")
    yield from ctx.run({arm: A.path_motion(plan["in"], g_open, "anchor_in")}, "anchor_in", until=A.lag_guard(ctx, arm, 0.008))
    yield from ctx.run({arm: Grip(None, 0.0, min_t=4, cap=14, ramp=0.2, what="anchor_close")}, "anchor_close")
    ctx.note("anchor", {"reading": round(float(ctx.grip[arm]), 3), "dx": plan["dx"]})
    held = float(ctx.grip[arm]) > EMPTY
    if on_hold is not None:
        on_hold()
    for _ in range(400):
        if until():
            break
        yield
    yield from ctx.run({arm: Grip(None, g_open, min_t=3, cap=10, ramp=0.25, what="anchor_open")}, "anchor_open")
    yield from ctx.run({arm: A.path_motion(plan["out"], g_open, "anchor_out")}, "anchor_out")
    return held


def laptop_in_hand(lap, g2_tcp, R_pinch, d2):
    """Laptop frame (4x4: x = width, y = front -> back, z = up, origin = front edge middle) relative to the left hand's TCP frame."""
    ex = np.r_[lap["ex"], 0.0]
    ey = np.r_[lap["ey"], 0.0]
    Rl = np.stack([ex, ey, np.cross(ex, ey)], 1)
    # the pinch was planned at the edge (dx along x from the middle); where the edge middle is relative to the TCP
    o = np.asarray(g2_tcp) - ey * (d2 - TIP) - ex * lap.get("dx", 0.0)
    T_l = np.eye(4)
    T_l[:3, :3], T_l[:3, 3] = Rl, o
    T_h = np.eye(4)
    T_h[:3, :3], T_h[:3, 3] = R_pinch, g2_tcp
    return np.linalg.inv(T_h) @ T_l


def plan_handover(arms, q_left, q_right, T_hl, depth, d_back, rack):
    """Left hand pose to hold the laptop out (back edge to the right), the right hand's pinch of the back edge and its way into the
    rack. -> dict or None."""
    best = None
    for hx, hy, hz in ((-0.06, -0.22, 0.98), (-0.03, -0.2, 0.96), (-0.09, -0.24, 1.0), (-0.04, -0.17, 0.95)):
        for yaw in (0.0, math.radians(-15), math.radians(15)):
            app = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            RL = A.hand_R(app, np.array([0.0, 0.0, 1.0]))
            TL = np.eye(4)
            TL[:3, :3], TL[:3, 3] = RL, (hx, hy, hz)
            sol = arms.solve(0, A.T_(TL[:3, 3]), A.T_(RL), A.T_(q_left), seeds=24, iters=50)
            if not sol[1]:
                continue
            T_lap = TL @ T_hl
            ex, ey, ez = T_lap[:3, 0], T_lap[:3, 1], T_lap[:3, 2]
            back_mid = T_lap[:3, 3] + ey * depth
            Rr = A.hand_R(-ey, ez)
            g = back_mid - ey * (d_back - TIP)
            pre = g + ey * 0.07
            sr = arms.solve(1, A.T_(pre), A.T_(Rr), A.T_(q_right), seeds=24, iters=50)
            if not sr[1]:
                continue
            t_in, ok1, _ = A.cart_traj(arms, 1, sr[0], [(pre, Rr), (g, Rr)], ds=0.005)
            if not ok1:
                continue
            ins = plan_insert(arms, t_in[-1], g, Rr, T_lap, rack)
            if ins is None:
                continue
            cost = abs(yaw) + 0.5 * np.linalg.norm(np.array([hx, hy, hz]) - np.array([-0.06, -0.22, 0.98]))
            if best is None or cost < best[0]:
                best = (cost, {"q_left": sol[0], "TL": TL, "T_lap": T_lap, "q_rpre": sr[0], "r_in": t_in, "g_r": g, "R_r": Rr, "ins": ins})
        if best is not None:
            break
    return None if best is None else best[1]


def plan_insert(arms, q_from, g, Rr, T_lap, rack, above=0.05):
    """Right hand from the back-edge pinch: up a little, turned to point down (laptop hanging, its width along the slot), over the slot,
    then the way down to the slot. -> dict or None."""
    ex, ey, ez = T_lap[:3, 0], T_lap[:3, 1], T_lap[:3, 2]
    # laptop hanging: its y (front -> back) up, its width along the slot (either way round: the one nearer the hand's current turn)
    sa = np.r_[rack["axis"], 0.0]
    best = None
    for s in (1.0, -1.0):
        ex2 = sa * s
        ey2 = np.array([0.0, 0.0, 1.0])
        ez2 = np.cross(ex2, ey2)
        R2 = np.stack([ex2, ey2, ez2], 1)
        Rl = np.stack([ex, ey, ez], 1)
        Rd = R2 @ Rl.T  # turn of the laptop = turn of the hand
        Rh2 = Rd @ Rr
        # TCP relative to the laptop's front-edge middle stays fixed
        rel = Rl.T @ (g - T_lap[:3, 3])
        bottom = np.array([rack["centre"][0], rack["centre"][1], rack["top"] + above])
        tcp_above = bottom + R2 @ rel
        # down to where the laptop's lower edge is just over the stand's top, not into it: a position-driven arm pressing a held thing
        # into a fixed one blows the physics up (and would bend a real laptop); from there it is let go and drops into the slot.
        # The stand's measured top can be low (a small thing seen from above): never lower than a few cm over the table.
        z_stop = max(rack["top"] + 0.004, TZ + 0.045)
        tcp_low = np.array([rack["centre"][0], rack["centre"][1], z_stop]) + R2 @ rel
        up = g + np.array([0.0, 0.0, 0.05])
        mid = 0.5 * (up + tcp_above) + np.array([0.0, 0.0, 0.06])
        traj, ok, _ = A.cart_traj(arms, 1, q_from, [(g, Rr), (up, Rr), (mid, A.slerp_R(Rr, Rh2, 0.5)), (tcp_above, Rh2)], ds=0.01, da=0.05)
        if not ok:
            continue
        down, ok2, _ = A.cart_traj(arms, 1, traj[-1], [(tcp_above, Rh2), (tcp_low, Rh2)], ds=0.0025)
        if not ok2:
            continue
        cost = A.ang_between(Rr, Rh2)
        if best is None or cost < best[0]:
            best = (cost, {"carry": traj, "down": down, "R": Rh2, "above": tcp_above, "low": tcp_low, "s": s})
    return None if best is None else best[1]


def laptop_to_rack(ctx, W):
    lid = W.get("lid")
    rack = W.get("rack_shape")
    if lid is None or rack is None or not ctx.result.get("lid"):
        ctx.note("laptop: skipped", {"lid": lid is not None, "rack": rack is not None, "closed": ctx.result.get("lid")})
        return False
    lap = W.get("closed")
    if lap is None or lap.get("front") is None:
        ctx.note("laptop: not measured shut")
        return False
    if ctx.t > LAP_LATE:  # started now it could not be finished: a carry cut off half-way ends with the laptop dropped
        ctx.note("laptop: too late to start", ctx.t)
        ctx.result["laptop"] = "late"
        return False
    ctx.note("laptop now", {"front": _f(lap["front"]), "w": round(lap["width"], 3), "d": round(lap["depth"], 3), "ey": _f(lap["ey"], 2)})
    depth = float(np.clip(lap["depth"], 0.09, 0.16))
    z_mid = lid["deck_z"]
    d1, pull, d2 = 0.012, 0.04, 0.045
    plan = yield from ctx.call(plan_front, ctx.arms, 0, ctx.q.clone()[0], lap, z_mid, d1, pull, d2, pool="cpu")
    if plan is None:
        ctx.note("laptop: no front plan")
        return False
    lap["dx"] = plan["dx"]
    g_open = calib.open_cmd(0.018)
    yield from ctx.run({0: safe_joint_move(ctx.arms, 0, ctx.q[0], plan["q_pre"], g_open, via=ctx.shell.q_wide[0], v=MOVE_V, tol=0.015, cap=60, what="lap_pre")}, "lap_pre")
    yield from ctx.run({0: A.path_motion(plan["in"], g_open, "lap_in")}, "lap_in", until=A.lag_guard(ctx, 0, 0.008))
    yield from ctx.run({0: Grip(None, 0.0, min_t=4, cap=14, ramp=0.2, what="lap_close1")}, "lap_close1")
    r1 = float(ctx.grip[0])
    yield from ctx.run({0: A.path_motion(plan["pull"], 0.0, "lap_pull")}, "lap_pull")
    yield from ctx.run({0: Grip(None, g_open, min_t=3, cap=10, ramp=0.25, what="lap_open1")}, "lap_open1")
    yield from ctx.run({0: A.path_motion(plan["deep"], g_open, "lap_deep")}, "lap_deep", until=A.lag_guard(ctx, 0, 0.008))
    yield from ctx.run({0: Grip(None, 0.0, min_t=4, cap=14, ramp=0.2, what="lap_close2")}, "lap_close2")
    yield from ctx.run({0: Hold(None, 0.0, n=3, what="lap_squeeze")}, "lap_squeeze")
    r2 = float(ctx.grip[0])
    ctx.note("laptop pinch", {"r1": round(r1, 3), "r2": round(r2, 3)})
    if r2 < EMPTY:
        yield from ctx.run({0: Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="lap_open")}, "lap_open")
        ctx.result["laptop"] = "missed"
        return False
    yield from ctx.run({0: A.path_motion(plan["lift"], 0.0, "lap_lift")}, "lap_lift")
    T_hl = laptop_in_hand(lap, plan["g2"], plan["R"], d2)
    ho = yield from ctx.call(plan_handover, ctx.arms, ctx.q.clone()[0], ctx.q.clone()[1], T_hl, depth, 0.042, rack, pool="cpu")
    if ho is None:
        ctx.note("laptop: no handover plan")
        ctx.result["laptop"] = "no handover plan"
        return False
    p, R = A.fk(ctx.arms, 0, ctx.q[0])
    t_ho, ok, _ = A.cart_traj(ctx.arms, 0, ctx.q[0], [(p, R), (ho["TL"][:3, 3], ho["TL"][:3, :3])], ds=0.01, da=0.05)
    m_left = A.path_motion(t_ho, 0.0, "lap_present") if ok else JointMove(ho["q_left"], 0.0, v=0.08, tol=0.015, cap=60, what="lap_present")
    m_right = safe_joint_move(ctx.arms, 1, ctx.q[1], ho["q_rpre"], 1.0, via=ctx.shell.q_wide[1], v=MOVE_V, tol=0.015, cap=60, what="take_pre")
    yield from ctx.run({0: m_left, 1: m_right}, "present")
    if float(ctx.grip[0]) < EMPTY:
        ctx.note("laptop: lost on the way")
        ctx.result["laptop"] = "lost"
        return False
    yield from ctx.run({1: A.path_motion(ho["r_in"], 1.0, "take_in")}, "take_in", until=A.lag_guard(ctx, 1, 0.008))
    yield from ctx.run({1: Grip(None, 0.0, min_t=4, cap=14, ramp=0.2, what="take_close")}, "take_close")
    yield from ctx.run({1: Hold(None, 0.0, n=3, what="take_squeeze")}, "take_squeeze")
    rr = float(ctx.grip[1])
    ctx.note("take", round(rr, 3))
    if rr < EMPTY:
        ctx.result["laptop"] = "take missed"
        yield from ctx.run({1: Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="take_open")}, "take_open")
        return False
    # the left hand lets go and backs out along its fingers
    yield from ctx.run({0: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="give_open")}, "give_open")
    yield from ctx.steps(3)
    p, R = A.fk(ctx.arms, 0, ctx.q[0])
    out = p - R[:, 0] * 0.08
    t_out, ok, _ = A.cart_traj(ctx.arms, 0, ctx.q[0], [(p, R), (out, R)], ds=0.006)
    yield from ctx.run({0: A.path_motion(t_out, 1.0, "give_back")}, "give_back")
    ins = ho["ins"]
    yield from ctx.run({0: JointMove(ctx.shell.q_wide[0], 1.0, v=MOVE_V, tol=0.03, cap=60, what="left_away"),
                        1: A.path_motion(ins["carry"], 0.0, "carry")}, "carry")
    if float(ctx.grip[1]) < EMPTY:
        ctx.result["laptop"] = "dropped"
        return False
    yield from ctx.steps(4)
    # down to just over the slot, stopping at once if it meets something (the hand falls behind the plan)
    def stuck():
        p_, _ = A.fk(ctx.arms, 1, ctx.q[1])
        pc, _ = A.fk(ctx.arms, 1, ctx.tq[1])
        return "touch" if (pc[2] < p_[2] - 0.004 or float(np.linalg.norm(pc - p_)) > 0.006) else None

    why = yield from ctx.run({1: A.path_motion(ins["down"], 0.0, "insert")}, "insert", until=stuck)
    p, _ = A.fk(ctx.arms, 1, ctx.q[1])
    ctx.note("inserted", {"why": why, "tcp_z": round(p[2] - TZ, 4), "planned_low": round(ins["low"][2] - TZ, 4)})
    yield from ctx.run({1: Grip(None, 1.0, min_t=4, cap=12, ramp=0.15, what="release")}, "release")
    yield from ctx.steps(3)
    p, R = A.fk(ctx.arms, 1, ctx.q[1])
    t_up, ok, _ = A.cart_traj(ctx.arms, 1, ctx.q[1], [(p, R), (p + np.array([0.0, 0.0, 0.10]), R)], ds=0.01)
    yield from ctx.run({1: A.path_motion(t_up, 1.0, "rise")}, "rise")
    ctx.result["laptop"] = "placed"
    return True
