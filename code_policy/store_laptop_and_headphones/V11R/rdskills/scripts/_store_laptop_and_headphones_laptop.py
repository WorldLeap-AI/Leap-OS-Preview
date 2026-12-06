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
from ..motion import Chain, Grip, Hold, JointMove, safe_joint_move
from . import _store_laptop_and_headphones_act as A
from . import _store_laptop_and_headphones_see as V

TZ = calib.TABLE_Z
TIP = calib.TIP
MOVE_V = 0.13
EMPTY = 0.006
TAKE_ONE_SIDED = 0.115  # the taking hand's reading above which its hold of the shut laptop is one-sided (learned, see laptop_to_rack)
# fifth round (code5, 11-17; truth of 124 hand-overs in held-out episodes of seeds 118 / 119, now development data): whether the
# laptop ends standing is decided at the take. With its back edge less than 2 cm between the taking hand's fingers when they
# close (29 takes) it swung 4-12 degrees in that hand during the turn to hanging and none ended standing; 5.5 cm or more in
# (34 takes): 2 swung, 19 stood. The plan put the fingertips D_BACK in; the laptop really lay -3 .. +6.6 cm in (it had slid in the
# giving hand; in random scenes its front edge was seen 2 cm too far in). So the head camera looks at the laptop held out
# ("take_look") and the taking hand goes TAKE_HOLD in from the back edge it sees. Not deeper: the giving hand's fingertips are
# 4.5 cm in from the other edge of a 12-13 cm deep laptop.
D_BACK, TAKE_HOLD = 0.042, 0.062  # [src:rl] round 5, truth of 124 hand-overs: see the lines above
DEPTH_AGREE = 0.35  # [src:measured] the shut laptop's depth from above and its deck's depth from the side look are the same thing measured twice: the top look reads ~1.5 cm more (round 5 records); further apart = one of them failed
SEEN_SIZE_TOL = 0.45  # [src:measured] two measurements of the same laptop in one episode (top look, head look at it held out) may differ by this share; set from the spread of the looks in round 5's records
TAKE_LOOK_MAX, TAKE_LOOK_YAW = 0.15, 60.0  # [src:hand-set] a seen back edge / depth axis further than this from the planned one is not believed
# the taking hand's fingertips stay TAKE_GAP short of the giving hand's (both pairs lie on the same two faces of the laptop; in
# development episodes the simulator's physics broke as the taking hand closed 6 cm in on a laptop that had slid deep into the
# giving hand), and never less than TAKE_MIN in
TAKE_GAP, TAKE_MIN = 0.02, 0.035  # [src:rl] round 5 development episodes: see the lines above
CARRY_WAIT = 8  # [src:rl] round 5 (time): steps into the giving hand's way out before the carry starts
# sixth step ("take_high"): while the giving hand brings the laptop to the hand-over, the taking hand waits TAKE_HIGH above its
# place behind the laptop's back edge, and comes down only when the laptop is there and has been looked at. Before, both hands
# moved to their places at the same time, the taking hand level with the laptop: in 8 of 18 development hand-overs (truth) the
# laptop, turning in with the giving hand, ran into the taking hand's lower finger, was held back and ended turned 22-51 degrees
# in the giving hand's two fingers (the "turned laptop" of the fifth round's look); such takes ended standing in 6 of 14, the
# others in 9 of 14.
TAKE_HIGH = 0.12  # [src:rl] round 5, 18 development hand-overs (truth): the laptop turning in hit a hand waiting level with it in 8; 12 cm above its place it clears it
ANCHOR_UP = 0.08  # [src:rl] round 5 development (time): the steadying hand's way to the front edge goes over a place this far above it
GIVE_CLEAR = 0.052  # [src:rl] round 5 development (time): the giving hand's fingertips are 4.5 cm in over the laptop's front edge: clear of it once this far back
# the way into the vertical stand by touch (sixth round; the user's ruling of 2026-11-17 on stand dimensions). The laptop comes over the
# stand with its lower edge EDGE_ABOVE over the stand's top as measured in this episode - or, where no top was measured (a hull within
# TOP_SEEN of the table: the looks missed the stand), as high as the laptop is deep ([src:common-sense] a vertical stand's walls are
# lower than the laptop it holds is deep: it is taken out by the part that sticks out) - and goes straight down, slowly, until it
# meets something or its edge is at the table. Where it met something: in the slot when that is TOUCH_STEP or more below a measured
# top; else it may stand on a wall - up TOUCH_UP, a few mm across (SEAT_ACROSS), down again: met TOUCH_STEP lower = the slot, let go
# there; nowhere lower = it was in the slot already: back and let go there.
TOP_SEEN = 0.02  # [src:measured] a stand's hull whose top is within 2 cm of the table is a look that missed the stand (round 5: 38 of 73 measurements), not a stand's height
EDGE_ABOVE = 0.05  # [src:hand-set] clearance: the lower edge comes over a measured top this high (V4R's margin, set in round 2)
TOUCH_STEP = 0.01  # [src:hand-set] a touch this much lower is another surface (the slot's floor below a wall's top)
TOUCH_UP = 0.012  # [src:hand-set] how far the hand rises before it moves across for the next try
SEAT_ACROSS = (-0.006, 0.006, -0.012)  # [src:hand-set] the tries across the slot (m): the offsets of round 3's seat tries, not tuned since
APP_LADDER = (1.0, 0.75, 0.5)  # [src:hand-set] no top measured: the carry's end is planned with the lower edge this high (share of the laptop's measured depth), the first the hands can reach
EDGE_TABLE = 0.003  # [src:calib] the lowest the lower edge is taken: just over the table (calibrated table height)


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


# [src:measured] a shut laptop's outline from the top look this much shorter than the deck's depth from the side look (both measured in
# the episode) is part of the laptop: in 80 development pinches the two differed by more than 25 % in 5 of the 8 that closed on nothing
# and in 1 of the 72 that lifted the laptop.
SHORT_TOP = 0.25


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
    z_top = lid["deck_z"]  # [src:measured] the shut laptop seen from above, put on the plane of its deck's top as measured from the side (the lid's own few mm left out)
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
    if L > 1.25 * 2 * lid["half_w"] + 0.02 or S_ > lid["depth"] + 0.04 or S_ < (1.0 - SHORT_TOP) * lid["depth"]:
        # the mask took in the stand under the laptop, or only part of the laptop: keep the outline measured on the open laptop
        # (the steadying hand held its front edge during the push)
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


def close_cap(ctx, quick):
    """Steps a closing of the fingers may take. On the laptop the fingers never come to rest (the reading creeps while they squeeze)
    and every closing ran to its cap of 14; the command is down after 3-5 steps. Learned time saver "fast2": the shorter caps."""
    return quick if float((ctx.mem.get("act") or {}).get("fast2", 0.0)) > 0.5 else 14  # [src:rl] steps a closing of the fingers on the laptop may take (round 5, time): development episodes


PINCH_AGAIN_UP = 0.025  # [src:hand-set] the hand rises this much (m) over its own height and the new place's before it goes back for the try again
TOUCH_IN = 0.04  # [src:hand-set] the touch on the laptop's top is this far (m) in from its front edge as measured, on the pinch's line
TOUCH_ABOVE = 0.05  # [src:hand-set] the hand comes over the touch place this high (m) above the pinch height, then goes down slowly
TOUCH_SLOW = 0.02  # [src:hand-set] the last part (m) before the guarded descent, already at the descent's speed (a descent started from rest reads the arm's own lag as contact)
TOUCH_TO_MID = 0.019  # [src:rl] the pinch goes this far (m) under the hand height a touch on the top gives: middle of the range (10-28 mm) over which the 10 pinches after a touch_probe held (seed 302 standard 0-9, 12-01; all 10 held)


def touch_approach(arms, arm, q, lap, z_ref):
    ey = np.asarray(lap["ey"], np.float64)
    R = pinch_R(ey)
    xy = np.asarray(lap["front"], np.float64) + np.asarray(lap["ex"], np.float64) * float(lap.get("dx", 0.0)) + ey * TOUCH_IN
    p_n, R_n = A.fk(arms, arm, q)
    hi = max(float(p_n[2]), float(z_ref) + TOUCH_ABOVE)
    return A.cart_traj(arms, arm, q, [(p_n, R_n), (np.r_[p_n[:2], hi], R_n), (np.r_[xy, hi], R)], ds=0.01, da=0.06)


def missed_before_pull(arms, q, plan, lap, height):
    point,rotation = A.fk(arms,0,q)
    actual = point + rotation[:,0]*TIP
    point,rotation = A.fk(arms,0,plan["pull"][0])
    planned = point + rotation[:,0]*TIP
    inward = float((planned[:2]-actual[:2])@lap["ey"])
    insertion = float((actual[:2]-lap["front"])@lap["ey"])
    # [src:calib] The pull would start with an inward jump exceeding a finger thickness,
    # while the closed tips are still outside the measured front.
    if insertion>=0. or inward<=calib.FINGER_THICK:
        return
    _,ok,_ = touch_approach(arms,0,q,lap,height)
    if ok:
        return {"inward": round(inward,4), "insertion": round(insertion,4)}


def touch_top(ctx, lap, z_ref, arm=0):
    """The pinching hand, flat with its fingers shut and pointing along the laptop's depth axis, comes down on the shut laptop's top
    TOUCH_IN in from the front edge until it is held up. -> the hand's (TCP) height at the touch, or None (nothing met down to the
    floor of the search, or no way there). The hand ends TOUCH_ABOVE over the touch."""
    R = pinch_R(np.asarray(lap["ey"],np.float64))
    t_over, ok, _ = touch_approach(ctx.arms, arm, ctx.q[arm], lap, z_ref)
    if not ok:
        return None
    yield from ctx.run({arm: Grip(None, 0.0, min_t=2, cap=8, ramp=0.3, what="touch_shut")}, "touch_shut")
    yield from ctx.run({arm: A.path_motion(t_over, 0.0, "touch_over")}, "touch_over")
    yield from A.settle(ctx, arm)
    p_o, R_o = A.fk(ctx.arms, arm, ctx.q[arm])
    t_slow, ok2, _ = A.cart_traj(ctx.arms, arm, ctx.q[arm], [(p_o, R_o), (p_o - np.array([0.0, 0.0, TOUCH_SLOW]), R_o)], ds=0.003)
    if ok2:
        yield from ctx.run({arm: A.path_motion(t_slow, 0.0, "touch_slow")}, "touch_slow")
    floor_z = max(TZ + 0.02, float(z_ref) - 0.10)  # [src:hand-set] the search goes down to 10 cm under the pinch height (a laptop that dropped off its stand), never into the table
    why, z = yield from S.lower_until_contact(ctx, arm, R, floor_z, 0.0, v=0.003, lag=0.003, use_reading=False, what="touch_top")  # [src:hand-set] slow guarded descent
    p_t, R_t = A.fk(ctx.arms, arm, ctx.q[arm])
    t_up, ok3, _ = A.cart_traj(ctx.arms, arm, ctx.q[arm], [(p_t, R_t), (p_t + np.array([0.0, 0.0, TOUCH_ABOVE]), R_t)], ds=0.01)
    if ok3:
        yield from ctx.run({arm: A.path_motion(t_up, 0.0, "touch_up")}, "touch_up")
    return float(z) if why == "held up" else None


def front_pinch(ctx, plan, g_open, probe=None):
    """The front-edge pinch from the place before the edge: in, close, pull, open, deeper, close again.
    -> (r1, r2) the first and last readings. An empty pinch can end at the first close."""
    yield from A.settle(ctx, 0)
    stopped = yield from ctx.run({0: A.path_motion(plan["in"], g_open, "lap_in", cap=A.cap_of(ctx))}, "lap_in", until=A.lag_guard(ctx, 0, 0.008 + act_of(ctx, "lap_guard")))
    yield from ctx.run({0: Grip(None, 0.0, min_t=4, cap=close_cap(ctx, 9), ramp=0.2, what="lap_close1")}, "lap_close1")  # [src:rl] the laptop's way to the stand (pinch, hand-over, carry, way down): speeds, tolerances, step caps and limits from development episodes of rounds 3-6
    r1 = float(ctx.grip[0])
    if probe is not None and stopped and str(stopped).startswith("blocked") and r1<EMPTY:
        seen = yield from ctx.call(missed_before_pull,ctx.arms,ctx.q[0].clone(),plan,*probe,pool="cpu")
        if seen is not None:
            ctx.note("laptop: empty outside front before inward pull",seen)
            return r1,r1
    yield from ctx.run({0: A.path_motion(plan["pull"], 0.0, "lap_pull", cap=A.cap_of(ctx))}, "lap_pull")
    yield from ctx.run({0: Grip(None, g_open, min_t=3, cap=10, ramp=0.25, what="lap_open1")}, "lap_open1")
    yield from A.settle(ctx, 0)
    yield from ctx.run({0: A.path_motion(plan["deep"], g_open, "lap_deep", cap=A.cap_of(ctx))}, "lap_deep", until=A.lag_guard(ctx, 0, 0.008 + act_of(ctx, "lap_guard")))
    yield from ctx.run({0: Grip(None, 0.0, min_t=4, cap=close_cap(ctx, 11), ramp=0.2, what="lap_close2")}, "lap_close2")  # [src:rl] the laptop's way to the stand (pinch, hand-over, carry, way down): speeds, tolerances, step caps and limits from development episodes of rounds 3-6
    yield from ctx.run({0: Hold(None, 0.0, n=3, what="lap_squeeze")}, "lap_squeeze")
    return r1, float(ctx.grip[0])


def act_of(ctx, key, default=0.0):
    """One number of this episode's corrections (see the main script); nothing set = 0."""
    a = ctx.mem.get("act") or {}
    return float(a.get(key, default))


def plan_anchor(arms, arm, q_now, lid, d1=0.012, back=0.07, dz=0.0):
    """The hand that holds the laptop still while the other one shuts its lid: flat, pointing forward, pinching the front edge where it
    sticks out over the stand (the left hand to the left of the middle: the other hand works on the lid's right part; the right hand,
    when the roles are swapped, to the right of it). -> dict or None."""
    ey = np.r_[lid["ey"], 0.0]
    ex = np.r_[lid["ex"], 0.0]
    z_mid = lid["deck_z"] - 0.003 + dz
    sgn = -1.0 if arm == 0 else 1.0
    for dx in (0.04 * sgn, 0.06 * sgn, 0.02 * sgn, 0.075 * sgn):  # [src:rl] steadying pinch: places tried along the front edge and the search's effort, development episodes of rounds 3 and 5 (judged by the pinch reading and the lid's truth)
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
            # seventh step (time): a place ANCHOR_UP above `pre` to come to first (see anchor), or None
            su = arms.solve(arm, A.T_(pre + np.array([0.0, 0.0, ANCHOR_UP])), A.T_(R), A.T_(sol[0]), seeds=16, iters=50)  # [src:rl] steadying pinch: places tried along the front edge and the search's effort, development episodes of rounds 3 and 5 (judged by the pinch reading and the lid's truth)
            return {"q_pre": sol[0], "in": t_in, "out": t_out, "dx": dx, "g": g, "q_up": su[0] if su[1] else None}
    return None


def anchor(ctx, arm, lid, until, on_hold=None, drag=None, on_drag=None):
    """Pinch the front edge, hold until until() is true, let go and back out. -> whether it held.
    drag (learned variant): a callable giving how far (m) to slide the held laptop to the robot's left (-x) once it is held, or None;
    on_drag(ok) is told when that is done."""
    plan = yield from ctx.call(plan_anchor, ctx.arms, arm, ctx.q.clone()[arm], lid, 0.012 + act_of(ctx, "anchor_dd"), 0.07, act_of(ctx, "anchor_dz"), pool="cpu")
    if plan is None:
        ctx.note("anchor: no plan")
        if on_hold is not None:
            on_hold()
        return False
    # stop = 1 (learned variant): the fingers stay shut and are only laid against the front edge, as a stop the laptop cannot slide
    # past while its lid is pushed. Nothing is squeezed: a pinch that catches the stand under the laptop as well blows the physics up,
    # and the pinch was empty most of the time anyway (what held the laptop then was this very stop).
    stop = act_of(ctx, "anchor_stop") > 0.5
    g_open = 0.0 if stop else calib.open_cmd(0.016 + act_of(ctx, "anchor_open"))
    m_pre = None
    if act_of(ctx, "anchor_up") > 0.5 and plan.get("q_up") is not None and ctx.arms.path_clear(arm, ctx.q[arm], plan["q_up"]):
        # learned time saver (seventh step): straight to a place ANCHOR_UP above the place before the front edge, then down to it.
        # Before: by way of the waiting pose whenever the straight joint path to the low place dips towards the table - always,
        # coming from the headphone stand (40-51 steps; this way about 25).
        m_pre = Chain([JointMove(plan["q_up"], g_open, v=0.18, tol=0.05, cap=60, what="anchor_pre"),  # [src:rl] steadying hand's moves (speed, tolerance, step caps, path steps): development episodes of rounds 3-5, judged by the pinch reading and the lid's truth
                       JointMove(plan["q_pre"], g_open, v=0.18, tol=0.015, cap=40, what="anchor_pre")], what="anchor_pre")
    if m_pre is None:
        m_pre = safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q_pre"], g_open, via=ctx.shell.q_wide[arm], v=0.18 if A.fast(ctx) else MOVE_V,  # [src:rl] steadying hand's moves (speed, tolerance, step caps, path steps): development episodes of rounds 3-5, judged by the pinch reading and the lid's truth
                                tol=0.015, cap=60, what="anchor_pre")
    yield from ctx.run({arm: m_pre}, "anchor_pre")
    yield from A.settle(ctx, arm)
    why = yield from ctx.run({arm: A.path_motion(plan["in"], g_open, "anchor_in", cap=A.cap_of(ctx))}, "anchor_in",
                             until=A.lag_guard(ctx, arm, 0.008 + act_of(ctx, "anchor_guard")))
    world = ctx.mem["W"]
    if not stop and "brace_before_grip" not in world:
        # [src:measured] Record the reached front edge immediately before closing the supporting gripper.
        world["brace_before_grip"] = (ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q))
    if stop:
        ctx.note("anchor", {"reading": round(float(ctx.grip[arm]), 3), "dx": plan["dx"], "stop": bool(why)})
        held = bool(why)
    else:
        # anchor_grip (learned): the command the steadying pinch closes to (0 = fully shut). The hand only has to stop the laptop
        # from sliding; shut hard on the deck's edge with the stand's front under the lower finger it has blown the physics up.
        yield from ctx.run({arm: Grip(None, max(0.0, act_of(ctx, "anchor_grip")), min_t=4, cap=close_cap(ctx, 10), ramp=0.2, what="anchor_close")}, "anchor_close")  # [src:rl] steadying hand's moves (speed, tolerance, step caps, path steps): development episodes of rounds 3-5, judged by the pinch reading and the lid's truth
        ctx.note("anchor", {"reading": round(float(ctx.grip[arm]), 3), "dx": plan["dx"]})
        held = float(ctx.grip[arm]) > EMPTY
    if on_hold is not None:
        on_hold()
    moved = False
    for _ in range(400):
        if until():
            break
        dx = drag() if drag is not None else None
        if dx and not moved:
            # slide the laptop to the left by the hold (the other hand's push has no plan where the laptop stands: the right arm does
            # not reach far enough round the open lid): slowly, the fingers as they are, then hold still again
            moved = True
            ok = held
            if ok:
                p_, R_ = A.fk(ctx.arms, arm, ctx.q[arm])
                t_d, ok, _ = A.cart_traj(ctx.arms, arm, ctx.q[arm], [(p_, R_), (p_ - np.array([float(dx), 0.0, 0.0]), R_)], ds=0.0025)  # [src:rl] steadying hand's moves (speed, tolerance, step caps, path steps): development episodes of rounds 3-5, judged by the pinch reading and the lid's truth
                if ok:
                    g_now = float(ctx.tg[arm])
                    yield from ctx.run({arm: A.path_motion(t_d, g_now, "anchor_drag", cap=A.cap_of(ctx))}, "anchor_drag")
                    yield from ctx.steps(3)
                    ok = float(ctx.grip[arm]) > EMPTY
            ctx.note("anchor drag", {"dx": round(float(dx), 3), "ok": bool(ok), "reading": round(float(ctx.grip[arm]), 3)})
            if on_drag is not None:
                on_drag(bool(ok))
            continue
        yield
    if moved:
        # the way out starts where the hand is now
        p_, R_ = A.fk(ctx.arms, arm, ctx.q[arm])
        ey_ = np.r_[lid["ey"], 0.0]
        t_o, ok_o, _ = A.cart_traj(ctx.arms, arm, ctx.q[arm], [(p_, R_), (p_ - ey_ * 0.07, R_)], ds=0.008)  # [src:rl] steadying hand's moves (speed, tolerance, step caps, path steps): development episodes of rounds 3-5, judged by the pinch reading and the lid's truth
        if ok_o:
            plan = dict(plan, out=t_o)
    if act_of(ctx, "anchor_exit") > 0.5:
        # learned variant: back out with the fingers as they are, open afterwards. The shut lid lies just over the upper finger:
        # opening the hand in place pries the lid 10 degrees open again (truth: 0.95 -> 0.87 in the very steps of this opening).
        g_now = float(ctx.tg[arm])
        yield from ctx.run({arm: A.path_motion(plan["out"], g_now, "anchor_out", cap=A.cap_of(ctx))}, "anchor_out")
        yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="anchor_open")}, "anchor_open")
        ctx.mem["anchor_out_done"] = True  # the hand stands open in front of the front edge
        return held
    yield from ctx.run({arm: Grip(None, g_open, min_t=3, cap=10, ramp=0.25, what="anchor_open")}, "anchor_open")
    yield from ctx.run({arm: A.path_motion(plan["out"], g_open, "anchor_out", cap=A.cap_of(ctx))}, "anchor_out")
    ctx.mem["anchor_out_done"] = True
    return held


def laptop_in_hand(lap, g2_tcp, R_pinch, d2, dz=0.0):
    """Laptop frame (4x4: x = width, y = front -> back, z = up, origin = front edge middle) relative to the left hand's TCP frame."""
    ex = np.r_[lap["ex"], 0.0]
    ey = np.r_[lap["ey"], 0.0]
    Rl = np.stack([ex, ey, np.cross(ex, ey)], 1)
    # the pinch was planned at the edge (dx along x from the middle); where the edge middle is relative to the TCP
    # dz: the pinch was put that far above the laptop's mid-plane on purpose (a correction; negative = below)
    o = np.asarray(g2_tcp) - ey * (d2 - TIP) - ex * lap.get("dx", 0.0) - np.array([0.0, 0.0, dz])
    T_l = np.eye(4)
    T_l[:3, :3], T_l[:3, 3] = Rl, o
    T_h = np.eye(4)
    T_h[:3, :3], T_h[:3, 3] = R_pinch, g2_tcp
    return np.linalg.inv(T_h) @ T_l


def plan_handover(arms, q_left, q_right, T_hl, depth, d_back, rack, dn=0.0, quick=False, high=0.0):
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
            g_mid = back_mid - ey * (d_back - TIP)
            # dn (learned): the taking hand stands this far off the laptop's mid-plane along its own closing axis, so that the
            # finger on the hand's +y side meets the laptop first (the other order ends in a one-sided hold that slips in the turn)
            g = g_mid + ez * dn
            pre = g + ey * 0.07
            sr = arms.solve(1, A.T_(pre), A.T_(Rr), A.T_(q_right), seeds=24, iters=50)
            if not sr[1]:
                continue
            t_in, ok1, _ = A.cart_traj(arms, 1, sr[0], [(pre, Rr), (g, Rr)], ds=0.005)
            if not ok1:
                continue
            ins = plan_insert(arms, t_in[-1], g, Rr, T_lap, rack, g_rel=g_mid, quick=quick)
            if ins is None:
                continue
            q_rhigh, r_in_high = None, None
            if high > 0.0:  # the taking hand's waiting place above `pre`, and its way down and in from there
                for h_ in (high, 0.75 * high):  # [src:rl] taking hand waits above the hand-over and comes down (round 5): step sizes from 18 development hand-overs
                    hi = pre + np.array([0.0, 0.0, h_])
                    sh_ = arms.solve(1, A.T_(hi), A.T_(Rr), A.T_(sr[0]), seeds=16, iters=50)  # [src:rl] taking hand waits above the hand-over and comes down (round 5): step sizes from 18 development hand-overs
                    if not sh_[1]:
                        continue
                    t_dn, okd, _ = A.cart_traj(arms, 1, sh_[0], [(hi, Rr), (pre, Rr)], ds=0.014)  # [src:rl] taking hand waits above the hand-over and comes down (round 5): step sizes from 18 development hand-overs
                    t_in2, oki, _ = A.cart_traj(arms, 1, t_dn[-1], [(pre, Rr), (g, Rr)], ds=0.005)
                    if okd and oki:
                        q_rhigh, r_in_high = sh_[0], list(t_dn) + list(t_in2)
                        break
            cost = abs(yaw) + 0.5 * np.linalg.norm(np.array([hx, hy, hz]) - np.array([-0.06, -0.22, 0.98]))
            if best is None or cost < best[0]:
                best = (cost, {"q_left": sol[0], "TL": TL, "T_lap": T_lap, "q_rpre": sr[0], "r_in": t_in, "g_r": g, "R_r": Rr, "ins": ins,
                               "q_rhigh": q_rhigh, "r_in_high": r_in_high})
        if best is not None:
            break
    return None if best is None else best[1]


def plan_insert(arms, q_from, g, Rr, T_lap, rack, above=0.05, g_rel=None, quick=False):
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
        rel = Rl.T @ ((g if g_rel is None else g_rel) - T_lap[:3, 3])  # once shut on it, the hand has the laptop in its middle
        # the lower edge's height over the table at the end of the carry (see EDGE_ABOVE) and at the end of the way down (the table)
        edge_app = float(rack.get("edge_app", float(rack["top"]) - TZ + above))
        tcp_above = np.array([rack["centre"][0], rack["centre"][1], TZ + edge_app]) + R2 @ rel
        tcp_low = np.array([rack["centre"][0], rack["centre"][1], TZ + EDGE_TABLE]) + R2 @ rel
        up = g + np.array([0.0, 0.0, 0.05])
        mid = 0.5 * (up + tcp_above) + np.array([0.0, 0.0, 0.06])
        traj, ok, _ = A.cart_traj(arms, 1, q_from, [(g, Rr), (up, Rr), (mid, A.slerp_R(Rr, Rh2, 0.5)), (tcp_above, Rh2)], ds=0.014 if quick else 0.01,
                                  da=0.07 if quick else 0.05)
        if not ok:
            continue
        if rack.get("top_seen", True):
            # quickly to just over the measured top, slowly from there (so that a touch stops the hand gently)
            tcp_mid = np.array([rack["centre"][0], rack["centre"][1], float(rack["top"]) + 0.008]) + R2 @ rel  # [src:rl] way down to the stand: margins and step sizes from round 5 development placings
            d1_, ok2a, _ = A.cart_traj(arms, 1, traj[-1], [(tcp_above, Rh2), (tcp_mid, Rh2)], ds=0.012 if quick else 0.008)  # [src:rl] way down to the stand: margins and step sizes from round 5 development placings
            d2_, ok2b, _ = A.cart_traj(arms, 1, d1_[-1], [(tcp_mid, Rh2), (tcp_low, Rh2)], ds=0.004 if quick else 0.0025)  # [src:rl] way down to the stand: margins and step sizes from round 5 development placings
            down, ok2 = list(d1_) + list(d2_), ok2a and ok2b
        else:
            # no top measured: quickly down to half the laptop's depth ([src:common-sense] a stand holds a laptop by less than half its
            # depth, else it could not be taken out again), slowly from there
            slow = rack.get("slow_from")
            tcp_mid = np.array([rack["centre"][0], rack["centre"][1], TZ + min(edge_app, float(slow) if slow is not None else 0.5 * edge_app)]) + R2 @ rel
            d1_, ok2a, _ = A.cart_traj(arms, 1, traj[-1], [(tcp_above, Rh2), (tcp_mid, Rh2)], ds=0.012 if quick else 0.008)  # [src:rl] as the measured-top case
            d2_, ok2b, _ = A.cart_traj(arms, 1, d1_[-1], [(tcp_mid, Rh2), (tcp_low, Rh2)], ds=0.004 if quick else 0.0025)  # [src:rl] as the measured-top case
            down, ok2 = list(d1_) + list(d2_), ok2a and ok2b
        if not ok2:
            continue
        cost = A.ang_between(Rr, Rh2)
        if best is None or cost < best[0]:
            best = (cost, {"carry": traj, "down": down, "R": Rh2, "above": tcp_above, "low": tcp_low, "s": s, "h_rel": float((R2 @ rel)[2])})
    return None if best is None else best[1]


def laptop_held_job(head, rgb, excl, prompts, z_top, ey0):
    """The shut laptop held out in the air, in the head image: its mask on the horizontal plane of its top face -> rectangle. The
    long side is its width (the giving hand's fingers hide part of the front edge, never the back edge); y takes the sense of ey0.
    -> dict(centre, ex, ey, width, depth, score) or None."""
    from ..seg import segmenter

    seg = segmenter()
    res = seg.many(rgb, list(prompts), 0.2, 200)
    best = None
    for p in prompts:
        sc, ms = res[p]
        for s_, m in zip(sc, ms):
            m = m & ~excl if excl is not None else m
            if m.sum() < 500:
                continue
            if best is None or s_ > best[0]:
                best = (float(s_), m)
    if best is None:
        return None
    P = head.mask_points_on_plane(best[1], z_top)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 50:
        return None
    c, L, S_, yaw = V.rect_of(P[:, :2])
    ex = np.array([math.cos(yaw), math.sin(yaw)])
    ey = np.array([-ex[1], ex[0]])
    if float(ey @ np.asarray(ey0, np.float64)) < 0:
        ex, ey = -ex, -ey
    return {"centre": c, "ex": ex, "ey": ey, "width": L, "depth": S_, "score": best[0]}


def take_look(ctx, W, ho, depth, rack):
    """The head camera's look at the laptop held out by the giving hand, before the taking hand comes in: where the laptop really
    lies (held by two fingers at its front edge it swings about them on the way here: against the plan it was turned by 12 degrees
    in the median and by 35 or more in a quarter of 125 hand-overs, its back edge's middle then centimetres from where the taking
    hand pinched). The taking hand's pinch - TAKE_HOLD in from the middle of the back edge that is seen, along the laptop's own
    depth - and its way to the stand are planned again for the laptop as seen.
    -> dict(r_in: the way to the pinch, g, R: the pinch, ins: the way to the stand) or None (the plan as it was)."""
    T_lap = np.asarray(ho["T_lap"], np.float64)
    ez = T_lap[:3, 2] / max(1e-9, float(np.linalg.norm(T_lap[:3, 2])))
    e = T_lap[:3, 1] / max(1e-9, float(np.linalg.norm(T_lap[:3, 1])))  # front -> back, as planned
    e2 = e[:2] / max(1e-9, float(np.linalg.norm(e[:2])))
    rgb = ctx.rgb("cam_head").copy()
    excl = robot_mask(ctx.head, ctx.arms, ctx.q)
    pl, _ = A.fk(ctx.arms, 0, ctx.q[0])
    seen = None
    try:
        seen = yield from ctx.call(laptop_held_job, ctx.head, rgb, excl, W["prompts"]["lap"], float(pl[2]) + 0.004, e2)  # [src:rl] head-camera look at the laptop held out (round 5): margins from 124 hand-overs of earlier held-out records used as development data
    except Exception as ex:  # a busy GPU: the plan stays as it was
        ctx.note("take look failed", repr(ex)[:100])
    W["take_yaw"] = None
    if seen is None:
        ctx.note("take look", None)
        return None
    back_plan = T_lap[:3, 3] + e * depth
    ey_s = np.asarray(seen["ey"], np.float64)
    back_xy = np.asarray(seen["centre"], np.float64) + ey_s * 0.5 * float(seen["depth"])
    yaw = math.degrees(math.atan2(float(e2[0] * ey_s[1] - e2[1] * ey_s[0]), float(e2 @ ey_s)))
    move = back_xy - back_plan[:2]
    # the look is believed only if what it shows has the size this laptop was measured with earlier in the same episode (the top look
    # at the shut laptop: W["closed"]), within SEEN_SIZE_TOL of it, and the recognition score is at least 0.5. (Rounds 5-6 used a
    # fixed window of laptop sizes here: removed by the user's ruling of 2026-11-17 on object dimensions.)
    lap_m = W.get("closed") or {}
    d_m, w_m = float(lap_m.get("depth") or depth), float(lap_m.get("width") or 0.0)
    size_ok = abs(float(seen["depth"]) - d_m) <= SEEN_SIZE_TOL * d_m and (w_m <= 0.0 or abs(float(seen["width"]) - w_m) <= SEEN_SIZE_TOL * w_m)
    ok = size_ok and float(seen["score"]) >= 0.5 \
        and abs(yaw) <= TAKE_LOOK_YAW and float(np.linalg.norm(move)) <= TAKE_LOOK_MAX
    info = {"along_mm": round(1000 * float(move @ e2), 1), "side_mm": round(1000 * float(move @ np.array([-e2[1], e2[0]])), 1), "yaw": round(yaw, 1),
            "w": round(float(seen["width"]), 3), "d": round(float(seen["depth"]), 3), "sam": round(float(seen["score"]), 2), "ok": bool(ok)}
    if not ok:
        ctx.note("take look", info)
        return None
    W["take_yaw"] = float(yaw)
    # the laptop as seen: level, at the planned height, its depth axis as seen
    ey3 = np.r_[ey_s, 0.0]
    ex3 = np.cross(ey3, ez)
    ex3 = ex3 / max(1e-9, float(np.linalg.norm(ex3)))
    ez3 = np.cross(ex3, ey3)
    back = np.r_[back_xy, back_plan[2]]
    T2 = np.eye(4)  # [src:rl] head-camera look at the laptop held out (round 5): margins from 124 hand-overs of earlier held-out records used as development data
    T2[:3, 0], T2[:3, 1], T2[:3, 2], T2[:3, 3] = ex3, ey3, ez3, back - ey3 * depth
    _, RLh = A.fk(ctx.arms, 0, ctx.q[0])
    tip_l = pl + RLh[:, 0] * TIP
    d_left = float((back - tip_l) @ ey3)  # the giving hand's fingertips: this far from the back edge along the laptop's depth
    hold = float(np.clip(min(TAKE_HOLD, d_left - TAKE_GAP), TAKE_MIN, TAKE_HOLD))
    got = yield from ctx.call(plan_take_seen, ctx.arms, ctx.q.clone()[1], T2, back, yaw, rack, hold, act_of(ctx, "take_dn"),
                              A.fast(ctx) and act_of(ctx, "carry_slow") < 0.5, pool="cpu")
    info.update({"left_tip_mm": round(1000 * d_left), "hold_mm": round(1000 * hold),
                 "plan": None if got is None else {"off_deg": got["off"], "steps": len(got["r_in"])}})
    if got is not None:
        got["ins"]["hold"] = hold
    ctx.note("take look", info)
    return got


def plan_take_seen(arms, q_right, T2, back, yaw_deg, rack, hold=TAKE_HOLD, dn=0.0, quick=False):
    """The taking hand's pinch for the laptop as seen (T2: its frame, back: the middle of its back edge, yaw_deg: its turn against
    the plan). The hand comes in along the laptop's own depth where the arm can; where it cannot (a laptop turned 30 degrees and
    more), along a direction turned back towards the planned one in steps of 10 degrees - still through the middle of the back edge
    that is seen, the fingertips `hold` in. Its way to the stand is planned for the laptop as seen, whatever the hand's direction.
    -> dict(r_in, g, R, ins, off: degrees between the hand's direction and the laptop's depth) or None."""
    ey3, ez3 = T2[:3, 1], T2[:3, 2]
    p_, R_ = A.fk(arms, 1, q_right)
    sgn = -1.0 if yaw_deg > 0 else 1.0  # turning the hand's direction back towards the plan
    offs = [0.0] + [v for v in (10.0, 20.0, 30.0, 40.0, 50.0) if v < abs(yaw_deg) + 5.0]  # [src:rl] the take planned for the laptop as seen (round 5): approach offsets and step sizes from development hand-overs
    for off in offs:
        a3 = A.rodrigues(np.array([0.0, 0.0, 1.0]), math.radians(sgn * off)) @ (-ey3)  # the hand's approach direction (into the laptop)
        Rr = A.hand_R(a3, ez3)
        g_mid = back + a3 * (hold - TIP)
        g1 = g_mid + ez3 * dn
        pre = g1 - a3 * 0.07  # [src:rl] the take planned for the laptop as seen (round 5): approach offsets and step sizes from development hand-overs
        h_ = float(p_[2] - pre[2])
        if h_ > 0.03:  # [src:rl] the take planned for the laptop as seen (round 5): approach offsets and step sizes from development hand-overs
            # the hand waits above (take_high): level over to above the place behind the back edge that is seen, straight down, in
            t_a, ok_a, _ = A.cart_traj(arms, 1, q_right, [(p_, R_), (pre + np.array([0.0, 0.0, h_]), Rr), (pre, Rr)], ds=0.014 if not quick else 0.02, da=0.06)  # [src:rl] the take planned for the laptop as seen (round 5): approach offsets and step sizes from development hand-overs
            t_b, ok_b, _ = A.cart_traj(arms, 1, t_a[-1], [(pre, Rr), (g1, Rr)], ds=0.007, da=0.06)
            t_s, ok_s = list(t_a) + list(t_b), ok_a and ok_b
        else:
            if abs(yaw_deg) < 10.0 and off == 0.0 and float(np.linalg.norm((pre - p_)[:2])) < 0.03:  # [src:rl] the take planned for the laptop as seen (round 5): approach offsets and step sizes from development hand-overs
                pts = [(p_, R_), (g1, Rr)]  # nearly as planned: straight in from where the hand waits
            else:
                # back a little along its own fingers first (the laptop's corner may be near), round to the new line, in
                pts = [(p_, R_), (p_ - R_[:, 0] * 0.03, R_), (pre, Rr), (g1, Rr)]  # [src:rl] the take planned for the laptop as seen (round 5): approach offsets and step sizes from development hand-overs
            t_s, ok_s, _ = A.cart_traj(arms, 1, q_right, pts, ds=0.007, da=0.06)
        if not ok_s:
            continue
        ins = plan_insert(arms, t_s[-1], g1, Rr, T2, rack, 0.05, g_mid, quick)  # [src:rl] the take planned for the laptop as seen (round 5): approach offsets and step sizes from development hand-overs
        if ins is None:
            continue
        return {"r_in": t_s, "g": g1, "R": Rr, "ins": ins, "off": off}
    return None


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
    ctx.note("laptop now", {"front": _f(lap["front"]), "w": round(lap["width"], 3), "d": round(lap["depth"], 3), "ey": _f(lap["ey"], 2)})
    # the shut laptop's depth as measured from above in this episode; where that differs from the depth of its deck measured while
    # it stood open (the side look's profile) by more than DEPTH_AGREE, the deck's is taken. (V4R clipped it to a fixed 9-16 cm.)
    d_open = float(lid.get("depth") or lap["depth"])
    depth = float(lap["depth"]) if abs(float(lap["depth"]) - d_open) <= DEPTH_AGREE * d_open else d_open
    top_h = float(rack["top"]) - TZ  # the stand's top over the table as measured in this episode
    seen = top_h > TOP_SEEN
    apps = [top_h + EDGE_ABOVE] if seen else [max(f * depth, EDGE_ABOVE) for f in APP_LADDER]
    rack = dict(rack, top_seen=seen, edge_app=apps[0], slow_from=None if seen else 0.5 * depth)
    # [src:measured] A just-observed closed face supplies its height as well as the two horizontal coordinates of its front.
    grasp_plane = lap.get("measured_cover_top", lid["deck_z"])
    z_mid = grasp_plane + act_of(ctx, "lap_dz")
    if "measured_cover_top" in lap:
        ctx.note("laptop: pinch at observed surface", {"deck": round(lid["deck_z"],4), "surface": round(grasp_plane,4), "target": round(z_mid,4)})
    d1, pull, d2 = 0.012, 0.04, 0.045
    plan = yield from ctx.call(plan_front, ctx.arms, 0, ctx.q.clone()[0], lap, z_mid, d1, pull, d2, pool="cpu")
    if plan is None:
        ctx.note("laptop: no front plan")
        return False
    lap["dx"] = plan["dx"]
    g_open = calib.open_cmd(0.018)
    # fast: the right hand, still over the laptop from its top look, goes back to its waiting pose during this move
    m_left = None
    if act_of(ctx, "left_stay") > 0.5:
        # learned time saver (seventh step): the hand has stayed a few cm in front of the front edge ("left_stay"); it goes to its
        # place before the edge in a straight line. (A joint move between two poses this low is judged to dip towards the table and
        # went by way of the waiting pose: 38-50 steps instead of the 32 it took from the waiting pose itself.)
        p_now, R_now = A.fk(ctx.arms, 0, ctx.q[0])
        p_pre, R_pre = A.fk(ctx.arms, 0, plan["q_pre"])
        if float(np.linalg.norm(p_pre - p_now)) < 0.20:  # [src:rl] the laptop's way to the stand (pinch, hand-over, carry, way down): speeds, tolerances, step caps and limits from development episodes of rounds 3-6
            t_near, ok_near, _ = A.cart_traj(ctx.arms, 0, ctx.q[0], [(p_now, R_now), (p_pre, R_pre)], ds=0.012, da=0.06)
            if ok_near and float((t_near[-1] - plan["q_pre"]).abs().max()) < 0.25:  # [src:rl] the laptop's way to the stand (pinch, hand-over, carry, way down): speeds, tolerances, step caps and limits from development episodes of rounds 3-6
                m_left = Chain([A.path_motion(t_near, g_open, "lap_pre", cap=2),
                                JointMove(plan["q_pre"], g_open, v=0.18, tol=0.015, cap=30, what="lap_pre")], what="lap_pre")  # [src:rl] the laptop's way to the stand (pinch, hand-over, carry, way down): speeds, tolerances, step caps and limits from development episodes of rounds 3-6
    if m_left is None:
        m_left = safe_joint_move(ctx.arms, 0, ctx.q[0], plan["q_pre"], g_open, via=ctx.shell.q_wide[0], v=0.18 if A.fast(ctx) else MOVE_V, tol=0.015, cap=60,  # [src:rl] the laptop's way to the stand (pinch, hand-over, carry, way down): speeds, tolerances, step caps and limits from development episodes of rounds 3-6
                                 what="lap_pre")
    pre = {0: m_left}
    if W.get("right_not_back"):
        pre[1] = JointMove(ctx.shell.q_wide[1], 1.0, v=MOVE_V, tol=0.03, cap=60, what="retreat")
        W["right_not_back"] = False
    yield from ctx.run(pre, "lap_pre")
    probe = (lap,z_mid) if act_of(ctx,"pinch_touch")>.5 else None
    r1, r2 = yield from front_pinch(ctx, plan, g_open, probe=probe)
    if r2 < EMPTY and act_of(ctx, "pinch_touch") > 0.5:
        # push100 (p_laptop): an empty pinch is not the end of the laptop. Truth of the empty pinches (scoring version's records,
        # development labels only): the fingers had come in too high (the lower one rode over the laptop's top) or the laptop was not
        # where its height was measured (it had slid or dropped during the lid's push); held pinches close within a few mm of one
        # height. A blind lower try was stopped by the laptop's stand in 7 of 9 (12-01). So the hand first touches the laptop's top and
        # pinches again at the height that touch gives.
        yield from ctx.run({0: Grip(None, g_open, min_t=2, cap=8, ramp=0.3, what="lap_open_r")}, "lap_open_r")
        z_t = yield from touch_top(ctx, lap, z_mid)
        ctx.note("laptop pinch: empty, touched the top", {"z_touch": None if z_t is None else round(z_t, 4), "z_mid": round(float(z_mid), 4), "r1": round(r1, 3)})
        if z_t is not None:
            plan_r = yield from ctx.call(plan_front, ctx.arms, 0, ctx.q.clone()[0], lap, z_t - TOUCH_TO_MID, d1, pull, d2, pool="cpu")
            if plan_r is None:
                ctx.note("laptop pinch: no plan for the try again")
            else:
                p_n, R_n = A.fk(ctx.arms, 0, ctx.q[0])
                p_pre, R_pre = A.fk(ctx.arms, 0, plan_r["q_pre"])
                hi = max(float(p_n[2]), float(p_pre[2])) + PINCH_AGAIN_UP
                way = [(p_n, R_n), (np.r_[p_pre[:2], hi], R_pre), (p_pre, R_pre)]
                t_back, ok_b, _ = A.cart_traj(ctx.arms, 0, ctx.q[0], way, ds=0.01, da=0.06)
                if ok_b:
                    yield from ctx.run({0: A.path_motion(t_back, g_open, "lap_back_r")}, "lap_back_r")
                    yield from ctx.run({0: JointMove(plan_r["q_pre"], g_open, v=MOVE_V, tol=0.012, cap=20, what="lap_pre_r")}, "lap_pre_r")  # [src:hand-set] settle onto the planned pre-pinch pose
                else:
                    yield from ctx.run({0: safe_joint_move(ctx.arms, 0, ctx.q[0], plan_r["q_pre"], g_open, via=ctx.shell.q_wide[0], v=MOVE_V, tol=0.015, cap=60,  # [src:hand-set] as the first way to the front edge
                                                           what="lap_pre_r")}, "lap_pre_r")
                plan = plan_r
                r1, r2 = yield from front_pinch(ctx, plan, g_open)
    ctx.note("laptop pinch", {"r1": round(r1, 3), "r2": round(r2, 3)})
    if r2 < EMPTY:
        yield from ctx.run({0: Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="lap_open")}, "lap_open")
        ctx.result["laptop"] = "missed"
        return False
    yield from ctx.run({0: A.path_motion(plan["lift"], 0.0, "lap_lift")}, "lap_lift")
    T_hl = laptop_in_hand(lap, plan["g2"], plan["R"], d2, act_of(ctx, "lap_dz"))
    ho = None
    for k_app, e_app in enumerate(apps):  # the highest carry end the hands can reach (no top measured: see APP_LADDER)
        rack = dict(rack, edge_app=e_app)
        ho = yield from ctx.call(plan_handover, ctx.arms, ctx.q.clone()[0], ctx.q.clone()[1], T_hl, depth, D_BACK, rack, act_of(ctx, "take_dn"),
                                 A.fast(ctx) and act_of(ctx, "carry_slow") < 0.5, TAKE_HIGH if act_of(ctx, "take_high") > 0.5 else 0.0, pool="cpu")
        if ho is not None:
            if k_app:
                ctx.note("carry end lowered", {"edge": round(e_app, 3), "depth": round(depth, 3)})
            break
    if ho is None:
        ctx.note("laptop: no handover plan")
        ctx.result["laptop"] = "no handover plan"
        return False
    p, R = A.fk(ctx.arms, 0, ctx.q[0])
    t_ho, ok, _ = A.cart_traj(ctx.arms, 0, ctx.q[0], [(p, R), (ho["TL"][:3, 3], ho["TL"][:3, :3])], ds=0.013 if A.fast(ctx) else 0.01, da=0.065 if A.fast(ctx) else 0.05)
    m_left = A.path_motion(t_ho, 0.0, "lap_present") if ok else JointMove(ho["q_left"], 0.0, v=0.08, tol=0.015, cap=60, what="lap_present")
    wait_high = ho.get("q_rhigh") is not None
    m_right = safe_joint_move(ctx.arms, 1, ctx.q[1], ho["q_rhigh"] if wait_high else ho["q_rpre"], 1.0, via=ctx.shell.q_wide[1], v=MOVE_V, tol=0.015, cap=60,  # [src:rl] the laptop's way to the stand (pinch, hand-over, carry, way down): speeds, tolerances, step caps and limits from development episodes of rounds 3-6
                              what="take_pre")
    yield from ctx.run({0: m_left, 1: m_right}, "present")
    if float(ctx.grip[0]) < EMPTY:
        ctx.note("laptop: lost on the way")
        ctx.result["laptop"] = "lost"
        return False
    yield from A.settle(ctx, 1)
    Rr_, g_ = ho["R_r"], ho["g_r"]
    ins, r_in0 = ho["ins"], (ho["r_in_high"] if wait_high else ho["r_in"])
    if act_of(ctx, "take_look") > 0.5:
        got = yield from take_look(ctx, W, ho, depth, rack)
        if got is not None:
            ins, r_in0, g_, Rr_ = got["ins"], got["r_in"], got["g"], got["R"]
    r_in = r_in0
    yield from ctx.run({1: A.path_motion(r_in, 1.0, "take_in", cap=A.cap_of(ctx))}, "take_in", until=A.lag_guard(ctx, 1, 0.008 + act_of(ctx, "lap_guard")))  # [src:rl] the laptop's way to the stand (pinch, hand-over, carry, way down): speeds, tolerances, step caps and limits from development episodes of rounds 3-6
    yield from ctx.run({1: Grip(None, 0.0, min_t=4, cap=close_cap(ctx, 11), ramp=0.2, what="take_close")}, "take_close")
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
    t_out, ok, _ = A.cart_traj(ctx.arms, 0, ctx.q[0], [(p, R), (out, R)], ds=0.012 if A.fast(ctx) else 0.006)
    wait_n = CARRY_WAIT
    if not ok and act_of(ctx, "carry_early") > 0.5:
        # seventh step: at the hold-out pose the arm cannot follow the whole 8 cm of this way out (its inverse kinematics gives up
        # after ~6 cm: in the fifth step's episodes the overlap below never ran, 0 of 42 carries). The fingertips are GIVE_CLEAR in
        # over the laptop's front edge: the carry may start once the path has taken them that far back, if it gets that far.
        back = [float((p - A.fk(ctx.arms, 0, q_)[0]) @ R[:, 0]) for q_ in t_out]
        far = [i for i, b in enumerate(back) if b >= GIVE_CLEAR]
        if far:
            ok, wait_n = True, max(CARRY_WAIT, far[0] + 2)
        ctx.note("give back", {"reach_mm": round(1000 * max(back)) if back else 0, "wait": wait_n if far else None})
    if float((ctx.mem.get("act") or {}).get("fast2", 0.0)) > 0.5 and ok:
        # learned time saver: the carry starts while the giving hand is still on its way out - CARRY_WAIT steps after it began to
        # back out along its fingers (by then its fingertips, 4.5 cm in over the laptop's front edge, are clear of the laptop; the
        # carry begins with a rise). Before: the 18 steps of that way out first.
        hold_q = [ctx.tq[1].clone() for _ in range(wait_n)]
        yield from ctx.run({0: Chain([A.path_motion(t_out, 1.0, "give_back", cap=A.cap_of(ctx)),
                                      JointMove(ctx.shell.q_wide[0], 1.0, v=MOVE_V, tol=0.03, cap=60, what="left_away")], what="give_back"),  # [src:rl] the laptop's way to the stand (pinch, hand-over, carry, way down): speeds, tolerances, step caps and limits from development episodes of rounds 3-6
                            1: A.path_motion(hold_q + list(ins["carry"]), 0.0, "carry")}, "carry")
    else:
        yield from ctx.run({0: A.path_motion(t_out, 1.0, "give_back", cap=A.cap_of(ctx))}, "give_back")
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

    down = ins["down"]
    v = np.zeros(3)
    why = yield from ctx.run({1: A.path_motion(down, 0.0, "insert")}, "insert", until=stuck)
    p, _ = A.fk(ctx.arms, 1, ctx.q[1])
    ctx.note("inserted", {"why": why, "tcp_z": round(p[2] - TZ, 4), "planned_low": round(ins["low"][2] - TZ, 4)})
    h_rel = float(ins.get("h_rel", 0.0))

    def edge_now():
        p_, _ = A.fk(ctx.arms, 1, ctx.q[1])
        return float(p_[2] - h_rel - TZ)

    h1 = edge_now()
    tried = [("down", why, round(h1, 3))]
    if why and act_of(ctx, "seat") > 1.5 and not (seen and h1 < top_h - TOUCH_STEP) and h1 > EDGE_TABLE + TOUCH_STEP:
        # met something not clearly below a measured top: it may be a wall's top. Feel across for a lower surface. (A touch this close
        # to the table is the floor: a stand's walls are not that low. [src:common-sense])
        ya = ins["R"][:, 1].copy()
        ya[2] = 0.0
        ya = ya / max(1e-9, float(np.linalg.norm(ya)))
        p1, R1 = A.fk(ctx.arms, 1, ctx.q[1])
        lower, in_slot = None, False
        for d_across in SEAT_ACROSS:
            p_, R_ = A.fk(ctx.arms, 1, ctx.q[1])
            up_ = np.array([p_[0], p_[1], max(float(p_[2]), float(p1[2])) + TOUCH_UP])  # up from the first touch, not from a lower try
            tgt = p1 + ya * d_across
            pts = [(p_, R_), (up_, ins["R"]), (np.array([tgt[0], tgt[1], up_[2]]), ins["R"]), (np.array([tgt[0], tgt[1], TZ + EDGE_TABLE + h_rel]), ins["R"])]
            t_d, ok_s, _ = A.cart_traj(ctx.arms, 1, ctx.q[1], pts, ds=0.003)  # [src:rl] the tries' step size, as the seat of rounds 3-5
            if not ok_s:
                tried.append((round(1000 * d_across), "no path"))
                continue
            w_s = yield from ctx.run({1: A.path_motion(t_d, 0.0, "seat", cap=min(3, A.cap_of(ctx)))}, "seat", until=stuck)
            h2 = edge_now()
            tried.append((round(1000 * d_across), w_s, round(h2, 3)))
            if w_s and h2 > h1 + 0.5 * TOUCH_UP:
                in_slot = True  # raised and blocked on the way across: walls on both sides - it was in the slot
                break
            if h2 < h1 - TOUCH_STEP:
                lower = h2  # clearly below the first touch (a floor, or down to the table without meeting one): the slot
                break
        if lower is None:
            # nowhere lower (or blocked across): the first place was the slot already - back there and down to the touch
            p_, R_ = A.fk(ctx.arms, 1, ctx.q[1])
            up_ = np.array([p_[0], p_[1], max(float(p_[2]), float(p1[2])) + TOUCH_UP])
            pts = [(p_, R_), (up_, ins["R"]), (np.array([p1[0], p1[1], up_[2]]), ins["R"]), (np.array([p1[0], p1[1], TZ + EDGE_TABLE + h_rel]), ins["R"])]
            t_d, ok_s, _ = A.cart_traj(ctx.arms, 1, ctx.q[1], pts, ds=0.003)  # [src:rl] as above
            if ok_s:
                w_s = yield from ctx.run({1: A.path_motion(t_d, 0.0, "seat", cap=min(3, A.cap_of(ctx)))}, "seat", until=stuck)
                tried.append(("back", w_s, round(edge_now(), 3)))
    ctx.note("seat", {"top": round(top_h, 3), "seen": bool(seen), "tries": tried})
    yield from ctx.run({1: Grip(None, 1.0, min_t=4, cap=12, ramp=0.15, what="release")}, "release")
    yield from ctx.steps(3)
    p, R = A.fk(ctx.arms, 1, ctx.q[1])
    t_up, ok, _ = A.cart_traj(ctx.arms, 1, ctx.q[1], [(p, R), (p + np.array([0.0, 0.0, 0.06 if A.fast(ctx) else 0.10]), R)], ds=0.015 if A.fast(ctx) else 0.01)
    yield from ctx.run({1: A.path_motion(t_up, 1.0, "rise")}, "rise")
    ctx.result["laptop"] = "placed"
    return True
