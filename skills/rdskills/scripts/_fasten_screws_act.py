"""Doing for scripts/fasten_screws.py (its private helper): close wrist looks, taking a nut, putting it on a rod's end, screwing it down
(a ratchet with joint 6), relays between the arms, and the two arms' shared state (work points kept apart).

Measured quantities only (see _fasten_screws_see.py). Motion constants are planner choices, not scene facts.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .. import calib
from .. import objects as O
from .. import skills as S
from ..hull import View
from ..motion import Grip, Hold, JointMove, Line, safe_joint_move
from . import _fasten_screws_plan as P
from . import _fasten_screws_see as V
from ._fasten_screws_twist import Twist, twist_window

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
SEP = 0.17  # two hands never work closer than this (horizontal, between their work points): the hand's cross beam is 17 cm wide
TURN = math.radians(float(os.environ.get("FS_TURN_DEG", 1440)))  # how far each nut is turned down (four turns: a nut well on)
# how the hand's height goes while turning: "stay" (the nut slides down between the fingers as the thread pulls it: held-out s101,
# 1440 deg gave 13.3 mm deep, 0.3 mm off-axis, 0.1 deg tilt whether the hand stayed, sank 1.5 or 3 mm per turn or yielded; so no
# pitch is needed) | "follow" (the hand yields downwards, Twist(follow=True))
HEIGHT_RULE = os.environ.get("FS_TWIST_HEIGHT", "stay")
W_TWIST, W_BACK = 0.2, 0.5  # rad per control step turning the nut / turning back open
ROD_PROMPTS = ("bolt", "screw")
NUT_PROMPTS = ("hex nut", "nut")
BUDGET = 1900 - 60  # control steps the script keeps for itself (both hands must be home with open fingers at the end)


def _np(x):
    return x.detach().cpu().numpy().astype(np.float64) if hasattr(x, "detach") else np.asarray(x, dtype=np.float64)


def tcp(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    return _np(p), R


class State:
    """What both arms' sub-scripts share."""

    def __init__(self, jobs, parts):
        self.jobs, self.parts = jobs, parts
        self.work = {0: None, 1: None}  # each arm's claimed work point (x, y) while it works low
        self.delivered = {}  # job k -> (x, y) where the giver set the nut down (the taker looks there)
        self.gave_up = set()  # jobs whose nut will not come
        self.done = {}  # job k -> result string


# ---------------------------------------------------------------------- shared places


def claim_point(ctx, st, arm, xy, max_steps=600):
    """Wait until the other hand's work point is SEP away from xy (or it has none), then take xy. -> whether it got it."""
    xy = np.asarray(xy, dtype=np.float64)[:2]
    for _ in range(max_steps):
        o = st.work[1 - arm]
        if o is None or float(np.hypot(*(o - xy))) >= SEP:
            st.work[arm] = xy
            return True
        yield
    return False


def free_point(st, arm):
    st.work[arm] = None


def away(ctx, arm, grip=1.0):
    """Hand up and out of the middle (the observation pose): where an idle or waiting arm goes."""
    if float((ctx.q[arm] - ctx.shell.q_wide[arm]).abs().max()) > 0.05:
        yield from ctx.run({arm: JointMove(ctx.shell.q_wide[arm], grip, v=0.14, tol=0.03, cap=60, what="away")}, "away")


# ---------------------------------------------------------------------- looks


def look(ctx, arm, plan, what):
    """Move arm's wrist camera to a planned view and take the picture. -> (cam, rgb, self mask)."""
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], float(ctx.tg[arm]), via=ctx.shell.q_wide[arm], v=0.14, tol=0.012,
                                             cap=50, what=what)}, what)
    yield from ctx.steps(2)
    cam = ctx.wrist_cam(arm)
    rgb = ctx.rgb(WR[arm]).copy()
    return cam, rgb, S.wrist_self_mask(ctx, arm)


def _rod_view_job(cam, rgb, xy0, h_guess, lab, self_mask):
    m, info = V.wrist_mask(cam, rgb, ROD_PROMPTS + NUT_PROMPTS, (xy0[0], xy0[1], TZ + 0.5 * h_guess), 0.05, self_mask, lab)
    if m is None:
        return None, None, info
    line = V.axis_line_best(cam, m, info.pop("single", m), xy0, TZ, TZ + h_guess, unknown=self_mask)
    if line is None:
        return None, m, info
    info["line"] = line[2]
    return line[:2], m, info


def _top_of(cam, mask, xy, zs=None):
    """Height of the top of a vertical thing at axis xy seen in `mask`: the mask pixel highest above the table along the axis's image
    (each pixel's ray meets the vertical line through xy where it passes closest)."""
    vs, us = np.nonzero(mask)
    if len(us) < 20:
        return None
    d = cam.rays(us + 0.5, vs + 0.5)
    C = cam.pos
    dxy = d[:, :2]
    t = ((np.asarray(xy) - C[:2]) @ dxy.T) / np.maximum((dxy * dxy).sum(1), 1e-12)
    P = C + d * t[:, None]
    miss = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1])
    near = miss < 0.012  # rays that pass the axis within the shank's radius or so
    if near.sum() < 10:
        return None
    return float(np.percentile(P[near, 2], 99.0))


def end_height(tops, floor=None):
    """A standing rod's end height from the tops of its silhouettes in several views. A silhouette that takes in something else
    (the hand behind it, another thing) reads too high, almost never too low, so the lowest reading is the one to trust; a reading
    below `floor` is not this rod's at all (a view that caught a lying nut instead) and is left out."""
    ok = [h for h in tops if floor is None or h > floor]
    return float(min(ok)) if ok else float(np.median(tops))


def measure_rod(ctx, arm, rod, obstacles=None, floor=None):
    """The rod's axis (x, y) and the height of its end from two low wrist views about 65-95 deg apart in azimuth (the first one is the
    low look that measured the part, when it gave a line). Updates rod.xy / rod.h / rod.src. -> whether it was measured.
    floor: table height below which a top reading cannot be this rod's (see end_height)."""
    target = np.array([rod.xy[0], rod.xy[1], TZ + 0.03])
    lines, masks, used = [], [], []
    if rod.info.get("line1") is not None:
        lines.append(rod.info["line1"])
        masks.append(rod.info["view1"])
        used.append(rod.info["az1"])
    h_guess = max(0.03, min(0.12, rod.h if rod.h > 0.02 else 0.05))
    while len(lines) < 2 and len(used) < 3:
        if not used:
            az = (0.0, 20.0, -20.0, 40.0)
        else:
            a0 = used[0]
            az = tuple(a for a in (a0 + 80.0, a0 - 80.0, a0 + 65.0, a0 - 65.0, a0 + 95.0, a0 - 95.0) if -110.0 <= a <= 110.0)
        plan = ctx.rig.plan_look(arm, target, ctx.q[arm], dists=(0.22, 0.26, 0.19), elevs_deg=(22.0, 30.0, 15.0), azims_deg=az, obstacles=obstacles)
        if plan is None:
            ctx.note("rod look: no view", az)
            break
        used.append(plan["azim"])
        cam, rgb, sm = yield from look(ctx, arm, plan, "look_rod")
        line, m, info = yield from ctx.call(_rod_view_job, cam, rgb, rod.xy.copy(), h_guess, rod.lab, sm)
        info.update(azim=plan["azim"], elev=plan["elev"], dist=plan["dist"])
        ctx.note("rod view", info)
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "rod", "arm": arm})
        if line is not None:
            lines.append(line)
            masks.append((cam, m))
    xy, info = V.axis_xy(lines)
    if xy is None:
        ctx.note("rod axis: not measured", info)
        return False
    hs = [h for h in (_top_of(cam, m, xy) for cam, m in masks) if h is not None]
    if hs:
        rod.h = end_height(hs, floor) - TZ
        rod.info["tops"] = [float(h - TZ) for h in hs]
    ctx.note("rod axis", [round(float(xy[0]), 4), round(float(xy[1]), 4)], "moved_mm", round(1000 * float(np.hypot(*(xy - rod.xy))), 1), info,
             "top", [round(h - TZ, 4) for h in hs])
    rod.xy, rod.src = np.asarray(xy, dtype=np.float64), "axis"
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": rod.xy})
    return True


def _nut_view_job(cam, rgb, xy0, h, lab, self_mask):
    m, info = V.wrist_mask(cam, rgb, NUT_PROMPTS, (xy0[0], xy0[1], TZ + 0.5 * h), 0.045, self_mask, lab)
    info.pop("single", None)
    if m is None:
        return None, info
    fit = V.nut_fit(cam, m, self_mask, h, xy0)
    if fit is not None:
        info.update(iou=fit["iou"], af=round(fit["af"], 4))
    return fit, info


def measure_nut(ctx, arm, nut, obstacles=None, h=None):
    """A near top-down wrist view of the nut, the hexagonal prism fitted to its mask: centre, flat heading, width across flats.
    Updates nut.xy / yaw / short (= across flats) / src. -> whether it was measured."""
    h = nut.h if h is None else h
    target = np.array([nut.xy[0], nut.xy[1], TZ + h])
    fit = None
    for heights in ((0.15, 0.18, 0.13, 0.21), (0.19, 0.22, 0.17)):  # a second try from higher up if the first view gave no good fit
        plan = ctx.rig.plan_top_look(arm, target, ctx.q[arm], heights=heights, obstacles=obstacles)
        if plan is None:
            ctx.note("nut look: no view", heights)
            continue
        cam, rgb, sm = yield from look(ctx, arm, plan, "look_nut")
        fit, info = yield from ctx.call(_nut_view_job, cam, rgb, nut.xy.copy(), h, nut.lab, sm)
        ctx.note("nut view", info)
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "nut", "arm": arm})
        if fit is not None and fit["iou"] >= 0.85 and float(np.hypot(*(fit["xy"] - nut.xy))) <= 0.03:
            break
        ctx.note("nut fit rejected", None if fit is None else {"iou": fit["iou"], "moved_mm": round(1000 * float(np.hypot(*(fit["xy"] - nut.xy))), 1)})
        fit = None
    if fit is None:
        return False
    ctx.note("nut fit", [round(float(fit["xy"][0]), 4), round(float(fit["xy"][1]), 4)], "yaw", round(math.degrees(fit["yaw"]), 1), "af", round(fit["af"], 4),
             "iou", fit["iou"], "moved_mm", round(1000 * float(np.hypot(*(fit["xy"] - nut.xy))), 1))
    nut.xy, nut.yaw, nut.short, nut.src = fit["xy"], fit["yaw"], fit["af"], "top_fit"
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": nut.xy, "theta": nut.yaw})
    return True


def _low_view_job(cam, rgb, head, head_mask, xy0, lab, self_mask, prompts=ROD_PROMPTS + NUT_PROMPTS, threshold=0.1):
    """One low wrist view of a part: its mask (SAM 3; the whole of a same-coloured thing preferred over a piece of it, e.g. a screw's
    head), the visual hull with the head view (height, footprint) and the silhouette's symmetry line (a standing thing's axis)."""
    m, info = V.wrist_mask(cam, rgb, prompts, (xy0[0], xy0[1], TZ + 0.02), 0.05, self_mask, lab, threshold=threshold)
    if m is None:
        return None, None, None, info
    single = info.get("single", m)
    views = [View(head, head_mask, None, dilate=1, name="head"),
             View(cam, m, self_mask, dilate=2, name="low", unknown_near=0.07, truncated=bool(info.get("border")))]
    est = O.from_views(views, res=0.002, guess_height=0.05)
    if not est.ok:
        info.pop("single", None)
        return None, None, m, info
    info.update(h=round(float(est.height), 4), seen=est.height_seen, size=[round(float(v), 4) for v in est.size])
    info.pop("single", None)
    line = V.axis_line_best(cam, m, single, np.array(est.centre), TZ, TZ + max(0.01, float(est.height)), unknown=self_mask)
    if line is not None:
        info["line"] = line[2]
    return est, (None if line is None else line[:2]), m, info


def measure_low(ctx, arm, part, obstacles=None, again=False):
    """One low wrist view of a part (with its head mask): its height, footprint and centre from the visual hull; for a standing thing
    also the first line of its axis (kept in part.info for measure_rod). again=True: a second opinion from other sides with the
    screw words only and a lower SAM threshold (a screw seen as only its hex head looks like a nut). -> whether it was measured."""
    target = np.array([part.xy[0], part.xy[1], TZ + 0.02])
    est = None
    tries = (((0.0, 20.0, -20.0, 40.0, -40.0), (0.24, 0.28, 0.21)), ((45.0, 60.0, -45.0, 30.0), (0.26, 0.3)), ((0.0, 30.0, -30.0), (0.32, 0.36)))
    kw = {}
    if again:  # other sides than the first look, screw words first
        tries = (((60.0, -60.0, 75.0, 45.0), (0.24, 0.28)), ((30.0, -30.0, 90.0), (0.3, 0.34)))
        kw = {"prompts": ROD_PROMPTS, "threshold": 0.05}
    for azims, dists in tries:  # another side / farther if a look saw nothing or cut the thing off
        plan = ctx.rig.plan_look(arm, target, ctx.q[arm], dists=dists, elevs_deg=(25.0, 32.0, 18.0), azims_deg=azims, obstacles=obstacles)
        if plan is None:
            ctx.note("low look: no view", azims)
            continue
        cam, rgb, sm = yield from look(ctx, arm, plan, "look_low")
        est, line, m, info = yield from ctx.call(_low_view_job, cam, rgb, ctx.head, part.mask, part.xy.copy(), part.lab, sm, **kw)
        info.update(azim=plan["azim"], elev=plan["elev"])
        ctx.note("low view", info)
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "low", "arm": arm})
        if est is not None and est.height_seen >= 1.0:
            break
    if est is None or est.height_seen < 1.0:
        return False
    if again and float(est.height) <= part.h:
        return False  # no taller silhouette from the other side: keep the first measurement
    part.h, part.long, part.short = float(est.height), float(est.size[0]), float(est.size[1])
    part.xy = np.array(est.centre, dtype=np.float64)
    part.src = "low"
    part.info.update(line1=line, view1=(cam, m), az1=plan["azim"])
    if ctx.shell.hook:
        ctx.shell.hook("estimate", ctx, {"est": est, "found": part})
    return True


# ---------------------------------------------------------------------- take a nut, put it down / on a rod


def take_nut(ctx, arm, nut, plan, open_cmd):
    """Pre-grasp, straight down, close across the flats, straight up to the carry height. -> gripper reading (0 = missed)."""
    arms = ctx.arms
    yield from ctx.run({arm: safe_joint_move(arms, arm, ctx.q[arm], plan["q_pre"], open_cmd, via=ctx.shell.q_wide[arm], v=0.14, tol=0.015, cap=70,
                                             what="to_pre")}, "to_pre")
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], plan["pre"], plan["g"], plan["R"], open_cmd, v=0.012, v_end=0.005, end_len=0.02, cap=0,
                                  what="down")}, "down")
    yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.25, what="close")}, "close")
    yield from ctx.run({arm: Hold(None, 0.0, n=2, what="squeeze")}, "squeeze")
    r = float(ctx.grip[arm])
    ctx.note("nut grip", round(r, 3))
    return r


def carry(ctx, arm, plan, legs=("lift", "carry", "lower"), close=0.0):
    """The planned straight legs (up, across, down) with the nut in the hand. -> False if the nut left the hand on the way."""
    arms = ctx.arms
    pts = {"lift": (plan["g"], plan["up"]), "carry": (plan["up"], plan["over"]), "lower": (plan["over"], plan["dest"])}
    ref = float(ctx.grip[arm])

    def lost():
        return "lost" if ref > 0.1 and float(ctx.grip[arm]) < 0.05 else None

    for name in legs:
        p0, p1 = pts[name]
        if name == "lift":
            p0 = tcp(ctx, arm)[0]
        why = yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p0, p1, plan["R"], close, v=0.014 if name != "lower" else 0.008, eased=name == "carry",
                                            cap=0, what=name)}, name, until=lost)
        if why:
            ctx.note("carry: nut lost during", name)
            return False
    return True


def put_down(ctx, arm, plan, open_cmd, nut_h):
    """Lower the nut slowly until its bottom is just above the calibrated table top, let go, rise. (Lowering until the arm is held up
    does not work here: the nut slides up between the fingers before the arm feels the table: held-out s101 layout 8.)"""
    arms = ctx.arms
    p, _ = tcp(ctx, arm)
    low = np.array([p[0], p[1], TZ + 0.0015 + P.grip_offset(nut_h)])
    if p[2] > low[2]:
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, low, plan["R"], 0.0, v=0.004, cap=0, what="set_down")}, "set_down")
    yield from ctx.run({arm: Grip(None, open_cmd, min_t=3, cap=10, ramp=0.2, what="let_go")}, "let_go")
    yield from ctx.steps(2)
    p, _ = tcp(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0, 0, 0.06]), plan["R"], open_cmd, v=0.014, cap=0, what="rise")}, "rise")


def screw(ctx, arm, rod, nut, plan, st, act=None):
    """At the rod: the nut (bottom DROP_ABOVE over the rod's end) is let go and drops onto the thread start; the hand goes down around
    it, grips, and turns it clockwise (seen from above) in strokes of the joint-6 window, re-gripping in between, until TURN.
    act: one correction for this screw, decided before it starts (every key optional; none = the uncorrected motion):
      seat (m)    added to the height at which the hand grips the dropped nut (negative = lower on the nut),
      sink (m)    the hand goes this much lower at every re-grip (the nut has gone down the thread),
      lead (m)    the hand goes down this much per full turn while it turns the nut,
      press (m)   the hand goes down this much once, after gripping the dropped nut and before the first stroke,
      open (m)    the fingers open this much wider when they let the nut drop,
      turn (deg)  added to the total turn,
      stroke (deg) the longest single stroke (a multiple of 60; default: the whole joint-6 window),
      w (rad/step) the turning speed.
    -> dict(turned, strokes, sink)."""
    act = act or {}
    arms = ctx.arms
    R = plan["R"]
    off = P.grip_offset(nut.h)
    seat_z = rod.top - P.SEAT + off + float(act.get("seat", 0.0))
    sink, lead, press = float(act.get("sink", 0.0)), float(act.get("lead", 0.0)), float(act.get("press", 0.0))
    total = TURN + math.radians(float(act.get("turn", 0.0)))
    stroke = math.radians(float(act.get("stroke", 360.0)))
    w_tw = float(act.get("w", W_TWIST))
    half = 0.5 * nut.short / math.cos(math.pi / 6)  # the nut's corner radius (measured width across flats)
    drop_open = calib.open_cmd(half + 0.002 + float(act.get("open", 0.0)))
    turn_open = calib.open_cmd(half + 0.007)
    yield from ctx.run({arm: Grip(None, drop_open, min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(6)
    p, _ = tcp(ctx, arm)
    seat = np.array([rod.xy[0], rod.xy[1], seat_z])
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, seat, R, drop_open, v=0.004, cap=0, what="to_seat")}, "to_seat")
    yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.25, what="close")}, "close")
    yield from ctx.run({arm: Hold(None, 0.0, n=2, what="squeeze")}, "squeeze")
    r0 = float(ctx.grip[arm])
    pc, _ = arms.fk(arm, ctx.tq[arm])
    pa, _ = arms.fk(arm, ctx.q[arm])
    sag = float(pc[2] - pa[2])
    ctx.note("seat grip", round(r0, 3), "sag_mm", round(1000 * sag, 2))
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "seated"})
    z = seat_z - press
    turned, strokes = 0.0, 0
    readings = [round(r0, 3)]
    while turned < total - 1e-3 and ctx.t < BUDGET - 70:
        j6 = float(ctx.q[arm][5])
        lo, hi = twist_window(j6, 6)
        ang = min(hi - j6, total - turned, stroke)
        if ang >= 0.2:
            tw = Twist(arms, arm, ctx.q[arm], rod.xy, z, ang, lead, 0.0, w=w_tw, follow=HEIGHT_RULE == "follow", sag=sag, z_floor=seat_z - 0.04, what="twist")
            yield from ctx.run({arm: tw}, "twist")
            turned += ang
            strokes += 1
            z = tw.z_cmd
        if turned >= total - 1e-3:
            break
        yield from ctx.run({arm: Grip(None, turn_open, min_t=2, cap=8, ramp=0.3, what="open")}, "open")
        j6 = float(ctx.q[arm][5])
        lo, hi = twist_window(j6, 6)
        z -= sink
        yield from ctx.run({arm: Twist(arms, arm, ctx.q[arm], rod.xy, z, lo - j6, 0.0, turn_open, w=W_BACK, ease=2, what="back")}, "back")
        yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=12, ramp=0.3, what="close")}, "close")
        yield from ctx.run({arm: Hold(None, 0.0, n=1, what="squeeze")}, "squeeze")
        readings.append(round(float(ctx.grip[arm]), 3))
    yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=10, ramp=0.3, what="release")}, "release")
    p, _ = tcp(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0, 0, 0.07]), R, 1.0, v=0.014, cap=0, what="rise")}, "rise")
    res = {"turned_deg": round(math.degrees(turned)), "strokes": strokes, "sink_mm": round(1000 * (seat_z - z), 1)}
    ctx.note("screwed", res, "grips", readings)
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "screwed"})
    return res
