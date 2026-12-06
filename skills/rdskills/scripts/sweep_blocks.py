"""'Pick up the <brush>, hand it over to the <left|right> hand, then use the <dustpan> to sweep the <things>.'

The manner of the official human demonstrations: the hand that is not to end up with the brush takes it by its neck and hangs it
handle down; the other hand takes the handle (handover.handover_hanging) and turns the brush over so that it hangs working part
down (tooluse.turn_over). The first hand then takes the dustpan by its handle, puts it beside the small things with its mouth
towards them and keeps hold of it, and the brush sweeps the things sideways into it.

How the brush is used (version 2, after watching the demonstrations again for the sweep itself): there the brush lies level in a
hand that points straight down, its working part on the FAR side of the hand, bristles on the table, and it is pushed sideways,
along the hand's closing axis, in many short strokes without ever being carried high. So here: once the brush hangs from the hand,
the hand turns half round the vertical (the working side then faces the robot), lays the brush down away from the robot
(tooluse.plan_sweep_laid) and from then on never lifts it (tooluse.plan_drag_laid): each strip of things is pushed up to the
dustpan's mouth, slanted towards the two lines that lead into it, the brush goes back along the same strip and slides along its
own axis to the next one; then both lines are pushed deep into the dustpan. With the working part beyond the hand, the hand works
near the robot (it reaches every strip), passes the dustpan outside its near side wall, and strips are taken from the near one
outwards so that the hand's own track is always over table that was swept before.

Version 3 (the sweep itself, see _sweep): the strokes are version 2's, one at a time, each changed by a small learned correction
(_sweep_blocks_actor: at present only faster strokes); the looks during the sweep use the robot's self-mask as it is, not grown
(things left beside the brush head were masked away with the hand), without what is seen at the hand itself; and after version 2's
schedule of looks the sweep goes on looking and sweeping while there is time.

Why the brush is not held rigidly: a two-finger pinch is a hinge about its closing axis, so a long tool takes the attitude gravity
and the table give it; see the notes in handover.py and tooluse.py. Everything is measured in the episode: the brush's handle,
neck and working side from its visual hull (tooluse.analyse), the dustpan's handle and body (tooluse.handle_and_body), the small
things from the head image before anything is moved (later an arm is in the way).
"""

import dataclasses
import math
import os

import numpy as np
import torch

from .. import calib, grasp as G, handover as HO, objects as O, skills as S, tooluse as TU
from . import _sweep_blocks_drag as DR
from ..ground import phrase_prompts, script
from ..cameras import robot_mask
from ..kin import hand_rot
from ..motion import Grip, JointMove, Line, Path

TZ = calib.TABLE_Z
AGAIN = os.environ.get("RDSK_SWEEP_AGAIN", "1") == "1"  # a second, faster push along both lines into the dustpan (held-out: 17/31 things inside against 5/31 without)
DEPTH = float(os.environ.get("RDSK_SWEEP_DEPTH", "0.015"))  # how far past the measured mouth the working edge goes (m)
# Development switch, off: after the strokes the brush stays just before the mouth and the dustpan is pushed this far (m) towards it,
# twice. Held-out (8 layouts, 0.045): no gain; the brush does not hold the things back (they slip under it and are pushed along by
# the dustpan's edge) and the things already inside slide 1-7 cm deeper. Kept for a slower / shorter trial.
SCOOP = float(os.environ.get("RDSK_SWEEP_SCOOP", "0.0"))
RELOOK = os.environ.get("RDSK_SWEEP_RELOOK", "0") == "1"  # development: look at the dustpan again once it is placed and move the lines to where it really lies
# Development switches of the third round (off: the behaviour above). CHOKE: once the dustpan is placed, the brush hand lets the
# laid brush settle, goes along it and takes it again right over its working part (tooluse.plan_choke_laid): there the hand can
# press the edge down, so a thing that stops at the dustpan's front edge is pushed over it, not ridden over. SQUARE: the placed
# dustpan is looked at again from the head and the lines go to where its mouth really is (it is not turned: see below).
# The pads of a pinch turn a flat-sided handle flush between them as they close. Held-out, simulator truth (8 placed dustpans of
# 8): the dustpan lay turned about the vertical by exactly the angle between the hand's closing axis and the handle's normal
# (-20, 0 or +10 deg: grasp candidates come in steps), which is what put its mouth up to 5 cm to one side of the lines. So the
# turn on the way is planned from how the handle lies in the hand AFTER closing (its normal = the closing axis). 0 = as before.
FLUSH = os.environ.get("RDSK_SWEEP_FLUSH", "1") == "1"
# CHOKE is OFF by default: no net gain on held-out yet (0 of 22 twice, 23/62 and 18/57 things inside, against 24/62 without).
# What works and what still fails is in the notes (where the pinch lands on the head decides whether the brush is held stiffly;
# things get round the near end of the row and are then raked by the trailing handle).
CHOKE = os.environ.get("RDSK_SWEEP_CHOKE", "0") == "1"
SQUARE = os.environ.get("RDSK_SWEEP_SQUARE", "1") == "1"
DEPTH_C = float(os.environ.get("RDSK_SWEEP_DEPTH_C", "0.02"))  # CHOKE: how far past the measured mouth the pressed edge goes (things do not slide on: pushed, not hit)
PRESS_C = float(os.environ.get("RDSK_SWEEP_PRESS_C", "0.002"))  # CHOKE: how far the hand goes down from where it closed on the working part
# CHOKE: how high over the table the edge is carried into the dustpan. A pressed, rigidly held edge does not ride up the front edge
# of the dustpan's floor by itself: carried 1 mm over the table it wedged under it and pushed the dustpan back 1-4 cm (held-out).
RISE_C = float(os.environ.get("RDSK_SWEEP_RISE_C", "0.008"))
# CHOKE: how far below the point just inside the working part's back the hand closes. Held-out: the pinch holds the brush stiffly
# only on the thick back of its head (reading >= 0.20: the brush stayed upright in 24 of 26 episodes); on the thinner part below
# it (reading 0.15-0.199) the brush rolled about its own axis in 17 of 20 and pushed almost nothing. With 0.006 that happened
# in 12 of 32 episodes, with 0.012 in 8 of 14: lower is worse. Higher (0 or less) is untried.
GRIP_DROP = float(os.environ.get("RDSK_SWEEP_GRIP_DROP", "0.006"))
IN_STEP = float(os.environ.get("RDSK_SWEEP_IN_STEP", "0.008"))  # m per control step of the FIRST push along each line into the dustpan (development: 0.016 = as fast as the second)
# As the official demonstrations sweep (see _sweep_blocks_drag): on a push into the dustpan the hand is rolled about the brush's
# own axis so that the bristles trail (TILT, degrees), and held PRESS (m) below where the edge just touches the table.
TILT = math.radians(float(os.environ.get("RDSK_SWEEP_TILT", "0")))
PRESS = float(os.environ.get("RDSK_SWEEP_PRESS", "0.003"))
AGAIN_STEP = float(os.environ.get("RDSK_SWEEP_AGAIN_STEP", "0.010"))  # m per control step of the second push along each line
# After the planned strokes the head camera looks again and what still lies outside the dustpan is swept in, at most this many
# times (the demonstrations: 11-16 short strokes an episode, each aimed at what is still out). 0 = no second look.
LOOKS = int(os.environ.get("RDSK_SWEEP_LOOKS", "2"))
T_LOOK = 870  # no new look after this control step (a stroke takes ~50 steps, and both hands still have to go home)
# A pinch holds a handle against turning about its closing axis by friction, about as strongly as the brush's own weight turns
# it. So once the working part has been lifted (it climbs the dustpan's front; a thing it is pushed against lifts it) it STAYS up
# and what comes next passes under it. Held-out, simulator truth: after the strokes the brush hung 4-22 deg nose up with its
# middle 1-4 cm higher than lying, and things stayed at the dustpan's front edge although the brush went 5 cm past it (22 of 50);
# it lay level in the one episode that succeeded. SETTLE: before the first stroke and after every push into the dustpan the
# fingers open a few mm, the brush stands on the table by itself (on its working part), and they close again where it stands.
SETTLE = os.environ.get("RDSK_SWEEP_SETTLE", "1") == "1"
# A brush that lies far from the giving hand can only be taken with the hand leaning over, and from such a grasp the hand cannot
# hang it out for the other one (held-out: 3 of 4 failed handovers; official episodes: 'handover failed' in 13 of 60). BRING: it
# is then taken as it can be taken, put down nearer the robot in front of that arm, looked at again and taken again.
BRING = os.environ.get("RDSK_SWEEP_BRING", "1") == "1"
# A strip of things beside the band the two lines take in is brought before the mouth on a slant of at most 13 deg (steeper, the
# things get round the end of the row), so it needs room before the dustpan: things 3 cm before the mouth but 10 cm to one side
# ended beside a side wall (held-out: 6 of 50 things). ROOM: the dustpan's place across is chosen, and its mouth is put as far from
# the nearest thing, so that every thing has that room; and a strip goes straight first and slants at the end of its stroke.
ROOM = os.environ.get("RDSK_SWEEP_ROOM", "1") == "1"
# In the official demonstrations every group of things is swept up to the dustpan's mouth and then pushed, in one to three short
# strokes, 5-10 cm past its front edge (hand positions from the recorded joints), i.e. a third to a half of the way to its back:
# things left on the front part of a dustpan's floor are not in it yet (held-out: things pushed only just past the edge came
# back out or stayed on it, 22 of 50). So the strokes into the dustpan are measured from its front edge as the head camera sees
# it once the dustpan is placed (the placed dustpan's outline; right to 3.5 mm in 5 of 5 against simulator truth, where the
# place planned from the shape estimate was 1.35 cm short), and the working edge goes past it by PAST x the measured length of
# the dustpan's body (kept between 4 and 7 cm). 0 = as before (RDSK_SWEEP_DEPTH past the planned mouth).
PAST = float(os.environ.get("RDSK_SWEEP_PAST", "0.4"))
TAN_SLANT = math.tan(math.radians(13.0))
# In the demonstrations a group of things that lies to one side of the dustpan is swept towards its mouth with the hand turned
# about the vertical (the recorded closing axis points up to 40 deg off the dustpan's direction), the row of bristles square to
# the stroke. Dragged askew instead, the row lets the things slide along it and round its end (held-out, simulator truth: 10 of
# 13 things that ended beside a side wall had left the row at its near end). TURN (degrees, 0 = off): the most the hand turns.
TURN = math.radians(float(os.environ.get("RDSK_SWEEP_TURN", "25")))
# Turned over where it was taken, the brush hangs from the fingers to 1-2 cm above the table, and on the way to the hand's own
# side it went through the small things (held-out, simulator truth: in 3 of 8 episodes things were dragged up to 18 cm from
# where they had been seen, and the strokes then went where they no longer were). LIFT (m): the hand first rises by this much.
LIFT = float(os.environ.get("RDSK_SWEEP_LIFT", "0.06"))
# As in the demonstrations (a long stroke up to the mouth, then on into the dustpan): with DIRECT every strip is pushed straight on
# past the dustpan's front edge and the brush comes back out along its own stroke; the two lines into the dustpan are then only
# the pass after the looks. Without it: all strips up to the mouth first, then both lines (as before).
DIRECT = os.environ.get("RDSK_SWEEP_DIRECT", "1") == "1"
# In the demonstrations the brush is lifted a few cm between strokes and set down again behind the next things. Dragged back
# along the table instead, it takes along whatever a stroke left behind it (held-out, simulator truth: things brought to the
# mouth were back 15 cm out after the next stroke's return). CARRY (m, with DIRECT; 0 = off): between strokes the hand is this
# much higher (the pinch holds the brush up, see SETTLE), goes straight to the start of the next stroke, comes down and lets the
# brush stand (SETTLE) before the stroke. OFF: held-out with 0.035, the lifted brush hung nose down and dragged things outwards
# on its way (14 of 75 things ended far from the dustpan, against 7 of 75 without); successes 10 of 21 against 8 of 21, the same
# within the noise. Without it the brush goes back along the table, over its own stroke.
CARRY = float(os.environ.get("RDSK_SWEEP_CARRY", "0"))


def _small_things(ctx, prompts, max_area=3000, area=((-0.42, 0.42), (-0.32, 0.15)), not_on=()):
    """Small things on the part of the table both hands work on (robot geometry): anything outside is not something to sweep (the
    detector also answers a generic prompt with bits of the robot's own base at the table's edge). not_on: head-image masks of
    other things (the brush, the dustpan): a detection lying mostly on one of them is a part of it, not a small thing."""
    founds = yield from S.see(ctx, prompts, threshold=0.3, max_area=max_area)
    P = []
    for f in founds:
        if any(float((f.mask & m).sum()) > 0.3 * float(f.mask.sum()) for m in not_on):
            continue
        p = np.nanmedian(ctx.head.mask_points_on_plane(f.mask, TZ + 0.01), 0)[:2]
        if area[0][0] <= p[0] <= area[0][1] and area[1][0] <= p[1] <= area[1][1]:
            P.append(p)
    return np.array(P).reshape(-1, 2)


def _dev_pose(ctx, xy):
    """Development only (the official evaluation has no hook, so this does nothing there): have the held-out harness log the true
    pose (with its turn about the vertical) of the movable thing nearest xy beside the script's own records."""
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": [float(xy[0]), float(xy[1])]})


def _pan_lies(ctx, prompts, mouth_x, side, half, grip_xy):
    """How a placed dustpan really lies, from the head image (carried in a pinch it turns about the pinched handle). Its outline on
    the table plane: the edge nearest the camera is the foot of its near side wall, seen where it stands (the far wall's top
    projects beyond its foot, so the outline's middle is not the dustpan's middle). A line through that edge gives the turn about
    the vertical; that edge plus the measured half width gives the middle of the mouth.
    -> dict(yaw_deg: the turn that is too much, y_mid: the mouth's middle across y now, y_mid_square: where it will be once the
    dustpan is turned back about grip_xy, ...) or None."""
    seen = yield from S.see(ctx, prompts, threshold=0.15)
    if not seen:
        return None
    P = np.asarray(ctx.head.mask_points_on_plane(seen[0].mask, TZ + 0.004), dtype=np.float64)
    P = P.reshape(len(P), -1)[:, :2]
    P = P[np.isfinite(P).all(1)]
    back = side * (mouth_x - P[:, 0])  # how far behind the planned mouth
    xs, ys = [], []
    for b0 in np.arange(0.005, 0.115, 0.01):
        m = (back >= b0) & (back < b0 + 0.01)
        if m.sum() >= 8:
            xs.append(float(P[m, 0].mean()))
            ys.append(float(np.percentile(P[m, 1], 4.0)))
    if len(xs) < 6:
        return {"n": len(xs)}
    xs, ys = np.array(xs), np.array(ys)
    sl = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs)) if abs(xs[j] - xs[i]) > 0.025]
    b = float(np.median(sl))
    a = float(np.median(ys - b * xs))
    yaw = math.atan(b)
    x_f = mouth_x - side * 0.03
    c = np.array([x_f, a + b * x_f + half / math.cos(yaw)])  # the middle of the mouth, a little behind its edge
    cs, sn = math.cos(-yaw), math.sin(-yaw)
    c2 = np.asarray(grip_xy, dtype=np.float64)[:2] + np.array([[cs, -sn], [sn, cs]]) @ (c - np.asarray(grip_xy, dtype=np.float64)[:2])
    mid = np.abs(P[:, 1] - c[1]) < 0.04
    front = float(side * np.percentile(side * P[mid, 0], 98.0)) if mid.sum() > 20 else None
    return {"n": len(xs), "yaw_deg": round(math.degrees(yaw), 1), "y_mid": round(float(c[1]), 4), "y_mid_square": round(float(c2[1]), 4),
            "y_mid0": round(float(np.median(ys[:5])) + half, 4),  # no slope: the near edge over the front 5 cm (bins run from the mouth back)
            "front_x": None if front is None else round(front, 3), "resid_mm": round(1000 * float(np.median(np.abs(ys - a - b * xs))), 1)}


def _flush_turn(R, axis_xy, yaw_now):
    """The angle (rad) by which a handle lying along axis_xy (at yaw_now) turns about the vertical when a hand with rotation R closes
    on it: flat pads leave it square to their closing axis."""
    yc = np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)[:2, 1]
    a = np.array([-yc[1], yc[0]])
    if float(np.linalg.norm(a)) < 1e-6:
        return 0.0
    if float(a @ np.asarray(axis_xy, dtype=np.float64)[:2]) < 0:
        a = -a
    return (math.atan2(a[1], a[0]) - yaw_now + math.pi) % (2 * math.pi) - math.pi


def _left_outside(ctx, small_p, brush_p, pan_p, mouth_x, side, tcp_xy, far_xy):
    """The small things that still lie outside the dustpan, from the head image with the arms where they are (see() masks the
    robot's own pixels by its model). Left out: detections on the dustpan's or the brush's pixels, what lies behind the mouth
    (inside the dustpan), and what lies on the line from the brush hand to the far end of the brush (the brush itself)."""
    pans = yield from S.see(ctx, pan_p, threshold=0.15)
    brs = yield from S.see(ctx, brush_p, threshold=0.08)
    P = yield from _small_things(ctx, small_p, not_on=[f.mask for f in pans[:1]] + [f.mask for f in brs[:1]])
    keep = []
    a, b = np.asarray(tcp_xy, dtype=np.float64)[:2], np.asarray(far_xy, dtype=np.float64)[:2]
    for p in P:
        t = float(np.clip((p - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-9), 0.0, 1.0))
        if side * (p[0] - mouth_x) > -0.005 and float(np.linalg.norm(p - (a + t * (b - a)))) > 0.024:
            keep.append(p)
    return np.array(keep).reshape(-1, 2)


def _nearer_spot(centre, axis_xy, things, pan_pts, giver_side):
    """Where to put a brush down (its middle), and turned by how much about the vertical from the direction axis_xy it lies in, so
    that the giving hand can take it from straight above: near the robot on that arm's side of the table (or just across its
    middle), clear of the small things and of the dustpan (points on the table). Of the free places the one nearest to straight in
    front of that arm, turned as little as possible. -> (xy, turn in rad) or None."""
    a0 = np.asarray(axis_xy, dtype=np.float64)[:2]
    a0 = a0 / max(float(np.linalg.norm(a0)), 1e-9)
    want = np.array([float(np.clip(giver_side * centre[0], 0.04, 0.26)) * giver_side, -0.13])
    best, best_d = None, 1e9
    for turn in (0.0, math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2):
        a = np.array([math.cos(turn) * a0[0] - math.sin(turn) * a0[1], math.sin(turn) * a0[0] + math.cos(turn) * a0[1]])
        for y in (-0.13, -0.17, -0.09, -0.21, -0.05):
            for u in np.arange(-0.10, 0.301, 0.05):  # across: from 10 cm beyond the table's middle to 30 cm on the arm's own side
                c = np.array([giver_side * u, y])
                seg = c[None, :] + np.linspace(-0.13, 0.13, 9)[:, None] * a[None, :]
                if float(np.abs(seg[:, 0]).max()) > 0.40 or float(seg[:, 1].min()) < -0.30 or float(seg[:, 1].max()) > 0.10:
                    continue
                if len(things) and float(np.min(np.linalg.norm(seg[:, None, :] - np.asarray(things)[None, :, :], axis=2))) < 0.05:
                    continue
                if len(pan_pts) and float(np.min(np.linalg.norm(seg[:, None, :] - np.asarray(pan_pts)[None, :, :], axis=2))) < 0.035:
                    continue
                d = float(np.linalg.norm(c - want)) + 0.05 * abs(turn)
                if d < best_d:
                    best, best_d = (c, turn), d
    return best


def _to_mouth(x_s, x_g, y0, target, side):
    """One strip's stroke up to the dustpan's mouth: the middle of the working edge from (x_s, y0), beyond the strip's things, to
    x_g before the mouth, as near across to `target` as the room allows. -> (pts, metres per step, yaws, y at the end); the legs
    back to (x_s, y0) are included. With TURN the row first goes straight (everything in the strip is before it), then the hand
    turns about the vertical and the last part goes on the diagonal, the row square to it; without, the stroke slants (ROOM:
    straight first, the slant at the end)."""
    D = abs(x_g - x_s)
    across = target - y0
    if TURN > 0 and abs(across) > 0.01 and D > 0.03:
        run = min(D, abs(across) / math.tan(TURN))  # the length (along x) of the diagonal
        y_e = y0 + float(np.clip(across, -math.tan(TURN) * run, math.tan(TURN) * run))
        x_b = x_g + side * run
        d = np.array([x_g - x_b, y_e - y0])
        d /= np.linalg.norm(d)
        psi = math.atan2(-side * d[1], -side * d[0])  # from the straight stroke's direction (-side, 0) to the diagonal's
        pts = [(x_s, y0), (x_b, y0), (x_b, y0), (x_g, y_e), (x_g, y_e), (x_b, y0), (x_s, y0)]
        return pts, [0.016, 0.012, 0.01, 0.010, 0.01, 0.022, 0.022], [0.0, 0.0, psi, psi, 0.0, 0.0, 0.0], y_e
    slant = TAN_SLANT * D
    y_e = y0 + float(np.clip(across, -slant, slant))
    run = abs(across) / TAN_SLANT
    if ROOM and 0.01 < run < D - 0.01:
        x_b = x_g + side * run
        return [(x_s, y0), (x_b, y0), (x_g, y_e), (x_b, y0), (x_s, y0)], [0.016, 0.012, 0.008, 0.022, 0.022], [0.0] * 5, y_e
    return [(x_s, y0), (x_g, y_e), (x_s, y0)], [0.016, 0.010, 0.022], [0.0] * 3, y_e


def _bring(ctx, held, est, axis_xy, things, pan_mask, giver_side, brush_p):
    """Put the held brush down nearer the robot, in front of the giving arm (see BRING), and look for it again from the observation
    pose. -> its detections ([] if it is not found again), or None if there is no free place for it."""
    pan_pts = np.asarray(ctx.head.mask_points_on_plane(pan_mask, TZ + 0.01), dtype=np.float64)
    pan_pts = pan_pts.reshape(len(pan_pts), -1)[:, :2]
    pan_pts = pan_pts[np.isfinite(pan_pts).all(1)][::7]
    spot = _nearer_spot(est.centre[:2], axis_xy, things, pan_pts, giver_side)
    ctx.note("brush brought nearer", None if spot is None else {"to": np.round(spot[0], 3).tolist(), "turned_deg": round(math.degrees(spot[1]), 0)})
    if spot is None:
        return None
    yield from S.transport(ctx, held, spot[0], TZ + 0.07, TZ + 0.003, ref_xy=np.asarray(est.centre[:2], dtype=np.float64), dyaw=spot[1])
    yield from S.observe_pose(ctx)
    found = yield from S.see(ctx, brush_p, threshold=0.08)
    yield from S.scene(ctx)
    return found


def _clear_start(x_s, y0, known, half_row, side, x_max=0.44):
    """Where a stroke may start (the brush is set down there): x_s moved further out, 4 cm at a time, while a known thing lies under
    where the row would come down."""
    for _ in range(3):
        under = [q for q in known if abs(q[0] - x_s) < 0.035 and abs(q[1] - y0) < half_row + 0.03]
        if not under or abs(x_s) + 0.04 > x_max:
            break
        x_s = x_s + side * 0.04
    return x_s


def _one_stroke(ctx, arm, tool, R_v, R_s, side, start, fwd, into_xy, out_xy, t_cut, settle, tag):
    """One stroke as in the demonstrations: the brush is carried to `start` (the hand CARRY higher: over whatever lies on the
    way), set down there and let stand (SETTLE), pushed along fwd = (points, metres per step, yaws) up to the dustpan's mouth, on
    into the dustpan to into_xy, and drawn back out to out_xy on the table. -> True if all of it was made in time."""
    p_h, _ = ctx.arms.fk(arm, ctx.q[arm])
    p_h = np.asarray(p_h.cpu().numpy() if hasattr(p_h, "cpu") else p_h, dtype=np.float64)
    cur = p_h[:2] + (R_v @ tool.edge)[:2]
    n, info, whole = yield from _drag(ctx, arm, tool, R_v, R_s, [tuple(cur), tuple(start), tuple(start)], [0.01, 0.024, 0.01], [False] * 3, side, t_cut,
                                      carried=[True, True, False])
    if not whole or n < 3:
        ctx.note("stroke not started", {"tag": tag, **info})
        return False
    if settle and ctx.t < t_cut - 15:
        yield from _settle(ctx, arm, tag)
    P = [tuple(q) for q in fwd[0]] + [tuple(into_xy), tuple(out_xy)]
    n, info, whole = yield from _drag(ctx, arm, tool, R_v, R_s, P, list(fwd[1]) + [IN_STEP, 0.02], [False] * len(fwd[0]) + [True, False], side, t_cut,
                                      yaws=list(fwd[2]) + [0.0, 0.0])
    ctx.note("stroke made", {"tag": tag, "start": np.round(start, 3).tolist(), "pts": np.round(np.array(P), 3).tolist(), **info})
    return bool(whole and n == len(P))


def _settle(ctx, arm, tag=None):
    """Let the laid brush stand on the table by itself for a moment, then take it again where it stands (see SETTLE)."""
    r0 = float(ctx.grip[arm])
    yield from ctx.run({arm: Grip(None, min(1.0, r0 + 0.27), min_t=3, cap=8, ramp=0.12, what="brush_settle")}, "brush_settle")
    if ctx.shell.hook and tag:
        ctx.shell.hook("all", ctx, {"tag": tag + "_open"})
    yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=12, ramp=0.06, what="brush_take")}, "brush_take")
    ctx.note("brush settled", {"reading_before": round(r0, 3), "reading": round(float(ctx.grip[arm]), 3)})
    if ctx.shell.hook and tag:
        ctx.shell.hook("all", ctx, {"tag": tag})


def _drag(ctx, arm, tool, R_v, R_s, pts, steps, into, side, t_cut, press_legs=None, plain=False, yaws=None, carried=None, press_up=None, lim=0.06):
    """Plan one dragged path of the laid brush and run what fits before control step t_cut. pts / steps / into, per leg: where the
    middle of the working edge goes, metres per control step, whether the leg is a push into the dustpan (made with the hand rolled
    and pressed down when TILT / PRESS say so; it rolls and comes upright in place, before and after; if that is out of reach
    somewhere, the whole path is made upright). press_legs: per-leg presses for a brush held on its working part.
    lim: the largest joint step per control step the path is made with (rad; the planners' own value is 0.06).
    -> (legs completed, info, whether all that was planned fitted before t_cut)."""
    q_now = ctx.q[arm].clone()
    P = [np.array(q) for q in pts]
    turned = yaws is not None and any(abs(y) > 1e-6 for y in yaws)
    rolled = not (TILT == 0.0 and PRESS == 0.003)
    up = [(-CARRY if (carried is not None and carried[i]) else 0.003) for i in range(len(P))]  # per leg: on the table, or carried over it
    if press_up is not None:  # the caller's own press per leg (m below 'the edge just touches the table')
        up = [float(v) for v in press_up]
    lifted = any(u < 0 for u in up) or press_up is not None
    if plain or press_legs is not None or not (rolled or turned or lifted):
        path, legs, info = yield from ctx.call(TU.plan_drag_laid, ctx.arms, arm, q_now, tool, R_v, R_s, P, steps, 0.003 if press_legs is None else press_legs, lim=lim, pool="cpu")
    else:
        back = np.array([side, 0.0])  # from the dustpan towards the small things: where the trailing edge lies from the handle
        legs_r, owner = [], []
        for i, (q_, st_, in_) in enumerate(zip(P, steps, into)):
            yw = float(yaws[i]) if yaws is not None else 0.0
            if in_ and i > 0 and rolled:
                legs_r += [(P[i - 1], 0.01, PRESS, TILT, yw), (q_, st_, PRESS, TILT, yw), (q_, 0.01, 0.003, 0.0, yw)]
                owner += [i, i, i]
            else:
                legs_r.append((q_, st_, up[i], 0.0, yw))
                owner.append(i)
        path, n_r, info = yield from ctx.call(DR.plan_drag, ctx.arms, arm, q_now, tool, R_v, R_s, legs_r, back, lim=lim, pool="cpu")
        legs = len(P) if n_r == len(legs_r) else owner[n_r]
        info = {**info, "rolled_deg": round(math.degrees(TILT), 1) if rolled else 0.0, "turned": bool(turned)}
        if n_r < len(legs_r):
            path0, legs0, info0 = yield from ctx.call(TU.plan_drag_laid, ctx.arms, arm, q_now, tool, R_v, R_s, P, steps, up if lifted else 0.003, lim=lim, pool="cpu")
            if legs0 > legs:
                path, legs, info = path0, legs0, {**info0, "rolled_deg": 0.0, "turned": False, "turned_why": info.get("why")}
    whole = False
    if path:
        whole = ctx.t + len(path) <= t_cut
        if not whole:  # no time for all of it: keep what fits (home still has to be reached)
            path = path[:max(0, t_cut - ctx.t)]
        if path:
            yield from ctx.run({arm: Path(path, 0.0, settle_tol=0.02, cap=6, what="sweep")}, "sweep")
    return legs, info, whole


def _strips(things, width, near_first=True):
    """Group the things into strips across y no wider than `width` -> [index lists], the strip nearest the robot first (or last)."""
    order = np.argsort(things[:, 1])
    strips, cur = [], [order[0]]
    for i in order[1:]:
        if things[i, 1] - things[cur[0], 1] <= width:
            cur.append(i)
        else:
            strips.append(cur)
            cur = [i]
    strips.append(cur)
    return strips if near_first else strips[::-1]


@script(r"pick up the (?P<brush>[^,]+?), hand it over to the (?P<hand>left|right) hand, then use the (?P<pan>[^,]+?) to sweep the (?P<things>[^,.]+?)\.?$")
def sweep_into(ctx, brush, hand, pan, things):
    to_arm = 1 if hand.lower() == "right" else 0
    one = things[:-1] if things.lower().endswith("s") else things  # the instruction's word for the small things, singular
    brush_p, pan_p, small_p = phrase_prompts(brush), phrase_prompts(pan), [one, "cube", "small object"]
    yield from S.observe_pose(ctx)
    found = yield from S.see(ctx, brush_p, threshold=0.08)
    pans = yield from S.see(ctx, pan_p, threshold=0.2)
    if not pans:
        pan_p = pan_p + ["dust pan", "scoop", "shovel"]
        pans = yield from S.see(ctx, pan_p, threshold=0.15)
    if not found or found[0].score < 0.5:
        # not found, or only weakly, by the instruction's word: other everyday words for the same kind of thing as well (nothing
        # about how this one looks). What lies on the dustpan's pixels is the dustpan, whatever word found it.
        more = yield from S.see(ctx, brush_p + ["brush", "hand broom", "sweeping brush"], threshold=0.08)
        more = [f for f in more if not (pans and float((f.mask & pans[0].mask).sum()) > 0.3 * float(f.mask.sum()))]
        if more and (not found or more[0].score > found[0].score):
            found, brush_p = more, brush_p + ["brush", "hand broom", "sweeping brush"]
    yield from S.scene(ctx)
    if not found or not pans:
        ctx.result["fail"] = "brush or dustpan not found"
        yield from S.hold(ctx)
    # the small things, now: both arms are out of the head camera's way (later the brush arm hides the far ones)
    things = yield from _small_things(ctx, small_p, not_on=(found[0].mask, pans[0].mask))
    ctx.note("small things", np.round(things, 3).tolist())
    if not len(things):
        ctx.result["fail"] = "nothing to sweep"
        yield from S.hold(ctx)
    giver = 1 - to_arm
    side = 1.0 if to_arm == 1 else -1.0
    # ---- the brush: the hand that is not to end up with it takes it by its neck (just behind the bristles), as in the demonstrations
    held, head_up, below, cam, got = None, None, None, None, None
    for attempt in range(2):
        est = yield from S.inspect(ctx, found[0], brush_p, looks=("low", "top"), arm=giver)
        if est is None or not est.ok:
            ctx.result["fail"] = "no estimate of the brush"
            yield from S.hold(ctx)
        obst, other = S.obstacles_except(ctx, found[0].mask)
        origin = np.array([est.centre[0], est.centre[1], est.table_z])
        lying = TU.analyse(est.points - origin)
        ctx.note("tool on the table", None if lying is None else lying.info)
        if lying is None:
            ctx.result["fail"] = "no tool geometry"
            yield from S.hold(ctx)
        # where to take it: by the end of the handle, so that it can hang working part down (then the other hand gets a pendulum, not an
        # inverted one); by the neck only if the giver cannot hold that pose (how the brush lies decides which way round each one is)
        junction = lying.spine - lying.axis * (0.5 * lying.row)
        grip_at = {False: junction - lying.handle_axis * (lying.info["handle_cm"] / 100.0 - 0.025), True: junction - lying.axis * 0.012}
        yaw_h = float(np.arctan2(lying.handle_axis[1], lying.handle_axis[0]))
        # which way to hang it, and which way round the hand must take it for that (the hanging pose's reach and the room between the two
        # hands depend on it): working part down first, each with both half-turns of the hand and two take heights. The axis that will hang
        # straight down is the HANDLE's (the pads turn what they hold flush between them).
        h_axis = lying.handle_axis
        # The giver holds it by the NECK, handle down: near its centre of mass it hangs quietly (held by the end of the handle it swung
        # up to 34 deg and fell out of the fingers: held-out 4/8 against 7/8). The receiver then has the working part ABOVE its fingers and
        # turns it over at once (tooluse.turn_over). It takes the handle with its wrist-camera side UP: after the half-turn, the turn to
        # point down and the half-turn about the vertical (see below) that side faces away from the robot, which is the hand attitude
        # with room to travel sideways (the other way round the last joint reaches its limit in front of the arm's base).
        choices = []
        for cam in (True, None):
            for flip in (0.0, math.pi):
                R_nom = hand_rot(yaw_h + math.pi / 2 + flip, 0.0)
                pl0 = yield from ctx.call(HO.hang_plan, ctx.arms, giver, R_nom, h_axis, lying.down, ctx.q.clone(), below=0.085, head_up=True, cam_up=cam, pool="cpu")
                ctx.note("hang check", {"cam_up": cam, "flip": round(flip, 2), "ok": pl0 is not None, **getattr(HO.hang_plan, "why", {})})
                if pl0 is not None:
                    choices.append((True, 0.085, R_nom.numpy().astype(np.float64), pl0, cam))
            if choices:
                break
        held, head_up, below = None, None, None
        cam = None
        for head_up, below, R_nom, pl0, cam in choices:
            cands = yield from ctx.call(G.candidates, est, 10, False, 12000, 0, grip_at[head_up] + origin, yaw_h, pool="cpu")

            def reach(pos, R, R_nom=R_nom, pl0=pl0, head_up=head_up):  # only the way round that was checked, and its hanging pose
                if float(R[:, 1] @ R_nom[:, 1]) < 0.7:
                    return [(np.array([0.0, 2.0, TZ + 0.3]), R)]
                return [(pl0["tcp"], HO.hang_rotation(R, h_axis, lying.down, pl0["towards"], head_up))]

            ctx.note("hang", {"head_up": head_up, "below": below, "handle_axis": np.round(h_axis, 2).tolist(), "down": np.round(lying.down, 2).tolist(),
                              "towards": np.round(pl0["towards"][:2], 2).tolist()})
            held = yield from S.pick(ctx, est, arm=giver, only_arm=True, lift=0.06, retries=1, other_mask=other, cands=cands, reach=reach)
            if held is not None:
                break
        if held is None and choices:  # no grasp that also reaches the checked hanging pose: take it anyway
            head_up, below, _, _, cam = choices[0]
            cands = yield from ctx.call(G.candidates, est, 10, False, 12000, 0, grip_at[head_up] + origin, yaw_h, pool="cpu")
            held = yield from S.pick(ctx, est, arm=giver, only_arm=True, lift=0.06, retries=1, other_mask=other, cands=cands)
            cam = None
            if held is not None and BRING and attempt == 0:
                # ... and put it down nearer, where the hand reaches it from straight above; then from the look again
                again_ = yield from _bring(ctx, held, est, lying.axis[:2], things, pans[0].mask, -side, brush_p)
                if again_ is not None:
                    held, found = None, again_
                    if not found:
                        ctx.result["fail"] = "brush not found again"
                        yield from S.hold(ctx)
                    continue
        if held is None:
            break
        got = yield from HO.handover_hanging(ctx, held, h_axis, lying.down, prompts=brush_p, retreat=False, head_up=head_up, cam_up=cam, below=below)
        if got is None and BRING and attempt == 0 and float(ctx.grip[giver]) > 0.03:
            # no meeting pose from this grasp (a leaning hand), or the other hand closed beside the handle: this hand still holds
            # the brush. Back to where it lifted it, down nearer the robot, and once more from the look.
            yield from ctx.run({giver: JointMove(held.plan.q_lift, 0.0, v=0.06, tol=0.02, cap=120, what="give_back")}, "give_back")
            again_ = yield from _bring(ctx, held, est, lying.axis[:2], things, pans[0].mask, -side, brush_p)
            if again_:
                held, found = None, again_
                continue
        break
    if held is None:
        ctx.result["fail"] = "brush not grasped" if choices else "no hanging pose for the giver"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    ctx.result["handover"] = got is not None
    if got is None:
        yield from S.hold(ctx)
    towards = got.info_fit["towards"]
    # turn it over at once (the giver leaves at the same time): half a turn about the hand's own pointing direction
    p_r, _ = ctx.arms.fk(to_arm, ctx.q[to_arm])
    p_r = p_r.numpy().astype(np.float64)
    if LIFT > 0:
        up = Line(ctx.arms, to_arm, ctx.q[to_arm], p_r, p_r + np.array([0.0, 0.0, LIFT]), got.plan.R, 0.0, 0.012, cap=12, what="tool_up")
        if up.ok:
            yield from ctx.run({to_arm: up}, "tool_up")
            p_r, _ = ctx.arms.fk(to_arm, ctx.q[to_arm])
            p_r = p_r.numpy().astype(np.float64)
    roll = yield from ctx.call(TU.turn_over, ctx.arms, to_arm, ctx.q[to_arm].clone(), got.plan.R, p_r, pool="cpu")
    moves = {giver: JointMove(ctx.shell.q_wide[giver], 1.0, v=0.13, tol=0.03, cap=60, what="retreat")}
    if roll is not None:
        moves[to_arm] = Path(roll[0], 0.0, settle_tol=0.02, cap=6, what="turn_over")
    yield from ctx.run(moves, "turn_over")
    if roll is None:
        ctx.result["fail"] = "the brush hand cannot turn it over"
        yield from S.hold(ctx)
    R_old = got.plan.R.numpy().astype(np.float64)
    M = roll[1] @ R_old.T
    P_new = p_r + (got.est.points - np.asarray(got.plan.pos, dtype=np.float64)) @ M.T
    est_new = O.summarise(P_new, got.est.res, source="in hand", seen=1.0, table_z=float(P_new[:, 2].min()) - 0.5 * got.est.res, mode="shadow")
    got = S.Held(to_arm, dataclasses.replace(got.plan, R=torch.tensor(roll[1], dtype=torch.float32), pos=p_r.copy()), est_new, float(ctx.grip[to_arm]), 1)
    ctx.note("turned over", {"reading": round(float(ctx.grip[to_arm]), 3), "low_below_fingers": round(float(p_r[2] - P_new[:, 2].min()), 3)})
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "turned"})
    laid = TU.laid_tool(got, towards)
    ctx.note("tool", None if laid is None else {**laid[0].info, "reach_below": round(laid[2], 3), "towards": np.round(towards[:2], 2).tolist()})
    if laid is None:
        ctx.result["fail"] = "no tool geometry after the handover"
        yield from S.hold(ctx)
    tool, R_v, ell = laid
    R_vt = torch.tensor(R_v, dtype=torch.float32)
    # ---- the brush hand turns to point straight down where it is (the brush just hangs from its fingers), then half round the
    # vertical: the working side then faces the robot, so laid down the working part lies BEYOND the hand (as in the demonstrations)
    # Where the brush was taken (the middle of the table, high up) this arm cannot point straight down, so it does both at its own
    # side, the brush hanging clear of the table.
    spun, spin, q_s = False, None, None
    for xy in ((side * 0.30, -0.24), (side * 0.26, -0.26), (side * 0.30, -0.30), (side * 0.22, -0.22), (side * 0.34, -0.20)):
        p_s = np.array([xy[0], xy[1], TZ + ell + 0.04])
        q_s, ok_s = ctx.arms.solve(to_arm, tuple(p_s), R_vt, ctx.q[to_arm], seeds=24, iters=60)
        if not ok_s:
            q_s = None
            continue
        if R_v[1, 2] < 0:  # spin only if the hand then has its camera side away from the robot (the other way it cannot travel)
            spin = yield from ctx.call(TU.turn_over, ctx.arms, to_arm, q_s.clone(), R_vt, p_s, 15.0, 0.16, pool="cpu")
            if spin is None:
                continue
        break
    if q_s is not None:
        yield from ctx.run({to_arm: JointMove(q_s, 0.0, v=0.10, tol=0.02, cap=80, what="tool_turn")}, "tool_turn")
        if spin is not None:
            yield from ctx.run({to_arm: Path(spin[0], 0.0, settle_tol=0.02, cap=6, what="tool_spin")}, "tool_spin")
            R_v, towards, spun = spin[1], -np.asarray(towards, dtype=np.float64), True
            R_vt = torch.tensor(R_v, dtype=torch.float32)
    ctx.note("tool turn", {"down_pose": q_s is not None, "hand_z_y": round(float(R_v[1, 2]), 2), "spun": spun})
    off = R_v @ tool.edge  # from the fingers to the middle of the working edge, the brush laid
    s_y = 1.0 if off[1] > 0 else -1.0  # +1: the working part lies beyond the hand
    ctx.note("brush hangs", {"spun": spun, "edge_from_hand": np.round(off, 3).tolist(), "reading": round(float(ctx.grip[to_arm]), 3)})
    # ---- the plan across y. Two lines lead into the dustpan, GAP apart: the one further from the hand (y_c) is where the hand just
    # passes outside the dustpan's side wall; the brush's working edge is `row` long, so both together take a band row + GAP wide.
    GAP, WALL = 0.045, 0.045
    y_lo, y_hi = (-0.165, 0.015) if s_y > 0 else (-0.22, -0.04)
    y_c = float(np.clip(0.5 * (things[:, 1].min() + things[:, 1].max()) + s_y * 0.5 * GAP, y_lo, y_hi))
    gap0 = 0.03  # between the dustpan's mouth and the thing nearest to it
    if ROOM:
        cover = 0.5 * GAP + 0.5 * tool.row - 0.015  # half the width of the band before the mouth that the two lines take in
        x_near = float(things[:, 0].min() if side > 0 else things[:, 0].max())
        ahead = side * (things[:, 0] - x_near)  # how far each thing lies beyond the one nearest the dustpan's place

        def room(yc):  # the gap that lets every thing reach that band on the slant
            beside = np.maximum(0.0, np.abs(things[:, 1] - (yc - s_y * 0.5 * GAP)) - cover)
            return float(max(0.03, (beside / (math.tan(TURN) if TURN > 0 else TAN_SLANT) - ahead).max()))

        y_c = float(min(np.arange(y_lo, y_hi + 1e-6, 0.005), key=lambda y: room(y) + 0.3 * abs(y - y_c)))
        gap0 = min(room(y_c), 0.16)
        ctx.note("room before the dustpan", {"y_c": round(y_c, 3), "gap": round(gap0, 3)})
    lines = [y_c - s_y * GAP, y_c]
    strips = _strips(things, tool.row - 0.03, near_first=s_y > 0)
    x_R = side * min(float((side * things[:, 0]).max()) + 0.05, 0.44)  # beyond every small thing: where the brush changes strips
    # ---- lay the brush down at the start of the first strip (or nearer the robot there, and slide it out along its own axis)
    y_first = float(0.5 * (things[strips[0], 1].min() + things[strips[0], 1].max()))
    rest = None
    for xy in ((x_R, min(y_first, -0.14) if s_y > 0 else y_first), (x_R, -0.20), (x_R - side * 0.04, -0.20), (x_R, -0.26), (x_R - side * 0.08, -0.22)):
        rest = yield from ctx.call(TU.plan_sweep_laid, ctx.arms, to_arm, ctx.q[to_arm].clone(), tool, R_v, towards, ell, np.array(xy), np.array(xy), up=False,
                                   lean_deg=(0.0, 15.0, 25.0) if s_y > 0 else (0.0, 20.0, 35.0), pool="cpu")
        if rest is not None:
            yield from TU.sweep_laid(ctx, rest)
            ctx.note("brush laid on the table", {"edge_xy": np.round(xy, 3).tolist(), **rest.info})
            break
    if rest is None:
        ctx.note("no place to lay the brush", getattr(TU.plan_sweep_laid, "why", None))
        ctx.result["fail"] = "the brush could not be laid down"
        yield from S.hold(ctx)
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "handed"})
    yield from ctx.steps(2)
    # ---- the dustpan: beside the small things, its mouth towards them, held there
    pans = yield from S.see(ctx, pan_p, threshold=0.2)
    if not pans:
        ctx.result["fail"] = "no dustpan"
        yield from S.hold(ctx)
    e_pan = yield from S.inspect(ctx, pans[0], pan_p, looks=("low", "top"), arm=giver, only_arm=True)
    if e_pan is None or not e_pan.ok:
        ctx.result["fail"] = "no estimate of the dustpan"
        yield from S.hold(ctx)
    o_pan = np.array([e_pan.centre[0], e_pan.centre[1], e_pan.table_z])
    hb = TU.handle_and_body(e_pan.points - o_pan)
    ctx.note("dustpan", None if hb is None else {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else round(v, 3)) for k, v in hb.items()})
    if hb is None:
        ctx.result["fail"] = "no handle on the dustpan"
        yield from S.hold(ctx)
    grip_w, body_w = hb["grip"] + o_pan, hb["body"] + o_pan
    yaw_now = math.atan2(hb["axis"][1], hb["axis"][0])
    cands = yield from ctx.call(G.candidates, e_pan, 10, False, 12000, 0, grip_w, yaw_now, pool="cpu")
    # where it goes (as in the official demonstrations): on the far side of the small things from the brush hand, its mouth (the body's
    # far end from the handle) towards them; across y so that the hand, running beside the line y_c, passes WALL outside its side wall
    yaw_t = 0.0 if side > 0 else math.pi  # handle -> body after placing
    dyaw = (yaw_t - yaw_now + math.pi) % (2 * math.pi) - math.pi
    c, s_ = math.cos(dyaw), math.sin(dyaw)
    Rz = np.array([[c, -s_], [s_, c]])
    x_edge = float(things[:, 0].min() if side > 0 else things[:, 0].max())  # the small thing nearest the dustpan's side
    y_body = y_c - float(off[1]) + s_y * (hb["half"] + WALL)
    if CHOKE:  # the hand will be over the brush's working part, inside the mouth: the dustpan's middle between the two lines
        y_body = y_c - s_y * 0.5 * GAP
    h_pan, body_to, mouth_x = None, None, None
    for gap_x, dy in ((gap0, 0.0), (gap0 + 0.03, 0.0), (gap0, -0.03), (gap0, 0.03), (gap0 + 0.07, 0.0), (0.03, 0.0)):
        mouth_x = x_edge - side * gap_x
        body_to = np.array([mouth_x - side * hb["far"], y_body + dy])

        def reach(pos, R, body_to=body_to):
            off_ = Rz @ (pos[:2] - body_w[:2])
            dy_ = dyaw - (_flush_turn(R, hb["axis"], yaw_now) if FLUSH else 0.0)  # the hand turns less by what the closing pads turn the handle
            Rw = np.array([[math.cos(dy_), -math.sin(dy_), 0.0], [math.sin(dy_), math.cos(dy_), 0.0], [0.0, 0.0, 1.0]]) @ R
            return [(np.r_[body_to + off_, pos[2] + 0.03], Rw), (np.r_[body_to + off_, pos[2]], Rw)]

        h_pan = yield from S.pick(ctx, e_pan, arm=giver, only_arm=True, lift=0.03, retries=1, cands=cands, reach=reach)
        if h_pan is not None:
            lines = [y + dy for y in lines]
            break
    if h_pan is None:
        ctx.result["fail"] = "dustpan not grasped"
        yield from S.hold(ctx)
    turned = _flush_turn(h_pan.plan.R, hb["axis"], yaw_now) if FLUSH else 0.0
    # closing turned the dustpan by `turned` about the pinched point: transport(grip_turn=) lets the hand make the rest of the turn and
    # takes the body's centre where that turn has put it (the same two lines this script had of its own until 2026-11-11 09:15)
    yield from S.transport(ctx, h_pan, body_to, TZ + 0.03, TZ + 0.001, ref_xy=body_w[:2], dyaw=dyaw, grip_turn=turned if FLUSH else None,
                           let_go=False, v=0.012)
    ctx.note("dustpan placed", {"body": np.round(body_to, 3).tolist(), "mouth_x": round(float(mouth_x), 3), "dyaw_deg": round(math.degrees(dyaw), 1),
                                "turned_by_closing_deg": round(math.degrees(turned), 1), "lines": np.round(lines, 3).tolist()})
    ctx.result["dustpan"] = True
    _dev_pose(ctx, (mouth_x - side * 0.14, body_to[1]))
    # Let it lie flat, then hold it again without any load: set down in the pinch it stays a few degrees tilted and a few mm off the
    # table (the hand ends a little above or below where the handle rests, and the handle is a long lever), so its front edge is not on
    # the table and the small things stop at it (held-out: every thing lined up at the mouth, none inside). Fingers open a little, the
    # dustpan settles, the hand rises a few mm and closes again where the handle now is.
    yield from ctx.run({giver: Grip(None, 0.55, min_t=4, cap=10, ramp=0.12, what="pan_loosen")}, "pan_loosen")
    p_g, R_g = ctx.arms.fk(giver, ctx.q[giver])
    q_up, ok_up = ctx.arms.follow(giver, torch.tensor([float(p_g[0]), float(p_g[1]), float(p_g[2]) + 0.004], dtype=torch.float32), R_g, ctx.q[giver], iters=40)
    if ok_up:
        yield from ctx.run({giver: JointMove(q_up, 0.55, v=0.05, tol=0.01, cap=10, what="pan_ease")}, "pan_ease")
    yield from ctx.run({giver: Grip(None, 0.0, min_t=4, cap=14, ramp=0.06, what="pan_hold")}, "pan_hold")
    ctx.note("dustpan held again", {"reading": round(float(ctx.grip[giver]), 3)})
    _dev_pose(ctx, (mouth_x - side * 0.14, body_to[1]))
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "pan"})
    lip_x = mouth_x + side * 0.012  # the dustpan's front edge: the shape estimate ends a little short of it
    if SQUARE:
        p_g, _ = ctx.arms.fk(giver, ctx.q[giver])
        p_g = np.asarray(p_g.cpu().numpy() if hasattr(p_g, "cpu") else p_g, dtype=np.float64)
        lies = yield from _pan_lies(ctx, pan_p, mouth_x, side, hb["half"], p_g)
        ctx.note("dustpan lies", lies)
        y_new = None
        # Held-out, simulator truth: with the turn planned from the closed hand (FLUSH) the dustpan lies square to 1.5 deg (7 of 7),
        # and its middle across y read this way was right to 4 mm (7 of 7). The turn read from the edge's slope is NOT used: it read
        # -6.5 and -13.7 deg for dustpans lying square, and turning them by that made them askew (and 0.8 for one turned 18.5).
        if lies is not None and "y_mid0" in lies and lies["resid_mm"] < 8.0:
            y_new = lies["y_mid0"]
        if y_new is not None and abs(y_new - body_to[1]) < 0.09:
            ctx.note("lines moved", {"by": round(float(y_new - body_to[1]), 3)})
            lines = [y + float(y_new - body_to[1]) for y in lines]
        if lies is not None and lies.get("front_x") is not None and abs(lies["front_x"] - (mouth_x + side * 0.012)) < 0.03:
            lip_x = float(lies["front_x"])
    if RELOOK:
        # Carried in the pinch the dustpan turns and slips a little, so it lies a few cm to one side of where it was meant to go
        # (held-out, simulator truth: -5 .. +4 cm; the lines into it have about 2 cm to spare). Look again: the front part of its
        # outline in the head image (low walls there, so the outline on the table plane is where it stands) gives its middle across y.
        seen = yield from S.see(ctx, pan_p, threshold=0.15)
        err, width, n_front = None, None, 0
        if seen:
            P = np.asarray(ctx.head.mask_points_on_plane(seen[0].mask, TZ + 0.01), dtype=np.float64)
            P = P.reshape(len(P), -1)[:, :2]
            P = P[np.isfinite(P).all(1)]
            back = side * (mouth_x - P[:, 0])  # how far behind the mouth
            front = P[(back > 0.01) & (back < 0.06)]
            n_front = int(len(front))
            if n_front > 30:
                y_lo, y_hi = np.percentile(front[:, 1], [3, 97])
                err, width = float(0.5 * (y_lo + y_hi) - body_to[1]), float(y_hi - y_lo)
        use = err is not None and abs(width - 2 * hb["half"]) < 0.04 and abs(err) < 0.08
        ctx.note("dustpan seen again", {"found": len(seen), "front_points": n_front, "err_y": None if err is None else round(err, 3),
                                        "width": None if width is None else round(width, 3), "used": bool(use)})
        if use:
            lines = [y + err for y in lines]
    Z = dict(side=side, s_y=s_y, to_arm=to_arm, giver=giver, tool=tool, R_v=np.asarray(R_v, dtype=np.float64),
             R_s=np.asarray(rest.R.cpu().numpy() if hasattr(rest.R, "cpu") else rest.R, dtype=np.float64), off=np.asarray(off, dtype=np.float64), spun=bool(spun), ell=float(ell),
             things=np.asarray(things, dtype=np.float64), lines=[float(y) for y in lines], mouth_x=float(mouth_x), lip_x=float(lip_x),
             hb={k: (np.asarray(v) if isinstance(v, np.ndarray) else float(v)) for k, v in hb.items()}, body_to=np.asarray(body_to, dtype=np.float64), x_R=float(x_R),
             strips=[[int(i) for i in s_] for s_ in strips], brush_p=list(brush_p), pan_p=list(pan_p), small_p=list(small_p))
    if ctx.shell.hook:  # development only (the official evaluation has no hook): what the sweep starts from, for restarts of the sweep alone
        ctx.shell.hook("sweep_start", ctx, {"S0": Z})
    yield from _sweep(ctx, Z)
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "stroke"})
    _dev_pose(ctx, (mouth_x - side * 0.14, body_to[1]))
    # ---- let the dustpan go, both hands home (the brush stays in its hand)
    yield from _finish(ctx, giver, to_arm)


def _finish(ctx, giver, to_arm):
    yield from S.release(ctx, giver, up=0.06)
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "swept"})
    ctx.result["homing"] = True
    yield from ctx.run({giver: S.safe_joint_move(ctx.arms, giver, ctx.q[giver], ctx.q_start[giver], 1.0, via=ctx.shell.q_wide[giver], v=0.13, tol=0.02, cap=80, what="home"),
                        to_arm: S.safe_joint_move(ctx.arms, to_arm, ctx.q[to_arm], ctx.q_start[to_arm], 0.0, via=ctx.shell.q_wide[to_arm], v=0.08, tol=0.02, cap=120,
                                                  what="home_tool")}, "go_home")
    ctx.result["home"] = True
    yield from S.hold(ctx)


# ---------------------------------------------------------------------------------------------------------------------------------
# The sweep, one stroke at a time. Every stroke is the one version 2 makes (the plan of strips from the first look, then what a new
# look finds outside, then both lines once more), changed by a small correction that a learned policy gives from what the head camera
# sees before the stroke: a correction of all zeros IS version 2. Inputs of the policy: detections on the head image, joint readings,
# gripper readings, the stroke version 2 would make, the time left. Nothing from the simulator.
ACT = ("dy0", "dyt", "dxs", "din", "speed", "psi", "press")
ACT_SCALE = np.array([0.04, 0.03, 0.04, 0.03, 0.45, math.radians(12.0), 0.004])  # what an action of 1 means: m, m, m, m, log factor, rad, m
ACT_LIMIT = 2.0  # the largest action: the first measurements (a random correction per episode, within +-1) put the best values of several numbers at that edge
N_SEEN = 8  # things in the observation
OBS_DIM = 4 * N_SEEN + 20
# More strokes than version 2 when there is time (0 = version 2's schedule: at most LOOKS looks of three strips, then both lines once):
# after that schedule, look again and go on (a strip if something lies outside, else a line) until T_LOOK. A thing the hand hid at
# one look is seen at the next, from where the hand then is.
MORE = os.environ.get("RDSK_SWEEP_MORE", "1") == "1"
# The looks of the sweep with the robot's self-mask not grown. skills.see masks the arms 1.5 times as thick as they are; during the
# sweep the brush hand stands right where things are left (beside the brush head, before the mouth), and the grown mask takes them
# away with the hand: of the looks that reported nothing outside the dustpan, 27% (standard) / 41% (random) had a thing that did not
# count as inside, in standard half of them on the open table within about 12 cm of the brush (simulator truth; head images with
# the truth marked: 3 of 5 beside the brush head inside the grown mask, 2 of 5 under the hand). 0 = the grown mask, as version 2.
TIGHT = os.environ.get("RDSK_SWEEP_TIGHT", "1") == "1"
_ACTOR = None  # (callable obs -> action in [-1, 1]) once loaded; False = no weights file
# A stroke whose path the hand cannot follow to the end. Version 2 stops sweeping altogether then (simulator restarts of saved sweep
# starts, version 2 unchanged: in 21% of the failed random episodes and 8% of the standard ones not one stroke was completed; the
# unreachable leg was most often the push into the dustpan, far from the brush arm's base, or the way to a strip at the table's near
# edge). REACH: the push into the dustpan is then made as deep as the hand reaches (shallower by 1.5 cm at a time), a strip the hand
# cannot get behind is left out, and the sweep goes on with the next strip and with the looks. 0 = version 2's behaviour.
# OFF by default: measured on restarts with the switch drawn per episode (no correction): standard 48/103 without, 61/127 with;
# random 23/49 without, 20/54 with. No gain (the layouts where a leg is out of reach mostly cannot be swept anyway).
REACH = os.environ.get("RDSK_SWEEP_REACH", "0") == "1"


def _actor():
    """The learned correction: a small network (tanh layers) whose weights are in this task's helper module _sweep_blocks_actor
    (WEIGHTS: W0 b0 W1 b1 ..., the observation's mean / scale `mu` / `sd`, `act_gain`). No such module: no correction."""
    global _ACTOR
    if _ACTOR is None:
        try:
            from . import _sweep_blocks_actor as AW
        except ImportError:
            _ACTOR = False
        else:
            d = {k: np.asarray(v, dtype=np.float64) for k, v in AW.WEIGHTS.items()}
            n = len([k for k in d if k.startswith("W")])

            def fn(obs, d=d, n=n):
                h = (np.asarray(obs, dtype=np.float64) - d["mu"]) / d["sd"]
                for k in range(n):
                    h = np.tanh(h @ d[f"W{k}"] + d[f"b{k}"])
                return h * (float(d["act_gain"]) if "act_gain" in d else 1.0)

            _ACTOR = fn
    return _ACTOR


def _look_job(cam, rgb, exclude, groups):
    """One look for several groups of prompts with ONE image encoding (rdskills.seg.candidates per group, as skills.see gives them).
    SAM 3's image encoder and decoder run in half precision here: about nine times faster for the encoder (0.61 -> 0.07 s), the masks
    the same (same number of masks over the threshold, IoU >= 0.987 on development images). groups: [(prompts, keywords of
    seg.candidates)]. -> per group [(score, mask, prompt, xy on the table)]."""
    from .. import seg as SG

    class Pooled:  # what the model takes for text features that come as a bare tensor (as rdskills.seg does)
        def __init__(self, t):
            self.pooler_output = t

    sg = SG.segmenter()
    texts = []
    for prompts, _ in groups:
        texts += [t for t in prompts if t not in texts]
    lowest = min(kw["threshold"] for _, kw in groups)
    raw = {}
    with torch.no_grad():
        feats = {t: sg.text_features(t) for t in texts}  # full precision, cached by the segmenter
        with sg.lock:
            inputs = sg.proc(images=rgb, return_tensors="pt").to(sg.dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=str(sg.dev).startswith("cuda")):
                vis = sg.model.get_vision_features(pixel_values=inputs["pixel_values"])
                for text in texts:
                    tf = feats[text]
                    t = sg.proc(text=text, return_tensors="pt").to(sg.dev)
                    o = sg.model(vision_embeds=vis, text_embeds=Pooled(tf) if not hasattr(tf, "pooler_output") else tf,
                                 attention_mask=t.get("attention_mask"))
                    r = sg.proc.post_process_instance_segmentation(o, threshold=lowest, mask_threshold=0.5, target_sizes=[rgb.shape[:2]])[0]
                    raw[text] = (r["scores"].float().cpu().numpy(), r["masks"].cpu().numpy().astype(bool))

    class Shared:  # stands in for the segmenter in seg.candidates: the masks of this one encoding, cut at the group's own threshold
        @staticmethod
        def many(rgb_, texts_, threshold=0.1, min_area=30):
            return {t: SG._order(raw[t][0][raw[t][0] >= threshold], raw[t][1][raw[t][0] >= threshold], min_area) for t in texts_}

    return [SG.candidates(Shared, cam, rgb, list(prompts), exclude=exclude, **kw) for prompts, kw in groups]


def _look(ctx, small_p, brush_p, pan_p, mouth_x, side, tcp_xy, far_xy, fast=False, tight=False):
    """_left_outside, and besides it the small things it leaves out because they lie on the dustpan's pixels or behind its mouth.
    fast: the three questions (dustpan, brush, small things) in one job with one image encoding (_look_job); else three skills.see
    calls, exactly as _left_outside asks.
    -> (left (n, 2): _left_outside's answer; seen (m, 4): x, y, 1 if on / behind the dustpan else 0, size on the table (m))."""
    if fast:
        if hasattr(ctx, "fresh_frame"):  # development harness with many envs: the cameras are rendered only every few control steps
            yield from ctx.fresh_frame()
        rgb = ctx.rgb("cam_head").copy()
        kw = lambda th, mx=60000: dict(threshold=th, min_area=40, max_area=mx, weights=None)  # noqa: E731
        pans, brs, founds = yield from ctx.call(_look_job, ctx.head, rgb, robot_mask(ctx.head, ctx.arms, ctx.q, grow=1.0 if tight else 1.5),
                                                [(pan_p, kw(0.15)), (brush_p, kw(0.08)), (small_p, kw(0.3, 3000))])
        pm = pans[0][1] if pans else None
        bm = brs[0][1] if brs else None
        masks = [c[1] for c in founds]
    else:
        pans = yield from S.see(ctx, pan_p, threshold=0.15)
        brs = yield from S.see(ctx, brush_p, threshold=0.08)
        founds = yield from S.see(ctx, small_p, threshold=0.3, max_area=3000)
        pm = pans[0].mask if pans else None
        bm = brs[0].mask if brs else None
        masks = [f.mask for f in founds]
    a, b = np.asarray(tcp_xy, dtype=np.float64)[:2], np.asarray(far_xy, dtype=np.float64)[:2]
    keep, seen = [], []
    for mask in masks:
        n = float(mask.sum())
        on_b = bm is not None and float((mask & bm).sum()) > 0.3 * n
        on_p = pm is not None and float((mask & pm).sum()) > 0.3 * n
        pts = np.asarray(ctx.head.mask_points_on_plane(mask, TZ + 0.01), dtype=np.float64)
        pts = pts.reshape(len(pts), -1)[:, :2]
        p = np.nanmedian(pts, 0)
        if not (-0.42 <= p[0] <= 0.42 and -0.32 <= p[1] <= 0.15):
            continue
        ext = np.nanpercentile(pts, 95, 0) - np.nanpercentile(pts, 5, 0)
        if tight and (float(np.linalg.norm(p - a)) < 0.09 or float(np.max(ext)) > 0.12):
            # With the self-mask not grown the hand's own fingers come back as 'small things' right at the hand, and slivers along an
            # arm's edge as long thin ones (restarts with simulator truth: 419 detections with no thing within 4 cm against 871 of real
            # things; 92% of them within 10 cm of the hand's tool centre point, median 6.5 cm, where 4% of the real ones lay).
            continue
        t = float(np.clip((p - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-9), 0.0, 1.0))
        on_line = float(np.linalg.norm(p - (a + t * (b - a)))) <= 0.024
        outside = side * (p[0] - mouth_x) > -0.005
        if not on_b and not on_p and outside and not on_line:
            keep.append(p)
        if not on_b and not on_line:
            seen.append((p[0], p[1], 0.0 if (not on_p and outside) else 1.0, float(np.max(ext))))
    return np.array(keep).reshape(-1, 2), np.array(seen).reshape(-1, 4)


def _obs(G, seen, prior, k_done, n_last, ctx, edge_xy):
    """The policy's observation (OBS_DIM,). Lengths in metres in the dustpan's frame: u = how far before its front edge (negative:
    inside), v = across, from the middle between the two lines, positive away from the brush hand."""
    side, s_y, lip, mid = G["side"], G["s_y"], G["lip_x"], G["y_mid"]
    rows = []
    for x, y, on_pan, size in seen:
        rows.append((side * (x - lip), s_y * (y - mid), on_pan, size))
    rows.sort(key=lambda r: -r[0])
    th = np.zeros((N_SEEN, 4))
    for i, r in enumerate(rows[:N_SEEN]):
        th[i] = (r[0], r[1], 1.0 if r[2] > 0.5 else -1.0, r[3])
    n_out = sum(1 for r in rows if r[2] < 0.5)
    kind = {"strip": 0, "look": 1, "line": 2}[prior["kind"]]
    o = list(th.reshape(-1))
    o += [len(rows) / 6.0, n_out / 6.0, G["n0"] / 6.0, (n_last - n_out) / 6.0 if n_last is not None else 0.0]
    o += [side * (prior["x_s"] - lip), s_y * (prior["y0"] - mid), s_y * (prior["y_t"] - mid), 1.0 if kind == 0 else 0.0, 1.0 if kind == 1 else 0.0, 1.0 if kind == 2 else 0.0]
    o += [G["half"], G["length"], G["row"], s_y * G["off_y"], G["depth"]]
    o += [ctx.t / 1000.0, k_done / 10.0, float(ctx.grip[G["to_arm"]]), float(ctx.grip[G["giver"]])]
    o += [side * (edge_xy[0] - lip)]
    assert len(o) == OBS_DIM, len(o)
    return np.asarray(o, dtype=np.float32)


def _sweep(ctx, Z):
    """Every stroke of the sweep (see above). Z: what the script measured before (the dict handed to the 'sweep_start' hook)."""
    side, s_y, to_arm, giver = Z["side"], Z["s_y"], Z["to_arm"], Z["giver"]
    tool, R_v, R_s, spun = Z["tool"], np.asarray(Z["R_v"], dtype=np.float64), torch.as_tensor(np.asarray(Z["R_s"]), dtype=torch.float32), Z["spun"]
    things, lines, mouth_x, lip_x, hb, x_R, strips = np.asarray(Z["things"], dtype=np.float64), list(Z["lines"]), Z["mouth_x"], Z["lip_x"], Z["hb"], Z["x_R"], Z["strips"]
    small_p, brush_p, pan_p = Z["small_p"], Z["brush_p"], Z["pan_p"]
    off = R_v @ tool.edge
    depth0 = float(np.clip(PAST * float(hb["far"] - hb["near"]), 0.04, 0.07))
    x_g, x_in0, x_d = lip_x + side * 0.02, lip_x - side * depth0, lip_x + side * 0.13
    lo, hi = min(lines), max(lines)
    t_cut = 935
    settle = SETTLE and spun
    G = dict(side=side, s_y=s_y, lip_x=lip_x, y_mid=0.5 * (lo + hi), n0=len(things), half=float(hb["half"]), length=float(hb["far"] - hb["near"]), row=float(tool.row),
             off_y=float(off[1]), depth=depth0, to_arm=to_arm, giver=giver)
    cfg = getattr(ctx.shell, "cfg", None) or {}
    reach = bool(ctx.mem.get("sweep_reach", REACH))  # (a development harness may set these per episode to measure what they give)
    more, tight = bool(ctx.mem.get("sweep_more", MORE)), bool(ctx.mem.get("sweep_tight", TIGHT))
    ext = cfg.get("sweep_actor")  # development / training: the harness gives the correction (and records the decision)
    learned = ext is not None or bool(_actor())
    st = {"k": 0, "n_last": None, "left": None}

    def hand_edge():
        p_h, _ = ctx.arms.fk(to_arm, ctx.q[to_arm])
        p_h = np.asarray(p_h.cpu().numpy() if hasattr(p_h, "cpu") else p_h, dtype=np.float64)
        return p_h, p_h[:2] + off[:2]

    def look(tag):
        p_h, _ = hand_edge()
        far = p_h[:2] + off[:2] + (R_v @ tool.axis)[:2] * (0.5 * tool.row + 0.02)
        if ctx.shell.hook:
            ctx.shell.hook("all", ctx, {"tag": tag})
        left, seen = yield from _look(ctx, small_p, brush_p, pan_p, mouth_x, side, p_h[:2], far, fast=learned, tight=tight)
        return left, seen

    def correction(prior, seen):
        """The policy's answer for this stroke (zeros without a policy). seen: this moment's look, or None to take one now."""
        if not learned:
            return np.zeros(len(ACT)), None
        if seen is None:
            _, seen = yield from look("see%d" % st["k"])
        _, edge = hand_edge()
        o = _obs(G, seen, prior, st["k"], st["n_last"], ctx, edge)
        st["n_last"] = int(sum(1 for r in seen if r[2] < 0.5))
        a = ext(ctx, o, {"prior": prior, "k": st["k"], "seen": seen}) if ext is not None else _actor()(o)
        a = np.clip(np.asarray(a, dtype=np.float64).reshape(-1), -ACT_LIMIT, ACT_LIMIT)
        return a * ACT_SCALE, o

    def stroke(prior, lead, lead_steps, out_x, out_step, in_step, seen, tag, lead_yaws=None):
        """One stroke: the legs `lead` that bring the brush from where it is to beyond the things, the stroke up to the mouth, on into
        the dustpan, out to out_x. prior: kind, y0 (the strip's middle across), x_s (where the stroke starts), y_t (where it is to
        reach the mouth; filled in here). -> (whether all of it was made in time, y where it ended, the legs back to its start)."""
        prior["y_t"] = min(max(prior["y0"], lo), hi)
        d, o = yield from correction(prior, seen)
        dy0, dyt, dxs, din, dsp, dpsi, dpress = [float(v) for v in d]
        y0 = prior["y0"] + dy0
        x_s = prior["x_s"] + side * dxs
        if side * (x_s - x_g) < 0.02:
            x_s = x_g + side * 0.02
        if abs(x_s) > 0.44:
            x_s = side * 0.44
        lo_, hi_ = lo + dyt, hi + dyt
        x_in = lip_x - side * float(np.clip(depth0 + din, 0.005, 0.10))
        f = math.exp(dsp)
        # The path's joint step limit goes with the speed correction. A stroke's path is made with at most 0.06 rad per control step
        # (the planners' value), and that limit, not the metres per step of its legs, sets how long most of it takes (a version 2
        # stroke of 75 planned points ran 112 control steps); a stroke takes about 100 steps and an episode has time for 2 to 5.
        lim = float(np.clip(0.06 * f, 0.04, 0.12)) if dsp else 0.06
        if prior["kind"] == "line":  # along a line into the dustpan: the brush slides along its own axis to the line, no stroke before the mouth
            y_i = prior["y0"] + dyt
            fwd, fs, fw, p1, k_e = [(x_d, y_i)], [0.016], [0.0], [], -1
        else:
            p1, s1, w1, y_e = _to_mouth(x_s, x_g, y0, min(max(y0, lo_), hi_), side)
            k_e = max(i for i, q_ in enumerate(p1) if abs(q_[0] - x_g) < 1e-9)  # the stroke's last leg at the mouth
            y_i = min(max(y_e, lo_), hi_)
            fwd, fs, fw = list(p1[:k_e + 1]), [s * f for s in s1[:k_e + 1]], list(w1[:k_e + 1])
        lead = [(q[0], q[1] if q[1] is not None else y0) for q in lead]  # None: this stroke's own y0
        P = list(lead) + fwd + [(x_in, y_i), (out_x, y_i)]
        steps = list(lead_steps) + fs + [in_step * f, out_step]
        into = [False] * (len(lead) + len(fwd)) + [True, False]
        yaws = (list(lead_yaws) if lead_yaws is not None else [0.0] * len(lead)) + [w + dpsi for w in fw] + [dpsi, 0.0]
        press = [0.003] * len(lead) + [0.003 + dpress] * (len(fwd) + 1) + [0.003]
        plain = not (dpsi or dpress)
        n_, info, whole = yield from _drag(ctx, to_arm, tool, R_v, R_s, P, steps, into, side, t_cut, yaws=yaws if (plain is False or any(abs(w) > 1e-6 for w in yaws)) else None,
                                           press_up=None if plain else press, lim=lim)
        ok = bool(whole and n_ == len(P))
        status, made = ("ok" if ok else "time"), None
        if not ok and reach and n_ < len(P) and (whole or not info.get("points")):  # the hand could not follow (not: the time was up)
            if n_ >= len(lead) + len(fwd):
                # the brush stands before the mouth: the push into the dustpan (or the way back out) is out of reach. As deep as it goes.
                depth = abs(x_in - lip_x)
                for dep in [depth - 0.015 * i for i in range(1, 8) if depth - 0.015 * i >= 0.005] + [None]:
                    P2 = ([(lip_x - side * dep, y_i)] if dep is not None else []) + [(out_x, y_i)]
                    s2 = ([in_step * f] if dep is not None else []) + [out_step]
                    _, legs2, _ = yield from ctx.call(TU.plan_drag_laid, ctx.arms, to_arm, ctx.q[to_arm].clone(), tool, R_v, R_s, [np.array(q) for q in P2], s2, 0.003, pool="cpu")
                    if legs2 == len(P2):
                        n2, info2, whole2 = yield from _drag(ctx, to_arm, tool, R_v, R_s, P2, s2, [True] * (len(P2) - 1) + [False], side, t_cut, lim=lim)
                        made = {"depth": None if dep is None else round(dep, 3), "legs": n2, "whole": bool(whole2)}
                        status = "ok" if (whole2 and n2 == len(P2)) else "time"
                        break
                else:
                    status = "skip"
            else:
                status = "skip"  # a strip the hand cannot get behind, or cannot bring to the mouth: left out
        ctx.note("stroke", {"tag": tag, "k": st["k"], "kind": prior["kind"], "ok": ok, "status": status, "shallower": made, "pts": np.round(np.array(P), 3).tolist(),
                            "corr": None if o is None else np.round(d, 4).tolist(), **info})
        st["k"] += 1
        if status == "skip":  # from where the brush stands straight out to beyond the things; the next stroke starts from there
            _, edge = hand_edge()
            return status, float(edge[1]), None, ([(x_R, float(edge[1]))], [0.022])
        back = (list(p1[k_e + 1:]), [0.022] * len(p1[k_e + 1:])) if p1 else ([], [])
        return status, y_i, y0, (back[0] + [(x_R, y0)], back[1] + [0.022])

    # ---- the strips of the first look, nearest the hand first
    todo = strips[:4]
    done_all, y_cur, n_strokes, more = True, None, 0, 0
    back = ([], [])  # the legs that take the brush from where the stroke before left it to beyond the things
    for j, strip in enumerate(todo):
        y0 = float(0.5 * (things[strip, 1].min() + things[strip, 1].max()))
        x_s = side * min(float((side * things[strip, 0]).max()) + 0.05, abs(x_R))
        last = j == len(todo) - 1
        # back along the stroke before (to beyond the things), along the brush's own axis to this strip, then the stroke
        lead = list(back[0]) + [(x_R, None)]
        lead_steps = list(back[1]) + [0.016]
        status, y_cur, _, back = yield from stroke({"kind": "strip", "y0": y0, "x_s": x_s}, lead, lead_steps, x_d if last else x_g + side * 0.04, 0.02, IN_STEP, None, "s%d" % j)
        if status == "time":
            done_all = False
            break
        if status == "skip":
            continue
        n_strokes += 1
        if settle and ctx.t < t_cut - 15:
            yield from _settle(ctx, to_arm, "settle%d" % (j + 1))
    ctx.result["strokes"] = n_strokes
    ctx.note("sweep plan", {"strips": len(strips), "x_R": round(x_R, 3), "x_g": round(x_g, 3), "x_in": round(x_in0, 3), "lines": np.round(lines, 3).tolist(), "strokes": n_strokes})
    if not done_all:
        return
    # ---- look again, as a person does: what still lies outside the dustpan is swept in, the strip nearest the hand first; then
    # (time left) both lines once more for what stopped on the dustpan's front edge, where it cannot be told from the dustpan
    lines_todo = list(lines[::-1])
    looks, rnd = 0, 0
    while True:
        ok_all, n_look = True, 0
        while n_look < (LOOKS if rnd == 0 else 1):
            if ctx.t > T_LOOK:
                break
            left, seen = yield from look("look%d" % looks)
            ctx.note("left outside", {"look": looks, "things": np.round(left, 3).tolist()})
            looks += 1
            n_look += 1
            if not len(left):
                break
            x_far = side * max(min(float((side * left[:, 0]).max()) + 0.05, 0.44), side * x_d)
            for i_s, strip in enumerate(_strips(left, tool.row - 0.03, near_first=s_y > 0)[:3]):
                y0 = float(0.5 * (left[strip, 1].min() + left[strip, 1].max()))
                x_s = side * min(float((side * left[strip, 0]).max()) + 0.05, abs(x_far))
                if side * (x_s - x_g) < 0.02:
                    x_s = x_g + side * 0.02
                status, y_i, _, _ = yield from stroke({"kind": "look", "y0": y0, "x_s": x_s}, [(x_far, y_cur), (x_far, None)], [0.014, 0.012], x_d, 0.014, IN_STEP,
                                                      seen if i_s == 0 else None, "l%d" % (looks - 1))
                y_cur = y_i if status != "time" else y_cur
                if status == "time":
                    ok_all = False
                    break
                if status == "skip":
                    continue
                more += 1
                if settle and ctx.t < t_cut - 15:
                    yield from _settle(ctx, to_arm, "settle_l%d" % (looks - 1))
            if not ok_all:
                break
        while lines_todo:  # the second pass, a line at a time
            if ctx.t > T_LOOK - 10:
                break
            y_l = lines_todo.pop(0)
            status, y_i, _, _ = yield from stroke({"kind": "line", "y0": y_l, "x_s": x_d}, [(x_d, y_cur)], [0.014], x_d, 0.02, AGAIN_STEP, None, "a")
            if status == "time":
                ok_all, lines_todo = False, []
                break
            y_cur = y_i
            if status == "skip":
                continue
            more += 1
            if settle and (lines_todo or more) and ctx.t < t_cut - 15:
                yield from _settle(ctx, to_arm, "settle_a")
        if not (more and ok_all and ctx.t <= T_LOOK - 10):
            break
        rnd += 1  # MORE: after version 2's schedule, one look and its strips, then one line, and so on while there is time
        lines_todo = [lines[rnd % 2]]
    ctx.result["strokes_more"] = more


def sweep_resume(ctx, Z):
    """Development / training: the sweep alone, from a state that was saved at the 'sweep_start' hook (the simulator put back there)."""
    yield from _sweep(ctx, Z)
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "stroke"})
    yield from _finish(ctx, Z["giver"], Z["to_arm"])
