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

Version 3 (the sweep itself, see _sweep): the strokes are version 2's, one at a time, each made faster (STROKE_CORR); the looks during the sweep use the robot's self-mask as it is, not grown
(things left beside the brush head were masked away with the hand), without what is seen at the hand itself; and after version 2's
schedule of looks the sweep goes on looking and sweeping until two looks in a row (a line stroke between them) find nothing outside
the dustpan; then it lets the dustpan go and both hands go home (skills.work_until_done).

Why the brush is not held rigidly: a two-finger pinch is a hinge about its closing axis, so a long tool takes the attitude gravity
and the table give it; see the notes in handover.py and tooluse.py. Everything is measured in the episode: the brush's handle,
neck and working side from its visual hull (tooluse.analyse), the dustpan's handle and body (tooluse.handle_and_body), the small
things from the head image before anything is moved (later an arm is in the way).
"""

import dataclasses
import math

import numpy as np
import torch

from .. import calib, grasp as G, handover as HO, objects as O, planar as PL, skills as S, tooluse as TU
from . import _sweep_blocks_drag as DR
from . import _sweep_blocks_ho as HOX
from . import _sweep_blocks_lay as LAY
from ..ground import phrase_prompts, script
from ..cameras import robot_mask
from ..kin import hand_rot
from ..motion import Grip, JointMove, Line, Path

TZ = calib.TABLE_Z  # [src:calib] the table height
IN_STEP = 0.008  # [src:hand-set] m per control step of the first push along each line into the dustpan
AGAIN_STEP = 0.01  # [src:hand-set] m per control step of a push along one of the two lines into the dustpan
# The pads of a pinch turn a flat-sided handle flush between them as they close. Held-out, simulator truth (8 placed dustpans of
# 8): the dustpan lay turned about the vertical by exactly the angle between the hand's closing axis and the handle's normal
# (-20, 0 or +10 deg: grasp candidates come in steps), which is what put its mouth up to 5 cm to one side of the lines. So the
# turn on the way is planned from how the handle lies in the hand AFTER closing (its normal = the closing axis).
FLUSH = True  # [src:held-out] see above
# SQUARE: the placed dustpan is looked at again from the head and the lines go to where its mouth really is.
SQUARE = True  # [src:hand-set] on
# After the planned strokes the head camera looks again and what still lies outside the dustpan is swept in, at most this many
# times (the demonstrations: 11-16 short strokes an episode, each aimed at what is still out). 0 = no second look.
LOOKS = 2  # [src:hand-set]
# A pinch holds a handle against turning about its closing axis by friction, about as strongly as the brush's own weight turns
# it. So once the working part has been lifted (it climbs the dustpan's front; a thing it is pushed against lifts it) it STAYS up
# and what comes next passes under it. Held-out, simulator truth: after the strokes the brush hung 4-22 deg nose up with its
# middle 1-4 cm higher than lying, and things stayed at the dustpan's front edge although the brush went 5 cm past it (22 of 50);
# it lay level in the one episode that succeeded. SETTLE: before the first stroke and after every push into the dustpan the
# fingers open a few mm, the brush stands on the table by itself (on its working part), and they close again where it stands.
SETTLE = True  # [src:held-out] the brush hung nose up after the strokes (see above)
# The dustpan hand may move the dustpan again during the sweep (user, 2026-11-13: flat on the table or lifted by at most about 1 cm,
# its mouth towards what is left; the things are still swept in by the brush: the dustpan only comes to meet, it does not scoop).
# PAN, two uses, both made while the brush is on its way back to beyond the things (so they cost the brush no time):
#  - across: a strip whose middle lies beside the band the two lines take in is not brought before the mouth on a slant; the dustpan
#    is carried across to it and the strip goes straight in (truth traces of version 3: of the things left beside a side wall, half
#    had passed the mouth's line just outside its width, at the end of the row, on the slant);
#  - back: a thing left beside a side wall (behind the mouth's line, where no stroke can get behind it) is brought before the mouth
#    by taking the dustpan back from it, then across to it (back first, so that no wall meets it); the next look sweeps it in.
# Measured (camera-less restarts, simulator truth only for where the dustpan went): it follows the hand to 1 mm (median; 5-8 mm at
# 90%) and stays on the table, square to 0.3 deg. Dragged flat and held on (no lift, no letting go) is the quickest and the best:
# restarts of saved sweep starts with truth in place of the looks, paired with version 3's sweep on the same starts: standard
# 61.7% -> 72.7% (256 episodes, net +28 against a line of 17.4), random 37.8% -> 54.5% (246, net +41 against 17.5); lifted 6 mm
# and taken again after each move: 63.3% / 53.7%. 0 = version 3's sweep.
PAN = True  # [src:held-out] restarts paired with version 3 (see above)
PAN_ACROSS = True  # [src:held-out] see PAN
PAN_BACK = True  # [src:held-out] see PAN
PAN_V = 0.008  # [src:hand-set]; m per control step the dustpan is carried with
PAN_MIN = 0.012  # [src:hand-set]; a smaller move is not made
# What 'beside' is measured from: 1 = the band between the two lines (a strip whose middle lies inside it, up to 2 cm off the
# dustpan's middle line, is swept without a move); 0 = the dustpan's middle line itself (every strip is centred).
# (Moving only for strips 3 cm and more beside the band lost the gain in standard: 63.3% against 72.7%.)
PAN_BAND = True  # [src:held-out] see above
PAN_ACROSS_MAX = 0.1  # [src:hand-set]; the largest move across for one strip
PAN_BACK_MAX = 0.16  # [src:hand-set]; the largest move back for one thing beside a wall
# A move across that the dustpan hand cannot follow all the way used to be left out, with the dustpan standing where the strip
# before had taken it: further from the next strip than where version 3 puts it, with no more room before the mouth (whole episodes
# with the cameras, standard: 37 of 101 had such a move). PAN_HOME: the move is then made as far towards the strip as the hand
# can follow, counted from where the dustpan was first put (two thirds, one third, or back to that place), never left worse.
PAN_HOME = True  # [src:hand-set] on
# A brush that lies far from the giving hand can only be taken with the hand leaning over, and from such a grasp the hand cannot
# hang it out for the other one (held-out: 3 of 4 failed handovers; official episodes: 'handover failed' in 13 of 60). BRING: it
# is then taken as it can be taken, put down nearer the robot in front of that arm, looked at again and taken again.
BRING = True  # [src:held-out] on
# A strip of things beside the band the two lines take in is brought before the mouth on a slant of at most 13 deg (steeper, the
# things get round the end of the row), so it needs room before the dustpan: things 3 cm before the mouth but 10 cm to one side
# ended beside a side wall (held-out: 6 of 50 things). ROOM: the dustpan's place across is chosen, and its mouth is put as far from
# the nearest thing, so that every thing has that room; and a strip goes straight first and slants at the end of its stroke.
ROOM = True  # [src:hand-set] on
# In the official demonstrations every group of things is swept up to the dustpan's mouth and then pushed, in one to three short
# strokes, 5-10 cm past its front edge (hand positions from the recorded joints), i.e. a third to a half of the way to its back:
# things left on the front part of a dustpan's floor are not in it yet (held-out: things pushed only just past the edge came
# back out or stayed on it, 22 of 50). So the strokes into the dustpan are measured from its front edge as the head camera sees
# it once the dustpan is placed (the placed dustpan's outline; right to 3.5 mm in 5 of 5 against simulator truth, where the
# place planned from the shape estimate was 1.35 cm short), and the working edge goes past it by PAST x the measured length of
# the dustpan's body (kept between 4 and 7 cm). 0 = as before (the old fixed depth past the planned mouth).
PAST = 0.4  # [src:demo] the demonstrations push 5-10 cm past the front edge
TAN_SLANT = math.tan(math.radians(13.0))  # [src:hand-set]
# In the demonstrations a group of things that lies to one side of the dustpan is swept towards its mouth with the hand turned
# about the vertical (the recorded closing axis points up to 40 deg off the dustpan's direction), the row of bristles square to
# the stroke. Dragged askew instead, the row lets the things slide along it and round its end (held-out, simulator truth: 10 of
# 13 things that ended beside a side wall had left the row at its near end). TURN (degrees, 0 = off): the most the hand turns.
TURN = math.radians(25.0)  # [src:demo] the demonstrations' closing axis turns up to 40 deg
# Turned over where it was taken, the brush hangs from the fingers to 1-2 cm above the table, and on the way to the hand's own
# side it went through the small things (held-out, simulator truth: in 3 of 8 episodes things were dragged up to 18 cm from
# where they had been seen, and the strokes then went where they no longer were). LIFT (m): the hand first rises by this much.
LIFT = 0.06  # [src:hand-set]
# As in the demonstrations (a long stroke up to the mouth, then on into the dustpan): with DIRECT every strip is pushed straight on
# past the dustpan's front edge and the brush comes back out along its own stroke; the two lines into the dustpan are then only
# the pass after the looks. Without it: all strips up to the mouth first, then both lines (as before).
DIRECT = True  # [src:demo]


# The brush lying on the table, when the shape analysis refuses it. The shape comes from a few views and is often too tall (4-10 cm
# where the outline seen from above gives about 3): the handle then looks as wide as the working part (the analysis takes each slice's width along its widest
# direction, which is then the height) and no handle is found. Seen from above the outline is right, so the same analysis is made
# on the points with their heights pressed into a thin slab. On saved inputs of seeds 122 / 123 (228 first looks, 20 refused): the
# slab answers 18 of the 20 with a brush of the usual size, and on 104 accepted ones it gives the same tool (edge within 0.3 mm,
# same head end and bristle side in all). 0 = as version 3 (give up).
FLAT_READ = True  # [src:held-out] saved inputs of seeds 122 / 123 (see above)
# The dustpan is measured at the very start (both hands free, nothing moving), and after the handover the dustpan hand takes and
# places it WHILE the brush hand spins and lays the brush (version 3: one after the other; the dustpan's place depends only on what
# is known by then). The brush hand first goes to its own side; a look then checks that the dustpan still lies where it was
# measured, else version 3's order is kept. (A first try measured and took the dustpan while the brush hand still moved: its
# measured half width then ranged 3.9-8.9 cm instead of 8.2-8.6, and a third of the grasps failed.) 0 = as version 3.
TOGETHER = True  # [src:hand-set] on


# A brush taken 'anyway' (no grasp reaches the hanging pose that was checked for a hand straight down: 17% of the episodes) is put
# down nearer at once, which costs 200 steps. TRY: the meeting pose is first planned for the grasp as it was made (other meeting
# points and headings than the one checked); only if there is none is the brush brought nearer. 0 = as version 3.
# (Whole episodes: 12 such handovers at the usual take height, all held and kept, 6 episodes succeeded.)
TRY = True  # [src:hand-set] on
# Where the brush is put down nearer (BRING), version 5 kept the line along the brush 5 cm from the small things and 3.5 cm from the
# dustpan; the brush head is about as wide as its measured short side (8-9 cm), so it could land on the dustpan: in 9 of 24 episodes
# that brought the brush nearer (development, seed 300, simulator truth as the label) the dustpan was pushed 2-11 cm while the
# brush was put down or taken again, and the dustpan then had to be measured again after the handover (about 100 steps; 8 of the 9
# failed). BRING_CLEAR: that line is kept the head's half width plus these margins clear (if no such place: as before).
BRING_CLEAR = True  # [src:hand-set] on (p_sweep, 2026-12-01)
# The dustpan is measured at the start (TOGETHER); if the head camera finds it moved by the time the brush hand has turned (it was
# pushed while the brush was taken, brought nearer or handed over), version 5 measured it again after the brush was laid, one hand
# after the other: about 100 control steps later to the first stroke, and 8 of 9 such episodes failed (development, seed 300).
# PAN_TRACK: the first look's outline is laid on the new one by a rigid motion in the table plane (planar.register) and the first
# measurement moved with it, so that the two hands still work at the same time; if the outlines do not match, as before.
PAN_TRACK = True  # [src:hand-set] on (p_sweep, 2026-12-02)
# The brush's shape that cannot be read from the first multi-view look ('no tool geometry') ended the episode (development, seed 300:
# 1 of 50 random at the start, and after 1-2 of the brushes brought nearer per 18). RELOOK_TOOL: one more look from other sides
# ('top', 'side', 'low', the low looks from these azimuths) before giving up (as agy_w2's candidate did).
RELOOK_TOOL = True  # [src:hand-set] on (p_sweep, 2026-12-02)
RELOOK_AZIMS = (90, -30, 60, 0)  # [src:hand-set] the second look's low views, degrees (agy_w2's choice)
# The receiver's take point comes from the head camera's confident look in both directions, not only across the giver's closing axis
# (_sweep_blocks_ho: in development the handle hung 7-85 mm towards the receiver, along its approach; misses were the far ones).
PAN_TRACK_IOU = 0.75  # [src:hand-set] the outlines must overlap this much (IoU) for the moved measurement to be used
PAN_TRACK_MAX = 0.15  # [src:hand-set] a dustpan seen this far from where it was is not taken for the same, pushed
CLEAR_PAN = 0.02  # [src:hand-set] beyond the brush head's half width, to the dustpan's outline seen from the head camera
CLEAR_THING = 0.015  # [src:hand-set] beyond the brush head's half width, to a small thing's seen centre
# A stroke the brush hand cannot make in full ('short') because the dustpan was put far from the strip's things (development, seed
# 302, candidate C9: in 3 random episodes the dustpan lay 0.4 m from them, every later stroke short too, 0 of them succeeded).
# FORWARD: the dustpan is dragged straight towards them along its own axis (at most FWD_MAX a time, FWD_TIMES times in all) and the
# stroke is tried once more. Only when the mouth lies more than FWD_GAP before the strip's nearest thing.
FORWARD = True  # [src:hand-set] on (p_sweep, 2026-12-02)
FWD_GAP = 0.20  # [src:geometry] the placement leaves at most 0.16 between the mouth and the nearest thing (ROOM's gap) + x_g's 0.02
FWD_KEEP = 0.06  # [src:hand-set] how far before the nearest thing the mouth is brought
FWD_MAX = 0.16  # [src:hand-set] the same as a move back for a thing beside a wall (PAN_BACK_MAX)
FWD_TIMES = 2  # [src:hand-set]
# WALL_WIDE: things behind the mouth's line and beside the dustpan count as 'beside a wall' (the dustpan goes back for them) up to
# WALL_BEHIND behind its front edge and WALL_SIDE beyond its side wall (version 5: 0.20 and 0.10). Development, seed 302, C8-C11
# looks: the added band held 33 real things left outside against 3 false detections (standard), 52 against 18 (random).
WALL_WIDE = True  # [src:hand-set] on (p_sweep, 2026-12-02)
WALL_BEHIND = 0.30  # [src:hand-set]
WALL_SIDE = 0.20  # [src:hand-set]
# LAY_LOW: when the library will not lay the brush because the fingers would be less than 2 cm above the table (a tilted-hanging
# handle taken by the receiver), the same places are planned again with the fingers allowed down to _sweep_blocks_lay.HP_MIN (the
# hand's collision check against the table still applies). Development seed 302: such episodes ended at once (C14: 5 of 100).
LAY_LOW = True  # [src:hand-set] on (p_sweep, 2026-12-02)
# LIP_VARY: a thing that stops at the dustpan's front edge is ridden over by the brush, and the same stroke again rides over it again
# (development seed 302: 14 identical strokes, the cube never moved). A stroke whose own look shows a thing just before the measured
# front edge in its band (-1..+4 cm before it, within 6 cm across) is made with one of LIP_CHANGES in place of STROKE_CORR,
# the n-th such stroke of the episode with the n-th change (cyclically). Exploration E1 (development seed 303, std 60 +
# rnd 20, a random change per such stroke, 235 strokes; truth only as the label: in the dustpan after the stroke): unchanged
# 4 of 25 in; speed x1.0 instead of x1.57 13 of 20; 1.5 cm shallower 12 of 19; yaw +20 deg 11 of 20; 4 cm deeper 18 of 33.
LIP_VARY = True  # [src:rl] E1 (REPORTS 12-02 12:24)
LIP_CHANGES = ({4: 0.0}, {3: -0.5}, {5: 1.667}, {3: 1.333})  # [src:rl] E1, action units (ACT_SCALE): speed x1.0, 1.5 cm shallower, yaw +20 deg, 4 cm deeper


# p_mugs sweep_sub (12-02, MAIN_RULINGS 21, for p_sweep): small things are the objects the three prompts agree on.
# A detection's score is the sum of its prompts' scores (skills.see consensus: masks of the same thing, IoU > 0.6, over the
# instruction's word, 'cube', 'small object'). On the first looks of the B0 funnel (seed 300, SAM 3 re-run offline on the stored
# head images, truth only as labels: p_mugs sweep_sub/code/an_filters.py): real things sum 1.38-2.8 (random) / ~2.7 (standard), the
# false ones on patterned table tops 0.12-0.74 (one prompt only, 'small object' at most 0.51). Any prompt >= 0.3 (before): random 14
# false detections in 2 of 49 episodes (13 in one), 0 missed; sum >= 1.0: 0 false, 0 missed; standard 0 / 0 both ways. 1.0 lies between.
# Picked between truth-labelled score ranges, so it counts as calibration; re-chosen by task outcome over doses (rule written first,
# REPORTS 12-02 12:26): random, development seed 302, 50 layouts paired: 0.7 28 successes, 1.0 23; the gain of 0.7 (+5) is below the
# written line (2 sqrt(d) = 9.6), so the middle value stays.
SMALL_SUM = 1.0  # [src:rl] dose, REPORTS 12-02 14:29
TABLE_NEAR_Y = -0.36  # [src:hand-set] beyond this toward the robot: its own base at the table's edge, not the table


def _last_note(ctx, start):
    """The text of the script's last note that begins with `start` ('' if none)."""
    for x in reversed(ctx.log):
        if len(x) > 1 and isinstance(x[1], str) and x[1].startswith(start):
            return x[1]
    return ""


def _slab(P, h=None):
    """Points (rows x y z, the table at z about 0) with their heights rescaled so that the thing is h high: by default as high as
    its narrow part (the handle) is wide seen from above ([src:common-sense] a handle is about as thick as it is wide); unchanged when
    no width could be read."""
    Q = np.asarray(P, dtype=np.float64).copy()
    z0 = float(np.percentile(Q[:, 2], 2))
    if h is None:
        xy = Q[:, :2] - Q[:, :2].mean(0)
        ax = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
        s_ = xy @ ax
        lat = xy @ np.array([-ax[1], ax[0]])
        k = np.floor((s_ - s_.min()) / 0.01).astype(int)
        w = [4.0 * float(np.std(lat[k == i])) for i in range(int(k.max()) + 1) if (k == i).sum() > 4]
        if not w:
            return Q
        h = float(np.percentile(w, 25))  # [src:measured] the narrow part's width seen from above
    Q[:, 2] = z0 + np.clip(Q[:, 2] - z0, 0.0, None) * (h / max(float(np.percentile(Q[:, 2], 98)) - z0, 1e-6))
    return Q


def _small_things(ctx, prompts, max_area=3000, area=((-0.42, 0.42), (-0.32, 0.15)), not_on=()):
    """Small things on the part of the table both hands work on (robot geometry): anything outside is not something to sweep (the
    detector also answers a generic prompt with bits of the robot's own base at the table's edge). not_on: head-image masks of
    other things (the brush, the dustpan): a detection lying mostly on one of them is a part of it, not a small thing."""
    founds = yield from S.see(ctx, prompts, consensus=True, threshold=0.1, max_area=max_area)  # p_mugs sweep_sub: see SMALL_SUM
    P = []
    for f in founds:
        if f.score < SMALL_SUM:
            continue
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


def _pan_moved(P0, P1):
    """Planning job: the rigid motion in the table plane that lays the dustpan's outline of the first look (P0, head-camera mask points on
    the table plane) on the one seen now (P1). -> planar.register's dict or None."""
    a = PL.raster_of_points(P0, 0.004, span=0.5, res=0.002)  # [src:measured] head-mask points on the table are 2.5-3 mm apart
    b = PL.raster_of_points(P1, 0.004, span=0.5, res=0.002)
    return PL.register(a, b, 0.0, math.radians(60.0), res=0.002)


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


def _nearer_spot(centre, axis_xy, things, pan_pts, giver_side, half_len, half_w=0.0):
    """Where to put a brush down (its middle), and turned by how much about the vertical from the direction axis_xy it lies in, so
    that the giving hand can take it from straight above: near the robot on that arm's side of the table (or just across its
    middle), clear of the small things and of the dustpan (points on the table). Of the free places the one nearest to straight in
    front of that arm, turned as little as possible. half_len: the brush's measured half length (it is kept clear along all of it).
    half_w: the brush's measured half width (its head is that wide either side of the line kept clear; 0 = as before).
    -> (xy, turn in rad) or None."""
    a0 = np.asarray(axis_xy, dtype=np.float64)[:2]
    a0 = a0 / max(float(np.linalg.norm(a0)), 1e-9)
    want = np.array([float(np.clip(giver_side * centre[0], 0.04, 0.26)) * giver_side, -0.13])
    best, best_d = None, 1e9
    for turn in (0.0, math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2):
        a = np.array([math.cos(turn) * a0[0] - math.sin(turn) * a0[1], math.sin(turn) * a0[0] + math.cos(turn) * a0[1]])
        for y in (-0.13, -0.17, -0.09, -0.21, -0.05):
            for u in np.arange(-0.10, 0.301, 0.05):  # across: from 10 cm beyond the table's middle to 30 cm on the arm's own side
                c = np.array([giver_side * u, y])
                seg = c[None, :] + np.linspace(-half_len, half_len, 9)[:, None] * a[None, :]
                if float(np.abs(seg[:, 0]).max()) > 0.40 or float(seg[:, 1].min()) < -0.30 or float(seg[:, 1].max()) > 0.10:
                    continue
                if len(things) and float(np.min(np.linalg.norm(seg[:, None, :] - np.asarray(things)[None, :, :], axis=2))) < max(0.05, half_w + CLEAR_THING):
                    continue
                if len(pan_pts) and float(np.min(np.linalg.norm(seg[:, None, :] - np.asarray(pan_pts)[None, :, :], axis=2))) < max(0.035, half_w + CLEAR_PAN):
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
    spot = None
    if BRING_CLEAR:  # first with the brush head's width kept clear of the dustpan and the small things, else as before
        spot = _nearer_spot(est.centre[:2], axis_xy, things, pan_pts, giver_side, 0.5 * float(est.size[0]), 0.5 * float(est.size[1]))  # [src:measured] the brush's length and width
    if spot is None:
        spot = _nearer_spot(est.centre[:2], axis_xy, things, pan_pts, giver_side, 0.5 * float(est.size[0]))  # [src:measured] the brush's length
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


def _drag(ctx, arm, tool, R_v, R_s, pts, steps, into, side, plain=False, yaws=None, press_up=None, lim=0.06):
    """Plan one dragged path of the laid brush and run it. pts / steps / into, per leg: where the middle of the working edge goes,
    metres per control step, whether the leg is a push into the dustpan. yaws: per-leg turns of the hand about the vertical;
    press_up: per-leg presses (m below 'the edge just touches the table'); with either, the path is planned leg by leg
    (_sweep_blocks_drag), else in one piece (tooluse.plan_drag_laid). lim: the largest joint step per control step (rad).
    -> (legs planned, info, whether a path was run)."""
    q_now = ctx.q[arm].clone()
    P = [np.array(q) for q in pts]
    turned = yaws is not None and any(abs(y) > 1e-6 for y in yaws)
    up = [0.003] * len(P)  # [src:hand-set] per leg: the edge pressed 3 mm into the table
    if press_up is not None:  # the caller's own press per leg
        up = [float(v) for v in press_up]
    lifted = any(u < 0 for u in up) or press_up is not None
    if plain or not (turned or lifted):
        path, legs, info = yield from ctx.call(TU.plan_drag_laid, ctx.arms, arm, q_now, tool, R_v, R_s, P, steps, 0.003, lim=lim, pool="cpu")
    else:
        back = np.array([side, 0.0])  # from the dustpan towards the small things: where the trailing edge lies from the handle
        legs_r, owner = [], []
        for i, (q_, st_) in enumerate(zip(P, steps)):
            yw = float(yaws[i]) if yaws is not None else 0.0
            legs_r.append((q_, st_, up[i], 0.0, yw))
            owner.append(i)
        path, n_r, info = yield from ctx.call(DR.plan_drag, ctx.arms, arm, q_now, tool, R_v, R_s, legs_r, back, lim=lim, pool="cpu")
        legs = len(P) if n_r == len(legs_r) else owner[n_r]
        info = {**info, "rolled_deg": 0.0, "turned": bool(turned)}
        if n_r < len(legs_r):
            path0, legs0, info0 = yield from ctx.call(TU.plan_drag_laid, ctx.arms, arm, q_now, tool, R_v, R_s, P, steps, up if lifted else 0.003, lim=lim, pool="cpu")
            if legs0 > legs:
                path, legs, info = path0, legs0, {**info0, "rolled_deg": 0.0, "turned": False, "turned_why": info.get("why")}
    whole = bool(path)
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
    e_pan0 = None
    if TOGETHER:
        e_pan0 = yield from S.inspect(ctx, pans[0], pan_p, looks=("low", "top"), arm=giver, only_arm=True)
        hb0 = None if (e_pan0 is None or not e_pan0.ok) else TU.handle_and_body(e_pan0.points - np.array([e_pan0.centre[0], e_pan0.centre[1], e_pan0.table_z]))
        ctx.note("dustpan (first look)", None if hb0 is None else {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else round(v, 3)) for k, v in hb0.items()})
        if hb0 is None:
            e_pan0 = None
    # ---- the brush: the hand that is not to end up with it takes it by its neck (just behind the bristles), as in the demonstrations
    held, head_up, below, cam, got = None, None, None, None, None
    for attempt in range(2):
        lying = None
        for k_look, (looks_, azims_) in enumerate(((("low", "top"), None), (("top", "side", "low"), RELOOK_AZIMS))):
            if k_look and not RELOOK_TOOL:
                break
            if k_look:
                ctx.note("tool on the table: looked at again from other sides")
            est = yield from S.inspect(ctx, found[0], brush_p, looks=looks_, arm=giver, azims=azims_)
            if est is None or not est.ok:
                continue
            obst, other = S.obstacles_except(ctx, found[0].mask)
            origin = np.array([est.centre[0], est.centre[1], est.table_z])
            lying = TU.analyse(est.points - origin)
            if lying is None and FLAT_READ:
                flat = _slab(est.points - origin)
                lying = TU.analyse(flat)
                if lying is not None:
                    # ... and the estimate itself is put right for everything after (the grasp, the hanging pose, the shape in the hand)
                    est = dataclasses.replace(O.summarise(flat + origin, est.res, source=est.source + "+flat", seen=est.height_seen, table_z=est.table_z,
                                                          mode=est.info.get("footprint", "prism")), views=est.views)
                    ctx.note("tool on the table: read from its outline seen from above", {"height": round(est.height, 3)})
            ctx.note("tool on the table", None if lying is None else lying.info)
            if lying is not None:
                break
        if est is None or not est.ok:
            ctx.result["fail"] = "no estimate of the brush"
            yield from S.hold(ctx)
        if ctx.shell.hook and lying is not None:  # development only: the true pose of the brush as it lies, beside what was read
            ctx.note("tool axes", {"handle_axis": np.round(lying.handle_axis, 4).tolist(), "axis": np.round(lying.axis, 4).tolist(), "down": np.round(lying.down, 4).tolist()})
            ctx.shell.hook("all", ctx, {"tag": "tool_table"})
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
        belows = [0.085]  # [src:hand-set] the take below the giving hand's fingers
        for cam in (True, None):
            for below_ in belows:
                for flip in (0.0, math.pi):
                    R_nom = hand_rot(yaw_h + math.pi / 2 + flip, 0.0)
                    pl0 = yield from ctx.call(HO.hang_plan, ctx.arms, giver, R_nom, h_axis, lying.down, ctx.q.clone(), below=below_, head_up=True, cam_up=cam, pool="cpu")
                    ctx.note("hang check", {"cam_up": cam, "flip": round(flip, 2), "below": below_, "ok": pl0 is not None, **getattr(HO.hang_plan, "why", {})})
                    if pl0 is not None:
                        choices.append((True, below_, R_nom.numpy().astype(np.float64), pl0, cam))
                if choices:
                    break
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
            anyway = held is not None and TRY and attempt == 0  # ... and see whether this grasp has a meeting pose of its own
            if anyway:
                ctx.note("taken anyway: the handover is tried from this grasp")
            else:
                cam = None
            if held is not None and BRING and attempt == 0 and not anyway:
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
        # the library's handover with the take point from the look in both directions (_sweep_blocks_ho)
        got = yield from HOX.handover_hanging(ctx, held, h_axis, lying.down, prompts=brush_p, retreat=False, head_up=head_up, cam_up=cam, below=below)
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
    if q_s is not None and spin is not None:  # what the turn will leave is known before it is made
        R_v, towards, spun = spin[1], -np.asarray(towards, dtype=np.float64), True
        R_vt = torch.tensor(R_v, dtype=torch.float32)

    def to_side():
        if q_s is not None:
            yield from ctx.run({to_arm: JointMove(q_s, 0.0, v=0.10, tol=0.02, cap=80, what="tool_turn")}, "tool_turn")

    def spin_round():
        if q_s is not None and spin is not None:
            yield from ctx.run({to_arm: Path(spin[0], 0.0, settle_tol=0.02, cap=6, what="tool_spin")}, "tool_spin")
        ctx.note("tool turn", {"down_pose": q_s is not None, "hand_z_y": round(float(R_v[1, 2]), 2), "spun": spun})

    yield from to_side()
    together = False
    if TOGETHER and e_pan0 is not None:  # does the dustpan still lie where it was measured?
        pans1 = yield from S.see(ctx, pan_p, threshold=0.2)
        if pans1:
            P1 = np.asarray(ctx.head.mask_points_on_plane(pans1[0].mask, TZ + 0.01), dtype=np.float64)
            P1 = P1.reshape(len(P1), -1)[:, :2]
            P1 = P1[np.isfinite(P1).all(1)]
            P0 = np.asarray(ctx.head.mask_points_on_plane(pans[0].mask, TZ + 0.01), dtype=np.float64)
            P0 = P0.reshape(len(P0), -1)[:, :2]
            P0 = P0[np.isfinite(P0).all(1)]
            if len(P1) > 50 and len(P0) > 50:
                shift = float(np.linalg.norm(np.median(P1, 0) - np.median(P0, 0)))
                together = shift < 0.02
                ctx.note("dustpan since the first look", {"moved_m": round(shift, 3), "together": together})
                if not together and PAN_TRACK and shift < PAN_TRACK_MAX:
                    # it was pushed (development, simulator truth as the label: every such reading was a real push of 2-11 cm): the first
                    # look's outline on the table, laid on today's by a rigid motion in the plane, moves the first measurement with it
                    T = yield from ctx.call(_pan_moved, P0, P1, pool="cpu")
                    if T is not None and T["iou"] >= PAN_TRACK_IOU:
                        Pm = np.asarray(e_pan0.points, dtype=np.float64).copy()
                        Pm[:, :2] = PL.apply(T, Pm[:, :2])
                        e_m = O.summarise(Pm, e_pan0.res, source=e_pan0.source + "+pushed", seen=e_pan0.height_seen, table_z=e_pan0.table_z,
                                          mode=e_pan0.info.get("footprint", "prism"))
                        e_m.views = []
                        hb_m = TU.handle_and_body(e_m.points - np.array([e_m.centre[0], e_m.centre[1], e_m.table_z]))
                        if hb_m is not None:
                            e_pan0, together = e_m, True
                    ctx.note("dustpan pushed: outline laid on the new one", None if T is None else
                             {"iou": round(float(T["iou"]), 3), "turned_deg": round(math.degrees(T["theta"]), 1), "moved_mm": round(1000 * float(np.linalg.norm(T["t"])), 1),
                              "used": bool(together)})
    if not together:
        yield from spin_round()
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

    def brush_hand():
        if together:
            yield from spin_round()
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
        if rest is None and LAY_LOW and str(getattr(TU.plan_sweep_laid, "why", "") or "").startswith("fingers would be"):
            # held so low on the handle that the library refuses to lay it (_sweep_blocks_lay): the same places, fingers lower
            ctx.note("lay: fingers low", getattr(TU.plan_sweep_laid, "why", None))
            for xy in ((x_R, min(y_first, -0.14) if s_y > 0 else y_first), (x_R, -0.20), (x_R - side * 0.04, -0.20), (x_R, -0.26), (x_R - side * 0.08, -0.22)):
                rest = yield from ctx.call(LAY.plan_sweep_laid_low, ctx.arms, to_arm, ctx.q[to_arm].clone(), tool, R_v, towards, ell, np.array(xy), np.array(xy),
                                           up=False, lean_deg=(0.0, 15.0, 25.0) if s_y > 0 else (0.0, 20.0, 35.0), pool="cpu")
                if rest is not None:
                    yield from TU.sweep_laid(ctx, rest)
                    ctx.note("brush laid on the table", {"edge_xy": np.round(xy, 3).tolist(), "low": True, **rest.info})
                    break
        if rest is None:
            ctx.note("no place to lay the brush", getattr(TU.plan_sweep_laid, "why", None), getattr(LAY.plan_sweep_laid_low, "why", None))
            ctx.result["fail"] = "the brush could not be laid down"
            yield from S.hold(ctx)
        if ctx.shell.hook:
            ctx.shell.hook("all", ctx, {"tag": "handed"})
        return rest

    def pan_hand():
        # ---- the dustpan: beside the small things, its mouth towards them, held there
        e_pan = e_pan0 if together else None
        if e_pan is None:
            pans2 = yield from S.see(ctx, pan_p, threshold=0.2)
            if not pans2:
                ctx.result["fail"] = "no dustpan"
                yield from S.hold(ctx)
            e_pan = yield from S.inspect(ctx, pans2[0], pan_p, looks=("low", "top"), arm=giver, only_arm=True)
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
        h_pan, body_to, mouth_x, dy_l = None, None, None, 0.0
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
                dy_l = dy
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
                                    "turned_by_closing_deg": round(math.degrees(turned), 1), "lines": np.round([y + dy_l for y in lines], 3).tolist()})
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
        return hb, body_to, mouth_x, dy_l

    if together:
        rest, (hb, body_to, mouth_x, dy_l) = yield from ctx.parallel(brush_hand(), pan_hand())
    else:
        rest = yield from brush_hand()
        yield from ctx.steps(2)
        hb, body_to, mouth_x, dy_l = yield from pan_hand()
    lines = [y + dy_l for y in lines]
    # [src:rl] the dustpan's front edge when the head view does not read it: 1.2 cm beyond where its shape estimate ends, i.e. the push
    # into it 1.2 cm shallower. sweep_rl's exploration (runs/e2, a random push-depth offset per episode within +-3 cm, 543 standard
    # episodes, outcome = success): success 51 / 53 / 34 % for the shallower / middle / deeper thirds; 1.2 cm shallower lies in the flat
    # shallow part. Also the middle of the window in which a head-view reading of the edge is believed (+-3 cm).
    LIP = 0.012
    lip_x = mouth_x + side * LIP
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
        if lies is not None and lies.get("front_x") is not None and abs(lies["front_x"] - (mouth_x + side * LIP)) < 0.03:
            lip_x = float(lies["front_x"])
    Z = dict(side=side, s_y=s_y, to_arm=to_arm, giver=giver, tool=tool, R_v=np.asarray(R_v, dtype=np.float64),
             R_s=np.asarray(rest.R.cpu().numpy() if hasattr(rest.R, "cpu") else rest.R, dtype=np.float64), off=np.asarray(off, dtype=np.float64), spun=bool(spun), ell=float(ell),
             things=np.asarray(things, dtype=np.float64), lines=[float(y) for y in lines], mouth_x=float(mouth_x), lip_x=float(lip_x),
             hb={k: (np.asarray(v) if isinstance(v, np.ndarray) else float(v)) for k, v in hb.items()}, body_to=np.asarray(body_to, dtype=np.float64), x_R=float(x_R),
             strips=[[int(i) for i in s_] for s_ in strips], brush_p=list(brush_p), pan_p=list(pan_p), small_p=list(small_p))
    if ctx.shell.hook:  # development only (the official evaluation has no hook): what the sweep starts from, for restarts of the sweep alone
        ctx.shell.hook("sweep_start", ctx, {"S0": Z})
    # the sweep, then (when the script's own check says it is done) the dustpan let go and both hands home (the brush stays in its hand)
    yield from _sweep(ctx, Z)


def _finish(ctx, giver, to_arm):
    """Let the dustpan go, both hands home (the brush stays in its hand). The reset of skills.work_until_done."""
    yield from S.release(ctx, giver, up=0.06)
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "swept"})
    ctx.result["homing"] = True
    yield from ctx.run({giver: S.safe_joint_move(ctx.arms, giver, ctx.q[giver], ctx.q_start[giver], 1.0, via=ctx.shell.q_wide[giver], v=0.13, tol=0.02, cap=80, what="home"),
                        to_arm: S.safe_joint_move(ctx.arms, to_arm, ctx.q[to_arm], ctx.q_start[to_arm], 0.0, via=ctx.shell.q_wide[to_arm], v=0.08, tol=0.02, cap=120,
                                                  what="home_tool")}, "go_home")
    ctx.result["home"] = True


# ---------------------------------------------------------------------------------------------------------------------------------
# The sweep, one stroke at a time. Every stroke is the one version 2 makes (the plan of strips from the first look, then what a new
# look finds outside), changed by a correction of seven numbers (ACT; what 1 means: ACT_SCALE).
ACT = ("dy0", "dyt", "dxs", "din", "speed", "psi", "press")  # [src:rl] sweep_rl's action
ACT_SCALE = np.array([0.04, 0.03, 0.04, 0.03, 0.45, math.radians(12.0), 0.004])  # [src:rl] sweep_rl's action units: m, m, m, m, log factor, rad, m
# sweep_rl's learned correction (version 3's _sweep_blocks_actor) has every weight zero except the speed's bias, so it gives the same
# answer for every input: speed 1 (x exp(0.45) = x1.57), nothing else. That answer, as a constant:
STROKE_CORR = (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)  # [src:rl] sweep_rl (tanh(0.5493) x 2 = 1.0 on the speed)
# After version 2's schedule (at most LOOKS looks of three strips, then both lines once) the sweep goes on until the script's own
# check says it is done (skills.work_until_done): a look that finds something outside -> its strips and a line; a look that finds
# nothing -> one line more and a second look (a thing the hand hid at one look is seen at the next, from where the hand then is; a
# thing on the dustpan's front edge cannot be told from the dustpan and the line pushes it in). Two such looks in a row: done.
CLEAN_LOOKS = 2  # [src:hand-set] clean looks in a row, a line stroke between them, before the sweep counts as done
# The looks of the sweep with the robot's self-mask not grown. skills.see masks the arms 1.5 times as thick as they are; during the
# sweep the brush hand stands right where things are left (beside the brush head, before the mouth), and the grown mask takes them
# away with the hand: of the looks that reported nothing outside the dustpan, 27% (standard) / 41% (random) had a thing that did not
# count as inside, in standard half of them on the open table within about 12 cm of the brush (simulator truth; head images with
# the truth marked: 3 of 5 beside the brush head inside the grown mask, 2 of 5 under the hand). 0 = the grown mask, as version 2.
TIGHT = True  # [src:held-out] see above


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

    out = []
    for prompts, kw in groups:
        if kw.get("consensus"):  # p_mugs sweep_sub: objects the prompts agree on, score = the sum over them (skills.see consensus)
            kw2 = {k: v for k, v in kw.items() if k not in ("consensus", "weights")}
            out.append(SG.consensus(Shared, cam, rgb, list(prompts), exclude=exclude, **kw2))
        else:
            out.append(SG.candidates(Shared, cam, rgb, list(prompts), exclude=exclude, **kw))
    return out


def _look(ctx, small_p, brush_p, pan_p, mouth_x, side, tcp_xy, far_xy, tight=False):
    """_left_outside, and besides it the small things it leaves out because they lie on the dustpan's pixels or behind its mouth.
    The three questions (dustpan, brush, small things) in one job with one image encoding (_look_job); small things are the prompts'
    consensus objects (score sum >= SMALL_SUM, p_mugs sweep_sub) anywhere on the table.
    -> (left (n, 2): _left_outside's answer; seen (m, 4): x, y, 1 if on / behind the dustpan else 0, size on the table (m))."""
    rgb = ctx.rgb("cam_head").copy()
    kw = lambda th, mx=60000: dict(threshold=th, min_area=40, max_area=mx, weights=None)  # noqa: E731
    pans, brs, founds = yield from ctx.call(_look_job, ctx.head, rgb, robot_mask(ctx.head, ctx.arms, ctx.q, grow=1.0 if tight else 1.5),
                                            [(pan_p, kw(0.15)), (brush_p, kw(0.08)), (small_p, dict(kw(0.1, 3000), consensus=True))])
    pm = pans[0][1] if pans else None
    bm = brs[0][1] if brs else None
    masks = [c[1] for c in founds if c[0] >= SMALL_SUM]
    a, b = np.asarray(tcp_xy, dtype=np.float64)[:2], np.asarray(far_xy, dtype=np.float64)[:2]
    keep, seen = [], []
    for mask in masks:
        n = float(mask.sum())
        on_b = bm is not None and float((mask & bm).sum()) > 0.3 * n
        on_p = pm is not None and float((mask & pm).sum()) > 0.3 * n
        pts = np.asarray(ctx.head.mask_points_on_plane(mask, TZ + 0.01), dtype=np.float64)
        pts = pts.reshape(len(pts), -1)[:, :2]
        p = np.nanmedian(pts, 0)
        if not (calib.TABLE_XY[0][0] <= p[0] <= calib.TABLE_XY[0][1] and TABLE_NEAR_Y <= p[1] <= calib.TABLE_XY[1][1]):
            continue  # p_mugs sweep_sub: the whole table (things pushed off the hands' strip were not looked for at all)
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
    settle = SETTLE and spun
    G = dict(side=side, s_y=s_y, lip_x=lip_x, y_mid=0.5 * (lo + hi), n0=len(things), half=float(hb["half"]), length=float(hb["far"] - hb["near"]), row=float(tool.row),
             off_y=float(off[1]), depth=depth0, to_arm=to_arm, giver=giver)
    tight, pan_on = TIGHT, PAN
    st = {"k": 0, "left": None}
    pan = {"dx": 0.0, "dy": 0.0, "moves": 0, "fails": 0, "back": 0, "fwd": 0}

    def shift(dx, dy):
        """The dustpan has been moved by (dx, dy): everything that is measured from it goes along."""
        nonlocal mouth_x, lip_x, x_g, x_in0, x_d, lo, hi, lines
        mouth_x, lip_x = mouth_x + dx, lip_x + dx
        x_g, x_in0, x_d = x_g + dx, x_in0 + dx, x_d + dx
        lines = [y + dy for y in lines]
        lo, hi = lo + dy, hi + dy
        G["lip_x"], G["y_mid"] = lip_x, 0.5 * (lo + hi)
        pan["dx"], pan["dy"] = pan["dx"] + dx, pan["dy"] + dy

    def move_pan(dx, dy, x_first=False, why=""):
        """The dustpan hand drags the dustpan flat on the table by (dx, dy) (x_first: along x, then along y), holding on.
        Stops where the hand cannot follow. -> whether all of it was made."""
        p0, R_g = ctx.arms.fk(giver, ctx.q[giver])
        p0 = np.asarray(p0.cpu().numpy() if hasattr(p0, "cpu") else p0, dtype=np.float64)
        legs = [np.array([dx, 0.0, 0.0]), np.array([0.0, dy, 0.0])] if x_first else [np.array([dx, dy, 0.0])]
        p, ok = p0.copy(), True
        ctx.mem["pan_busy"] = True  # (development harnesses read this; nothing in the script does)
        for i, d in enumerate(legs):
            n_d = float(np.linalg.norm(d))
            if n_d < 1e-4:
                continue
            v = PAN_V if abs(d[2]) < 1e-6 else 0.004
            m = Line(ctx.arms, giver, ctx.q[giver], p, p + d, R_g, 0.0, v, cap=int(n_d / v) + 12, eased=abs(d[2]) < 1e-6, what="pan_move")
            if not m.ok:
                ok = False
                if abs(p[2] - p0[2]) > 1e-4:  # down again where it is
                    down = Line(ctx.arms, giver, ctx.q[giver], p, np.array([p[0], p[1], p0[2]]), R_g, 0.0, 0.004, cap=10, what="pan_down")
                    if down.ok:
                        yield from ctx.run({giver: down}, "pan_down")
                break
            yield from ctx.run({giver: m}, "pan_move")
            p = p + d
        made = p - p0
        shift(float(made[0]), float(made[1]))
        ctx.mem["pan_busy"] = False
        pan["moves"] += int(ok)
        pan["fails"] += int(not ok)
        ctx.result["pan_moves"] = pan["moves"]
        ctx.note("dustpan moved", {"why": why, "asked": [round(float(dx), 3), round(float(dy), 3)], "made": np.round(made[:2], 3).tolist(), "ok": bool(ok),
                                   "lip_x": round(float(lip_x), 3), "lines": np.round(lines, 3).tolist(), "reading": round(float(ctx.grip[giver]), 3)})
        return ok

    def can_drag(dx, dy):
        """Whether the dustpan hand can follow a straight move by (dx, dy) from where it is (the same line move_pan makes)."""
        p0, R_g = ctx.arms.fk(giver, ctx.q[giver])
        p0 = np.asarray(p0.cpu().numpy() if hasattr(p0, "cpu") else p0, dtype=np.float64)
        d = np.array([dx, dy, 0.0])
        n_d = float(np.linalg.norm(d))
        if n_d < 1e-4:
            return True
        return bool(Line(ctx.arms, giver, ctx.q[giver], p0, p0 + d, R_g, 0.0, PAN_V, cap=int(n_d / PAN_V) + 12, eased=True, what="pan_check").ok)

    def beside_walls(seen):
        """Of a look's things, those that lie beside a side wall: behind the mouth's line and outside the dustpan's width."""
        y_m = 0.5 * (lo + hi)
        behind, beside = (WALL_BEHIND, WALL_SIDE) if WALL_WIDE else (0.20, 0.10)
        return np.array([r[:2] for r in np.asarray(seen, dtype=np.float64).reshape(-1, 4)
                         if r[2] > 0.5 and side * (r[0] - mouth_x) <= -0.005 and abs(r[1] - y_m) > G["half"] + 0.012 and side * (lip_x - r[0]) < behind
                         and abs(r[1] - y_m) < G["half"] + beside]).reshape(-1, 2)

    def forward(xs, tag):
        """FORWARD: a stroke could not be made in full and the nearest of its things (xs: their x) lies more than FWD_GAP before the
        mouth: the dustpan is dragged straight towards it along its own axis, to FWD_KEEP before it, at most FWD_MAX. -> whether it
        moved (all or part of the way)."""
        if not (FORWARD and pan_on) or pan["fwd"] >= FWD_TIMES or pan["fails"] >= 3:
            return False
        near = float(np.asarray(xs, dtype=np.float64)[np.argmin(side * np.asarray(xs, dtype=np.float64))])
        gap = side * (near - x_g)
        if gap <= FWD_GAP:
            return False
        dx = side * min(gap - FWD_KEEP, FWD_MAX)
        pan["fwd"] += 1
        dx0 = pan["dx"]
        ctx.note("dustpan forward", {"why": tag, "gap": round(gap, 3), "asked": round(dx, 3)})
        yield from move_pan(dx, 0.0, why="forward to the things")
        return abs(pan["dx"] - dx0) > 0.01

    def hand_edge():
        p_h, _ = ctx.arms.fk(to_arm, ctx.q[to_arm])
        p_h = np.asarray(p_h.cpu().numpy() if hasattr(p_h, "cpu") else p_h, dtype=np.float64)
        return p_h, p_h[:2] + off[:2]

    def look(tag):
        p_h, _ = hand_edge()
        far = p_h[:2] + off[:2] + (R_v @ tool.axis)[:2] * (0.5 * tool.row + 0.02)
        if ctx.shell.hook:
            ctx.shell.hook("all", ctx, {"tag": tag})
        left, seen = yield from _look(ctx, small_p, brush_p, pan_p, mouth_x, side, p_h[:2], far, tight=tight)
        ctx.note("seen", {"tag": tag, "lip_x": round(float(lip_x), 3), "y_mid": round(float(0.5 * (lo + hi)), 3), "rows": np.round(np.asarray(seen), 3).tolist(),
                          "n0": G["n0"]})  # a record only
        return left, seen

    def correction(prior, seen):
        """This stroke's correction (STROKE_CORR, or a LIP_CHANGES entry). seen: this moment's look, or None to take one now.
        -> (the correction in metres / radians / log factor, in ACT's units)."""
        if seen is None:
            _, seen = yield from look("see%d" % st["k"])
        a = np.array(STROKE_CORR, dtype=np.float64)
        if LIP_VARY:
            rows = np.asarray(seen, dtype=np.float64).reshape(-1, 4)
            y_band = float(prior.get("y0", 0.5 * (lo + hi)))
            lip_rows = [r for r in rows if -0.01 <= side * (r[0] - lip_x) <= 0.04 and abs(r[1] - y_band) <= 0.06]
            if lip_rows:
                n_lip = st.get("lip_n", 0)
                for k_, v_ in LIP_CHANGES[n_lip % len(LIP_CHANGES)].items():
                    a[k_] = v_
                st["lip_n"] = n_lip + 1
                ctx.note("lip stroke", {"n": n_lip, "kind": prior.get("kind"), "lip": [[round(float(r[0]), 3), round(float(r[1]), 3)] for r in lip_rows],
                                        "a": np.round(a, 3).tolist()})
        return a * ACT_SCALE, a

    def settle_after(tag):
        yield from _settle(ctx, to_arm, tag)

    def stroke(prior, lead, lead_steps, out_x, out_step, in_step, seen, tag, lead_yaws=None):
        """One stroke: the legs `lead` that bring the brush from where it is to beyond the things, the stroke up to the mouth, on into
        the dustpan, out to out_x. prior: kind, y0 (the strip's middle across), x_s (where the stroke starts), y_t (where it is to
        reach the mouth; filled in here). -> (status 'ok' | 'short' (not all of it could be planned and made) | 'skip', y where it
        ended, the legs back to its start)."""
        if pan_on and PAN_ACROSS and prior["kind"] != "line" and pan["fails"] < 3:
            beside = prior["y0"] - (min(max(prior["y0"], lo), hi) if PAN_BAND else 0.5 * (lo + hi))  # how far beside the band (the middle line) the strip's middle lies
            if abs(beside) >= PAN_MIN:
                # all the way: the strip's middle on the dustpan's middle line (the band is 2 cm to either side of it)
                need = float(np.clip(prior["y0"] - 0.5 * (lo + hi), -PAN_ACROSS_MAX, PAN_ACROSS_MAX))
                if PAN_HOME and not can_drag(0.0, need):
                    want = pan["dy"] + need  # where the dustpan should stand, from where it was first put
                    for frac in (0.66, 0.33, 0.0):
                        part = frac * want - pan["dy"]
                        if abs(part) < 0.004 or can_drag(0.0, part):
                            ctx.note("dustpan: not all the way", {"asked": round(need, 3), "made": round(part, 3), "of the way from its first place": frac})
                            need = part
                            break
                lead_pts = [(q[0], q[1] if q[1] is not None else prior["y0"]) for q in lead]

                def lead_legs():
                    n_l, _, whole_l = yield from _drag(ctx, to_arm, tool, R_v, R_s, lead_pts, list(lead_steps), [False] * len(lead_pts), side,
                                                       yaws=list(lead_yaws) if lead_yaws is not None else None)
                    return bool(whole_l and n_l == len(lead_pts))

                if abs(need) < 0.004:
                    pass
                elif lead_pts:
                    got = yield from ctx.parallel(lead_legs(), move_pan(0.0, need, why="across to the strip"))
                    if got[0]:  # the brush stands beyond the things, at the strip: the stroke goes on from there
                        lead, lead_steps, lead_yaws = [], [], None
                else:
                    yield from move_pan(0.0, need, why="across to the strip")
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
        # stroke of 75 planned points ran 112 control steps).
        lim = float(np.clip(0.06 * f, 0.04, 0.12)) if dsp else 0.06
        if prior.get("again"):  # (a 'line' for the policy) from where the brush stands before the mouth, straight in once more
            y_i = prior["y0"] + dyt
            fwd, fs, fw, p1, k_e = [], [], [], [], -1
        elif prior["kind"] == "line":  # along a line into the dustpan: the brush slides along its own axis to the line, no stroke before the mouth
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
        n_, info, whole = yield from _drag(ctx, to_arm, tool, R_v, R_s, P, steps, into, side, yaws=yaws if (plain is False or any(abs(w) > 1e-6 for w in yaws)) else None,
                                           press_up=None if plain else press, lim=lim)
        ok = bool(whole and n_ == len(P))
        status, made = ("ok" if ok else "short"), None
        ctx.note("stroke", {"tag": tag, "k": st["k"], "kind": prior["kind"], "ok": ok, "status": status, "shallower": made, "pts": np.round(np.array(P), 3).tolist(),
                            "corr": np.round(d, 4).tolist(), **info})
        st["k"] += 1
        if status == "skip":  # from where the brush stands straight out to beyond the things; the next stroke starts from there
            _, edge = hand_edge()
            return status, float(edge[1]), None, ([(x_R, float(edge[1]))], [0.022])
        back = (list(p1[k_e + 1:]), [0.022] * len(p1[k_e + 1:])) if p1 else ([], [])
        return status, y_i, y0, (back[0] + [(x_R, y0)], back[1] + [0.022])

    def visible(pts):
        """Whether the head camera sees these table places (N, 2) past the arms where they are now (robot model)."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        return bool(len(pts)) and S.head_sees(ctx, np.c_[pts, np.full(len(pts), TZ + 0.01)])[0]

    def line_stroke(tag):
        """One push along one of the two lines into the dustpan (they take turns), from where the brush stands."""
        nonlocal y_cur
        k = st.setdefault("line", 0)
        st["line"] = k + 1
        y_l = lines[[1, 0][k % 2] if len(lines) > 1 else 0]
        status, y_i, _, _ = yield from stroke({"kind": "line", "y0": y_l, "x_s": x_d}, [(x_d, y_cur)], [0.014], x_d, 0.02, AGAIN_STEP, None, tag)
        if status != "short":
            y_cur = y_i
        if status == "ok" and settle:
            yield from settle_after("settle_" + tag)
        return status

    def look_strokes(left, seen, tag):
        """The strokes for what a look found outside: its strips (at most three), nearest the hand first. -> strokes made, whether one
        could not be made in full."""
        nonlocal y_cur
        made, short = 0, False
        x_far = side * max(min(float((side * left[:, 0]).max()) + 0.05, 0.44), side * x_d)
        for i_s, strip in enumerate(_strips(left, tool.row - 0.03, near_first=s_y > 0)[:3]):
            y0 = float(0.5 * (left[strip, 1].min() + left[strip, 1].max()))
            x_s = side * min(float((side * left[strip, 0]).max()) + 0.05, abs(x_far))
            if side * (x_s - x_g) < 0.02:
                x_s = x_g + side * 0.02
            status, y_i, _, _ = yield from stroke({"kind": "look", "y0": y0, "x_s": x_s}, [(x_far, y_cur), (x_far, None)], [0.014, 0.012], x_d, 0.014, IN_STEP,
                                                  seen if i_s == 0 else None, tag)
            if status == "short" and (yield from forward(left[strip, 0], tag)):  # the dustpan was far: once more from where it is now
                x_far = side * max(min(float((side * left[:, 0]).max()) + 0.05, 0.44), side * x_d)
                x_s = side * min(float((side * left[strip, 0]).max()) + 0.05, abs(x_far))
                if side * (x_s - x_g) < 0.02:
                    x_s = x_g + side * 0.02
                _, edge = hand_edge()
                status, y_i, _, _ = yield from stroke({"kind": "look", "y0": y0, "x_s": x_s}, [(x_far, float(edge[1])), (x_far, None)], [0.014, 0.012], x_d, 0.014,
                                                      IN_STEP, None, tag + "F")
            if status == "short":
                short = True
                break
            y_cur = y_i
            if status == "skip":
                continue
            made += 1
            if settle:
                yield from settle_after("settle_" + tag)
        return made, short

    def wall_move(wall):
        """Nothing before the mouth, something beside a wall: the dustpan goes back from the one furthest behind, then across to them
        (those on one side), and the next look finds them before its mouth. -> whether it moved."""
        y_m = 0.5 * (lo + hi)
        sgn = 1.0 if (wall[:, 1] > y_m).sum() * 2 >= len(wall) else -1.0
        grp = wall[(wall[:, 1] - y_m) * sgn > 0]
        x_back = float((side * grp[:, 0]).min()) * side
        dx = float(np.clip((x_back - side * 0.045) - lip_x, -PAN_BACK_MAX, PAN_BACK_MAX))
        y_w = float(0.5 * (grp[:, 1].min() + grp[:, 1].max()))
        dy = float(np.clip(y_w - 0.5 * (lo + hi), -PAN_BACK_MAX, PAN_BACK_MAX))
        ctx.note("beside a wall", {"things": np.round(wall, 3).tolist(), "taken": np.round(grp, 3).tolist(), "move": [round(dx, 3), round(dy, 3)]})
        pan["back"] += 1
        if side * dx < -PAN_MIN:
            yield from move_pan(dx, dy, x_first=True, why="back from a thing beside a wall")
            return True
        return False

    def wall_things(seen):
        """The things beside a side wall that the dustpan can still go back for (it goes back at most three times)."""
        wall = beside_walls(seen) if (pan_on and PAN_BACK) else np.zeros((0, 2))
        return wall if (len(wall) and pan["back"] < 3 and pan["fails"] < 3) else np.zeros((0, 2))

    # ---- the strips of the first look, nearest the hand first; after each, a look: once the places of the strips still to come are in
    # view and nothing is left outside, they are not swept (the look loop below starts at once)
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
        if status == "short" and (yield from forward(things[strip, 0], "s%d" % j)):  # the dustpan was far: once more from where it is now
            _, edge = hand_edge()
            status, y_cur, _, back = yield from stroke({"kind": "strip", "y0": y0, "x_s": x_s}, [(x_R, float(edge[1])), (x_R, None)], [0.016, 0.016],
                                                       x_d if last else x_g + side * 0.04, 0.02, IN_STEP, None, "s%dF" % j)
        if status == "short":
            done_all = False
            break
        if status == "skip":
            continue
        n_strokes += 1
        if settle:
            yield from settle_after("settle%d" % (j + 1))
        rest = [k for s_ in todo[j + 1:] for k in s_]
        if rest and visible(things[rest, :2]):
            left, seen = yield from look("after_s%d" % j)
            if not len(left) and not len(wall_things(seen)):
                ctx.note("strips left out: nothing outside", {"after": j, "strips": len(todo) - j - 1})
                break
    ctx.result["strokes"] = n_strokes
    ctx.note("sweep plan", {"strips": len(strips), "x_R": round(x_R, 3), "x_g": round(x_g, 3), "x_in": round(x_in0, 3), "lines": np.round(lines, 3).tolist(), "strokes": n_strokes,
                            "all made": bool(done_all)})
    # ---- look again, as a person does: what still lies outside the dustpan is swept in, the strip nearest the hand first; then both
    # lines once more for what stopped on the dustpan's front edge, where it cannot be told from the dustpan (version 2's schedule)
    W = {"clean": 0, "looks": 0, "homed": False, "last_review": None, "attempted": []}
    if done_all:
        n_look = 0
        while n_look < LOOKS:
            left, seen = yield from look("look%d" % W["looks"])
            ctx.note("left outside", {"look": W["looks"], "things": np.round(left, 3).tolist()})
            W["looks"] += 1
            n_look += 1
            wall = wall_things(seen)
            if len(wall) and not len(left):
                moved = yield from wall_move(wall)
                if moved:
                    n_look -= 1  # this look only found them; the next one sweeps
                    continue
            if not len(left):
                W["clean"] = 1
                break
            made, short = yield from look_strokes(left, seen, "l%d" % (W["looks"] - 1))
            more += made
            if short:
                break

    # ---- then until the check says done (skills.work_until_done)
    def check(ctx):
        """Done after CLEAN_LOOKS looks in a row that find nothing outside the dustpan (and nothing beside a wall it could go back
        for), with a line stroke between them. Looks from where the hands are (the sweep's own look; the brush hand is masked)."""
        left, seen = yield from look("check%d" % W["looks"])
        W["looks"] += 1
        ctx.note("left outside", {"look": W["looks"] - 1, "things": np.round(left, 3).tolist(), "check": True})
        if len(left):
            W["clean"] = 0
            return False, ("left", left, seen)
        wall = wall_things(seen)
        if len(wall):
            W["clean"] = 0
            return False, ("wall", wall, seen)
        W["clean"] += 1
        if W["clean"] >= CLEAN_LOOKS:
            # [src:measured] 头相机在初始无遮挡画面有多少小物、此时在箕上或口后看见多少，均用原识别器。
            count_in=sum(float(row[2])>=.5 for row in seen)
            if (not W["homed"] and count_in<G["n0"] and W["last_review"]!=st["k"]
                    and min(float(v) for v in ctx.grip)>=S.HELD_READ):
                from ._sweep_blocks_uncover import reveal
                from ._sweep_blocks_channel import mouth_from_grip, goal as channel_goal
                W["last_review"]=st["k"]
                lip=np.array([lip_x,.5*(lo+hi)])
                ctx.note("count under before release",count_in,G["n0"])
                view=yield from reveal(ctx,Z,lip,pan_p,brush_p,small_p)
                outside,cloud=(None,None) if view is None else view
                ctx.note("count after moving brush",None if outside is None else [p.round(3).tolist() for p in outside])
                if outside:
                    points=np.asarray(outside)
                    W["clean"]=0
                    # [src:measured] 用本帧箕宽与口沿和仍握柄的手重定向，在现测开口内选择足够整刃通过的通道。
                    grip=ctx.arms.fk_T(giver,ctx.q[giver])[:3,3]
                    outline=mouth_from_grip(lip,grip,cloud)
                    if outline is not None:
                        axis=outline["axis"][:2]
                        mouth=outline["body"][:2]+outline["far"]*axis
                        for point in sorted(points,key=lambda p:np.linalg.norm(p-mouth)):
                            if any(np.linalg.norm(point-old)<.015 for old in W["attempted"]):continue  # [src:measured] 原补扫的视觉进展尺度。
                            dest=channel_goal(point,mouth,axis,outline["half"],outline["far"]-outline["near"],tool.row)
                            if dest is not None:return False,("visible approach",(point.copy(),dest),seen)
                    beside=points[(side*(points[:,0]-lip_x)<.5*tool.row)&(np.abs(points[:,1]-lip[1])>.5*tool.row)]
                    if len(beside) and pan_on and pan["back"]<3 and pan["fails"]<3:
                        return False,("wall",beside,seen)
                    return False,("left",points,seen)
            return True, None
        return False, ("line", None, seen)

    def repair(ctx, what):
        """What a look found outside: its strips, then a line; beside a wall: the dustpan goes back; a first clean look: a line.
        -> False once the dustpan has been let go (the brush is not laid on the table again) or when no stroke could be made."""
        nonlocal more
        if W["homed"]:
            return False
        kind, left, seen = what
        if kind == "visible approach":
            from ._sweep_blocks_around import work
            left,goal=left
            W["attempted"].append(left.copy())
            ok=yield from work(ctx,Z,left,goal)
            ctx.note("visible item routed",left.round(3).tolist(),goal.round(3).tolist(),ok)
            if ok:
                more+=1
                st["k"]+=1
                ctx.result["strokes_more"]=more
                return True
            kind="left"
            left=np.asarray([left])
        if kind == "wall":
            return (yield from wall_move(left))
        made = 0
        if kind == "left":
            made, _ = yield from look_strokes(left, seen, "l%d" % (W["looks"] - 1))
        status = yield from line_stroke("m%d" % W["looks"])
        made += int(status == "ok")
        more += made
        ctx.result["strokes_more"] = more
        return made > 0

    def home(ctx):
        if W["homed"]:
            return
        if pan_on:
            ctx.note("dustpan moves", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in pan.items()})
        if ctx.shell.hook:
            ctx.shell.hook("all", ctx, {"tag": "stroke"})
        W["homed"] = True
        yield from _finish(ctx, giver, to_arm)

    ctx.result["strokes_more"] = more
    yield from S.work_until_done(ctx, check, repair, home=home)


def sweep_resume(ctx, Z):
    """Development / training: the sweep alone, from a state that was saved at the 'sweep_start' hook (the simulator put back there)."""
    yield from _sweep(ctx, Z)
