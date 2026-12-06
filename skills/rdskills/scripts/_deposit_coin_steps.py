"""The steps of scripts/deposit_coin.py (its private helper), as generators the script runs with `yield from`: measure a disc standing
in a holder (a low wrist look and a close look from above), take it out, hand it to the other hand in the air, look at the slot, and
lower the disc into the slot under wrist-camera guidance. Geometry in _deposit_coin_plan, image work in _deposit_coin_vision; every
scene fact is measured in the episode."""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .. import calib, skills as S
from ..cameras import robot_mask
from ..motion import Grip, Hold, JointMove, Line, safe_joint_move
from . import _deposit_coin_plan as P
from . import _deposit_coin_vision as V

WR = calib.WRIST_NAMES
TZ = calib.TABLE_Z

OPEN = 0.5  # gripper command around the disc (fingertip gap ~3.6 cm: wide enough for a coin holder's width, narrow enough to see past)
TOP_LOOK = 0.04  # fingertips this far above the disc's top for the close look from above
V_DOWN, V_END, V_LIFT = 0.012, 0.004, 0.004  # m per step; the lift is slow: the holder's groove grips the disc
LIFT = 0.05
SQUEEZE = 4  # steps holding the fingers shut before pulling
GIVE_WAIT, GIVE_BACK = 3, 0.05
PRE_INSERT = 0.055  # disc's lowest point above the slot's opening at the first slot-guided look
NEAR = 0.012  # ... and at the second, close one
DEPTH = 0.008  # ... and below the opening when the hand lets go (the slot then guides it the rest of the way)
SAFE_UP = 0.07  # carry height of the disc's lowest point above the container's top (coarse first look)
CLEAR = 0.003  # fingertips above the holder's top (the lowest disc pixel seen from the side is ~1.5 mm below it: the holder's front edge)
# V3R: before going down, put the hand's plane through the disc as the close look from above sees it in the image (a hand off to one side
# pushes the disc against its holder's groove with the first finger, and the groove then holds it back on the pull: held-out and official
# lifts slid out of the fingers), and pull it out the way the official demonstrations do: slow start, then quickly up (eased)
CENTER = bool(int(os.environ.get("RDSK_DC_CENTER", "1")))
LIFT_MODE = os.environ.get("RDSK_DC_LIFT", "eased")
# V3R: no second grasp. After the pull neither check tells a held disc from one left behind (held-out truth over 45 lifts: the wrist
# view is out of range either way, the head-image colour change is 2-4 for held discs and 3-8 for discs left in the holder), and every
# second grasp they triggered opened a hand that held the disc (held-out s100/s101: 4 episodes lost, none saved)
REGRASP = bool(int(os.environ.get("RDSK_DC_REGRASP", "0")))
PADS = 0.011  # at most this much of the disc between the pads (deeper only helps until the fingertips reach the holder)


def shot(ctx, arm):
    """The arm's wrist image now, its camera, the hand's own fingers (to ignore), the TCP pose (4x4)."""
    return ctx.rgb(WR[arm]).copy(), ctx.wrist_cam(arm), S.wrist_self_mask(ctx, arm), ctx.arms.fk_T(arm, ctx.q[arm])


def flag(ctx, name):
    ctx.mem.setdefault("flags", set()).add(name)
    ctx.note("signal", name)


def has(ctx, name):
    return name in ctx.mem.get("flags", set())


def wait_flag(ctx, names, max_steps):
    names = (names,) if isinstance(names, str) else tuple(names)
    ok = yield from S.wait_until(ctx, lambda: any(has(ctx, n) for n in names), max_steps=max_steps)
    return next((n for n in names if has(ctx, n)), None) if ok else None


class HeldMove(JointMove):
    """A joint move for a hand holding the disc: gentle acceleration (the disc is held only by the pads' grip; fast starts and stops
    slid it out of the fingers in held-out runs)."""

    ACC = 0.010


def to_pose(ctx, arm, q, grip, v=0.13, cap=70, what="move", via=True, held=False):
    if held:
        m = HeldMove(q, grip, v=v, tol=0.012, cap=cap, what=what)
    else:
        m = safe_joint_move(ctx.arms, arm, ctx.q[arm], q, grip, via=ctx.shell.q_wide[arm] if via else None, v=v, tol=0.012, cap=cap, what=what)
    yield from ctx.run({arm: m}, what)


def line_to(ctx, arm, pos, R1, grip, v=0.012, v_end=None, end_len=0.015, cap=40, what="line"):
    """Straight to pos (rotating to R1 on the way); a joint move when the IK cannot follow the line."""
    p0, R0 = P.tcp(ctx.arms, arm, ctx.q[arm])
    R1 = torch.as_tensor(np.asarray(R1, dtype=np.float32))
    m = Line(ctx.arms, arm, ctx.q[arm], p0, np.asarray(pos, dtype=np.float64), R0, grip, v=v, R1=R1, v_end=v_end, end_len=end_len, lim=0.08,
             settle_tol=0.008, cap=cap, what=what)
    if not m.ok:
        q, ok = ctx.arms.solve(arm, tuple(float(x) for x in pos), R1, ctx.q[arm], seeds=24, iters=60)
        m = JointMove(q, grip, v=0.06, tol=0.01, cap=cap, what=what + "_joint")
    yield from ctx.run({arm: m}, what)


def rnd(v, k=4):
    return np.round(np.asarray(v, dtype=np.float64), k).tolist()


def trace(ctx, arm, tag, c_hand=None):
    """Development record only (the hook exists only in the in-process evaluation): log where the disc truly is now, with the hand's
    pose and where the script thinks the disc is in the hand."""
    if ctx.shell.hook:
        p, R = P.tcp(ctx.arms, arm, ctx.q[arm])
        ctx.shell.hook("pose", ctx, {"c": p[:2], "what": tag})
        ctx.note("trace", tag, {"arm": arm, "p": rnd(p, 5), "R": rnd(R, 5), "c_hand": None if c_hand is None else rnd(c_hand, 5)})


# ---------------------------------------------------------------------- measuring the disc


def disc_of(p, iou):
    x, y, psi, zc, r, zl, ah, bh = (float(v) for v in p)
    return dict(p=np.array(p, dtype=np.float64), c=np.array([x, y]), psi=psi, z_c=zc, r=r, z_top=zc + r, z_low=zl, ah=ah, bh=bh, iou=iou)


def coin_obstacle(xy, z_top, rad=0.022, step=0.006):
    """Points of a cylinder around the disc and its holder, for the arm's clearance checks when it moves around them."""
    ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    zs = np.arange(TZ + 0.003, z_top + 0.006, step)
    return np.array([[xy[0] + rr * math.cos(a), xy[1] + rr * math.sin(a), z] for rr in (0.0, rad) for a in ang for z in zs])


def look_disc(ctx, arm, st, xy, z_top, kind, min_score=0.0, with_score=False):
    """One wrist look at the disc from where the arm is now: its SAM 3 mask near the predicted place (None below min_score: a mask
    SAM itself doubts made the worst fits). -> view or None."""
    yield from ctx.steps(2)
    rgb, cam, sm, T = shot(ctx, arm)
    st["_low_rgb" if kind == "coin_low" else "_top_rgb"] = rgb
    if kind.startswith("coin_top"):
        st["_top_cam"], st["_top_T"] = cam, T
    mask, info = yield from ctx.call(V.coin_view_job, cam, rgb, st["coin_prompts"], sm, (xy[0], xy[1], z_top - 0.008))
    ctx.note("coin look", kind, info)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": kind, "arm": arm})
    if mask is None or info.get("sam", 0.0) < min_score:
        return None
    if kind.startswith("coin_top"):
        st["_top_mask"] = mask
    return ((cam, mask, sm), info.get("sam", 0.0)) if with_score else (cam, mask, sm)


def fit(ctx, views, init, tag, weights):
    p, iou, ious = yield from ctx.call(V.fit_model, views, init, weights, pool="cpu")
    disc = disc_of(p, iou)
    ctx.note("disc", tag, {"c": rnd(disc["c"]), "psi": round(math.degrees(disc["psi"]), 1), "top": round(disc["z_top"], 4), "low": round(disc["z_low"], 4),
                           "zc": round(disc["z_c"], 4), "r": round(disc["r"], 4), "ah": round(disc["ah"], 4), "bh": round(disc["bh"], 4),
                           "iou": round(iou, 3), "ious": [round(x, 3) for x in ious]})
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": disc["c"], "what": "disc"})
    return disc


def measure_disc(ctx, arm, st, low=True, prev=None):
    """Where the disc is, its plane, size and the top of its holder: a low wrist look from the side (heights) and a close look from
    above along the disc's plane (plane, centre, holder outline), fitted together with the head view by the disc + holder model.
    -> disc dict or None. Leaves the hand at the close look, fingers open, ready to go straight down."""
    arms = ctx.arms
    if prev is not None:
        xy, psi, z_top = prev["c"], prev["psi"], prev["z_top"]
        p0 = prev["p"]
        views, weights = [], []
    else:
        xy, psi, z_top = np.array(st["coin_xy"], dtype=np.float64), float(st["coin_psi"]), float(st["coin_top0"])
        r0 = 0.015  # a coin is 1.5-3.5 cm across; its holder about as long and ~1 cm wide (start values only: all are fitted)
        p0 = np.array([xy[0], xy[1], psi, z_top - r0, r0, z_top - r0, r0 + 0.002, 0.005])
        views, weights = ([(ctx.head, st["coin_head_mask"], None)], [0.5]) if st.get("coin_head_mask") is not None else ([], [])
    disc = None
    if low:
        side = -1.0 if arm == 0 else 1.0
        # plan_look azimuths (0 = from the robot's side, + = from the arm's outer side): the ones facing the disc's side first
        az = sorted((0.0, 30.0, -30.0, 60.0, -60.0), key=lambda a: abs(V.wrap_half(math.radians(a) * side + psi)))
        target = np.array([xy[0], xy[1], z_top - 0.01])
        v, best = None, None
        for attempt in range(2):  # a second low look from another side if SAM doubts the first (or does not find the disc)
            lk = yield from ctx.call(ctx.rig.plan_look, arm, target, ctx.q[arm], (0.17, 0.21, 0.25), (15.0, 22.0, 30.0, 40.0), az, TZ + 0.045, pool="cpu")
            if lk is None:
                ctx.note("coin low look: no pose")
                break
            ctx.note("coin low look", {"elev": lk["elev"], "azim": lk["azim"], "dist": lk["dist"]})
            yield from to_pose(ctx, arm, lk["q"], OPEN, what="coin_low")
            got = yield from look_disc(ctx, arm, st, xy, z_top, "coin_low", min_score=0.08, with_score=True)
            if got is not None and (best is None or got[1] > best[1]):
                best = got + (st["_low_rgb"],)
            if best is not None and best[1] >= 0.25:
                break
            az = [a for a in az if a != lk["azim"]]
        if best is not None:
            v = best[0]
            st["_low_rgb"] = best[2]
        if True:
            if v is not None:
                views.append(v)
                weights.append(1.0)
                disc = yield from fit(ctx, views, p0, "low", weights)
                # the disc's own pixels in this side view (SAM takes the holder with it): pin its top and where the holder hides it
                part, pinfo = yield from ctx.call(V.coin_part, v[0], st["_low_rgb"], v[1], disc["p"], pool="cpu")
                ctx.note("coin part", pinfo)
                if part is not None:
                    views.append((v[0], part, v[2], "disc"))
                    weights.append(1.5)
                    disc = yield from fit(ctx, views, disc["p"], "low+part", weights)
                    st["_measured_low"] = True
                xy, psi, z_top = disc["c"], disc["psi"], disc["z_top"]
    got = None
    for hh in (TOP_LOOK, TOP_LOOK + 0.02, TOP_LOOK - 0.01):
        got = yield from ctx.call(P.plan_hover, arms, arm, ctx.q[arm], xy, z_top + P.TIP + hh, psi, pool="cpu")
        if got is not None:
            break
    if got is None:
        ctx.note("coin top look: no pose")
        return disc
    q, R, flip = got
    obst = coin_obstacle(xy, z_top)
    if arms.path_clear(arm, ctx.q[arm], q, obstacles=obst, obstacle_margin=0.01):
        yield from to_pose(ctx, arm, q, OPEN, what="coin_top", via=False)
    else:
        hi = yield from ctx.call(P.plan_hover, arms, arm, ctx.q[arm], xy, z_top + P.TIP + 0.12, psi, (flip,), pool="cpu")
        if hi is not None:
            yield from to_pose(ctx, arm, hi[0], OPEN, what="coin_over", via=False)
        yield from to_pose(ctx, arm, q, OPEN, what="coin_top", via=hi is None)
    v = yield from look_disc(ctx, arm, st, xy, z_top, "coin_top")
    if v is not None:
        views.append(v)
        weights.append(1.0)
        disc = yield from fit(ctx, views, p0 if disc is None else disc["p"], "top", weights)
    if disc is not None:
        disc["measured_low"] = bool(st.get("_measured_low")) if prev is None else bool(prev.get("measured_low"))
    if disc is not None and disc["iou"] < 0.6:  # a poor fit: one more look from a little higher, along the fitted plane
        got = yield from ctx.call(P.plan_hover, arms, arm, ctx.q[arm], disc["c"], disc["z_top"] + P.TIP + TOP_LOOK + 0.015, disc["psi"], pool="cpu")
        if got is not None:
            p1, _ = P.tcp(arms, arm, got[0])
            yield from line_to(ctx, arm, p1, got[1], OPEN, v=0.012, cap=20, what="coin_top2")
            v = yield from look_disc(ctx, arm, st, disc["c"], disc["z_top"], "coin_top2")
            if v is not None:
                views.append(v)
                weights.append(1.0)
                disc = dict((yield from fit(ctx, views, disc["p"], "top2", weights)), measured_low=disc["measured_low"])
    return disc


# ---------------------------------------------------------------------- the disc in the hand


def measure_in_hand(ctx, arm, st, c_hand, r, tag):
    """Where the disc is in this hand, from its own wrist camera (coin_in_hand_job). -> measured c_hand, or None if the disc is not
    seen hanging from the fingers where a held disc could be."""
    rgb, cam, sm, T = shot(ctx, arm)
    got, info = yield from ctx.call(V.coin_in_hand_job, cam, rgb, T, st["coin_prompts"], sm, c_hand, r)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": tag, "arm": arm})
    ctx.note("in hand", tag, info)
    if got is None:
        return None
    c = got["c_hand"]
    # a held disc hangs with its centre between the fingertips' depth and one radius below them, and about between the pads
    if not (P.TIP - 0.6 * r <= c[0] <= P.TIP + 1.4 * r) or abs(c[1]) > 0.004:
        ctx.note("in hand", tag, "implausible", rnd(c))
        return None
    # the measurement sees a slip (the disc lower in the fingers) well; when it is shallower than expected it has mostly missed the
    # disc's lower rim (held-out truth: errors -6..-9 mm), so the depth is the larger of the expected and the measured one
    c = np.array([max(float(c[0]), float(c_hand[0])), float(c_hand[1]), float(c_hand[2])])
    st["_hand_mask"] = got["mask"]
    return c


# ---------------------------------------------------------------------- taking it


def left_holder(ctx, st):
    """Has the disc left the place the head camera first saw it in? (colour change on its first head mask, the robot's own pixels left
    out). -> True / False / None (cannot tell)."""
    rgb1 = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q, grow=1.0)
    moved, med = yield from ctx.call(V.coin_moved, st["head_rgb0"], rgb1, st["coin_head_mask"], rm, pool="cpu")
    ctx.note("left holder?", moved, None if med is None else round(med, 1))
    return moved


def take_disc(ctx, arm, disc, st, tries=2):
    """Straight down from the close look, close across the disc, squeeze, pull it slowly out of its holder; the head camera tells
    whether it left the holder (one more try, after another close look, if it did not). -> held dict(arm, c_hand, r) or None."""
    arms = ctx.arms
    for t in range(tries):
        if CENTER and st.get("_top_mask") is not None:
            T = st["_top_T"]
            centre = np.array([disc["c"][0], disc["c"][1], disc["z_c"]])
            off, cinfo = V.across_in_plane(st["_top_cam"], T, st["_top_mask"], centre)
            st["_top_mask"] = None  # one image, one correction
            if off is not None:
                u = T[:3, 1].copy()
                u[2] = 0.0
                u /= max(np.linalg.norm(u), 1e-9)
                now = float((centre - T[:3, 3]) @ u)  # where the fitted model puts the disc across the hand's plane
                delta = off - now
                cinfo["delta_mm"] = round(1000 * delta, 2)
                if abs(delta) < 0.003:
                    disc = dict(disc, c=np.asarray(disc["c"], dtype=np.float64) + u[:2] * delta)
                ctx.note("centre", cinfo)
        g = yield from ctx.call(P.plan_grasp, arms, arm, ctx.q[arm], disc, 0.04, CLEAR, PADS, pool="cpu")
        if g is None:
            ctx.note("take: no grasp pose")
            return None
        ctx.note("grasp", {"flip": g["flip"], "tip_z": round(g["z_tip"], 4), "pos": rnd(g["pos"])})
        yield from line_to(ctx, arm, g["pos"], g["R"], OPEN, v=V_DOWN, v_end=V_END, end_len=0.02, cap=40, what="down")
        yield from ctx.run({arm: Grip(None, 0.0, min_t=4, cap=16, ramp=0.12, what="close")}, "close")
        yield from ctx.run({arm: Hold(None, 0.0, n=SQUEEZE, what="squeeze")}, "squeeze")
        p, R = P.tcp(arms, arm, ctx.q[arm])
        c_hand = R.T @ (np.array([disc["c"][0], disc["c"][1], disc["z_c"]]) - p)
        if LIFT_MODE == "eased":
            lift = Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, LIFT]), R, 0.0, 0.008, eased=True, cap=30, what="lift")
        else:
            lift = Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, LIFT]), R, 0.0, V_LIFT, cap=30, what="lift")
        yield from ctx.run({arm: lift}, "lift")
        yield from ctx.steps(1)
        trace(ctx, arm, "lifted", c_hand)
        seen = yield from measure_in_hand(ctx, arm, st, c_hand, disc["r"], "held")
        ctx.result.setdefault("held", []).append(seen is not None)
        if seen is not None:
            return dict(arm=arm, c_hand=seen, r=disc["r"])
        if not REGRASP:
            return dict(arm=arm, c_hand=c_hand, r=disc["r"])  # carry on with what the grasp itself says
        moved = yield from left_holder(ctx, st)  # second opinion: is it still standing where it was?
        if moved is not False:
            return dict(arm=arm, c_hand=c_hand, r=disc["r"])  # not seen in the hand but not seen in the holder either: carry on
        # still in its holder: open, look again from above, try once more
        yield from ctx.run({arm: Grip(None, OPEN, min_t=2, cap=8, ramp=0.25, what="reopen")}, "reopen")
        if t + 1 >= tries:
            break
        d2 = yield from measure_disc(ctx, arm, st, low=False, prev=disc)
        if d2 is None:
            return None
        disc = d2
        st["disc"] = disc
    return None


# ---------------------------------------------------------------------- the slot


def slot_view(ctx, arm, st, kind, tag):
    """One wrist view of the slot: if the slot is found its pixels join st['slot_views'] and the slot is refitted from all views.
    -> info dict with the view (or None)."""
    rgb, cam, sm, T = shot(ctx, arm)
    slot = st["slot"]
    coin_len = 2.0 * st["disc"]["r"] if st.get("disc") else 0.02
    got, info = yield from ctx.call(V.slot_view_job, cam, rgb, st["bank_prompts"], sm, float(slot["c"][2]), tuple(slot["c"]), coin_len)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": tag, "arm": arm})
    if got is None:
        ctx.note("slot view", tag, "nothing", info)
        return None
    if got["border"] and kind == "full":
        kind = "partial"  # cut by the image border: its middle along the slot is not the slot's
    views = list(st.get("slot_views", [])) + [(cam, got["uv"], kind)]
    fit_ = yield from ctx.call(V.fit_slot, views, float(slot["c"][2]), pool="cpu")
    if st.get("slot", {}).get("seen") and fit_["rms_mm"] > 2.0:  # it does not agree with the slot seen before: something else
        ctx.note("slot view", tag, "disagrees", {"rms_mm": fit_["rms_mm"]}, info)
        return None
    if not (st["bank_top"] - 0.03 <= fit_["c"][2] <= st["bank_top"] + 0.045):  # in the container's top (monocular top: +-3 cm), not down by the table
        ctx.note("slot view", tag, "not on top", {"z": round(float(fit_["c"][2]), 4), "top": round(st["bank_top"], 4)}, info)
        return None
    st["slot_views"] = views
    ctx.note("slot", tag, info, {"c": rnd(fit_["c"]), "sigma": round(math.degrees(fit_["sigma"]), 1), "half": round(fit_["half"], 4),
                                 "rms_mm": fit_["rms_mm"], "n": fit_["n"], "used": fit_["used"]})
    st["slot"] = dict(fit_, seen=True)
    return dict(info, cam=cam, uv=got["uv"], T=T)


def look_at_slot(ctx, arm, st, heights=(0.12, 0.075)):
    """Looks from above across the slot (the wrist camera to one side of it: the slot's line then moves across the image with its
    depth, which fixes its height), the whole slot in view: first from high over where the head saw it (or over the container's
    middle), then lower over where the first look found it."""
    arms = ctx.arms
    targets = [("slot", st["slot"]["c"][:2], heights[0])]
    if st.get("bank_xy") is not None:
        targets.append(("bank", np.asarray(st["bank_xy"]), heights[0] + 0.02))
    found = 0
    for name, xy, h in targets:
        got = yield from ctx.call(P.plan_hover, arms, arm, ctx.q[arm], xy, st["bank_top"] + h, st["slot"]["sigma"] + math.pi / 2, pool="cpu")
        if got is None:
            ctx.note("slot look: no pose", name)
            continue
        yield from to_pose(ctx, arm, got[0], 1.0, what=f"slot_look_{name}")
        yield from ctx.steps(2)
        v = yield from slot_view(ctx, arm, st, "full", f"slot_{name}")
        if v is not None:
            found += 1
            break
    if not found:
        return False
    got = yield from ctx.call(P.plan_hover, arms, arm, ctx.q[arm], st["slot"]["c"][:2], st["slot"]["c"][2] + heights[1], st["slot"]["sigma"] + math.pi / 2,
                              pool="cpu")
    if got is not None:
        p1, _ = P.tcp(arms, arm, got[0])
        yield from line_to(ctx, arm, p1, got[1], 1.0, v=0.015, cap=25, what="slot_look_close")
        yield from ctx.steps(2)
        yield from slot_view(ctx, arm, st, "full", "slot_close")
    return True


# ---------------------------------------------------------------------- handing over


def give(ctx, arm, held, st, max_wait=160):
    """The giving hand: to the meeting point, wait until the other hand has closed on the disc, open wide, wait, back away."""
    hand = st.get("hand")
    if hand is None:
        return False
    yield from to_pose(ctx, arm, hand["q_g"], 0.0, v=0.08, cap=100, what="to_hand", via=False, held=True)
    st["hand_centre"] = P.disc_world(ctx.arms, arm, ctx.q[arm], held["c_hand"])  # where the disc is now (the arm's actual pose)
    flag(ctx, "giver_ready")
    got = yield from wait_flag(ctx, ("taker_closed", "abort"), max_wait)
    if got != "taker_closed":
        return False
    yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.3, what="give_open")}, "give_open")
    yield from ctx.run({arm: Hold(None, 1.0, n=GIVE_WAIT, what="give_wait")}, "give_wait")
    p, R = P.tcp(ctx.arms, arm, ctx.q[arm])
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p - hand["d"] * GIVE_BACK, R, 1.0, 0.010, cap=12, what="give_back")}, "give_back")
    flag(ctx, "giver_open")
    return True


def take(ctx, arm, st, max_wait=200):
    """The taking hand: wait for the disc to be up, to the pre-pose, wait for the giver, in, close, squeeze, signal, wait until the
    giver has let go and backed away. -> held dict or None."""
    got = yield from wait_flag(ctx, ("coin_up", "abort"), max_wait)
    if got != "coin_up" or st.get("hand") is None:
        return None
    hand = st["hand"]
    yield from to_pose(ctx, arm, hand["q_t_pre"], OPEN, v=0.13, cap=80, what="take_pre")
    got = yield from wait_flag(ctx, ("giver_ready", "abort"), max_wait)
    if got != "giver_ready":
        return None
    yield from line_to(ctx, arm, hand["p_t"], hand["R_t"], OPEN, v=0.010, v_end=0.004, end_len=0.012, cap=30, what="take_in")
    yield from ctx.run({arm: Grip(None, 0.0, min_t=4, cap=16, ramp=0.12, what="take_close")}, "take_close")
    yield from ctx.run({arm: Hold(None, 0.0, n=SQUEEZE, what="take_squeeze")}, "take_squeeze")
    flag(ctx, "taker_closed")
    yield from wait_flag(ctx, ("giver_open", "abort"), 40)
    c_hand = P.held_in_hand(ctx.arms, arm, ctx.q[arm], st["hand_centre"])
    ctx.note("taken", "c_hand", rnd(c_hand))
    seen = yield from measure_in_hand(ctx, arm, st, c_hand, st["disc"]["r"], "taken")
    ctx.result["taken_seen"] = seen is not None
    if seen is not None:
        c_hand = seen
    trace(ctx, arm, "handed_over", c_hand)
    return dict(arm=arm, c_hand=c_hand, r=st["disc"]["r"])


# ---------------------------------------------------------------------- into the slot


def insert(ctx, arm, held, st):
    """Carry the disc high over the slot with its plane along the slot, then two slot-guided looks on the way down (the slot's line
    against the plane the disc hangs in: the camera is in that plane, so what is measured is the misalignment itself), lower the
    disc's edge into the slot, let go, rise. -> True if it let go over the slot."""
    arms = ctx.arms
    r = held["r"]
    hc = {"c": np.asarray(held["c_hand"], dtype=np.float64)}

    def plan(depth):
        return (yield from ctx.call(P.plan_insert, arms, arm, ctx.q[arm], hc["c"], r, st["slot"], depth, 0.0, pool="cpu"))

    ins = yield from plan(-PRE_INSERT)
    if ins is None:
        ctx.note("insert: no pose")
        return False
    p0, R0 = P.tcp(arms, arm, ctx.q[arm])
    hang = float(np.linalg.norm(hc["c"])) + r  # the disc's lowest point is at most this far below the TCP, whatever the hand's tilt
    safe_z = max(p0[2], st["bank_top"] + SAFE_UP + hang, ins["pos"][2])
    if p0[2] < safe_z - 0.005:
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p0, np.array([p0[0], p0[1], safe_z]), R0, 0.0, 0.008, cap=25, eased=True, what="up")}, "up")
    yield from to_pose(ctx, arm, ins["q"], 0.0, v=0.08, cap=100, what="carry", via=False, held=True)
    trace(ctx, arm, "carried", hc["c"])
    for k, h in enumerate((PRE_INSERT, NEAR)):
        if k == 1 and ctx.t > 255:  # little time left: both hands must be home before the end
            ctx.note("no time for the close guide look")
            break
        if k == 1:
            ins = yield from plan(-h)
            if ins is None:
                break
            yield from line_to(ctx, arm, ins["pos"], ins["R"], 0.0, v=0.01, v_end=0.004, end_len=0.01, cap=30, what="slot_near")
        yield from ctx.steps(2)
        st["_hand_mask"] = None
        seen = yield from measure_in_hand(ctx, arm, st, hc["c"], r, f"guide{k + 1}_hand")
        if seen is not None:
            hc["c"] = seen
        got = yield from slot_view(ctx, arm, st, "partial", f"guide{k + 1}")
        m = None
        if got is not None:
            across, turn = V.slot_relative(got["cam"], got["uv"], float(st["slot"]["c"][2]), got["T"])
            ctx.note("guide", k + 1, {"across_mm": round(1000 * across, 2), "turn_deg": round(math.degrees(turn), 2)})
            ctx.result.setdefault("guide_mm", []).append(round(1000 * across, 2))
            if st.get("_hand_mask") is not None:
                m, tinfo = V.tip_vs_slot(got["cam"], got["T"], st["_hand_mask"], got["uv"], hc["c"], r, float(st["slot"]["c"][2]))
                ctx.note("tip vs slot", k + 1, tinfo)
        if m is not None and abs(m) < 0.004:
            # move the hand by m along its closing axis from where it is: fold it into the disc's offset in the hand, so that the
            # plans below (made from the refitted slot) keep it
            p_now, R_now = P.tcp(arms, arm, ctx.q[arm])
            u = R_now[:, 1]
            sc = np.asarray(st["slot"]["c"], dtype=np.float64)
            slot_u = float((sc - p_now) @ u)
            hc["c"] = np.array([hc["c"][0], slot_u - m, hc["c"][2]])
            ctx.result.setdefault("tip_mm", []).append(round(1000 * m, 2))
        ins = yield from plan(-h)
        if ins is None:
            break
        p_now, _ = P.tcp(arms, arm, ctx.q[arm])
        if np.linalg.norm(ins["pos"] - p_now) > 0.0004:
            yield from line_to(ctx, arm, ins["pos"], ins["R"], 0.0, v=0.004, cap=12, what=f"align{k + 1}")
    ins = yield from plan(DEPTH)
    if ins is None:
        return False
    yield from line_to(ctx, arm, ins["pos"], ins["R"], 0.0, v=0.006, v_end=0.003, end_len=0.01, cap=20, what="insert")
    trace(ctx, arm, "before_let_go", hc["c"])
    yield from ctx.run({arm: Grip(None, 0.6, min_t=3, cap=10, ramp=0.2, what="let_go")}, "let_go")
    yield from ctx.steps(3)
    trace(ctx, arm, "after_let_go")
    p, R = P.tcp(arms, arm, ctx.q[arm])
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.05]), R, 0.6, 0.012, cap=15, what="rise")}, "rise")
    return True
