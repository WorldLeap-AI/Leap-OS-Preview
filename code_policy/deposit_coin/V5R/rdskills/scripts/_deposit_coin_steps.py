"""The steps of scripts/deposit_coin.py (its private helper), as generators the script runs with `yield from`: measure a disc standing
in a holder (a low wrist look and a close look from above), take it out, hand it to the other hand in the air, look at the slot, and
lower the disc into the slot under wrist-camera guidance. Geometry in _deposit_coin_plan, image work in _deposit_coin_vision; every
scene fact is measured in the episode."""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib, skills as S
from ..cameras import robot_mask
from ..motion import Grip, Hold, JointMove, Line, safe_joint_move
from . import _deposit_coin_plan as P
from . import _deposit_coin_vision as V

WR = calib.WRIST_NAMES
TZ = calib.TABLE_Z

OPEN = 0.5  # [src:hand-set] open the fingertips enough for the approach while keeping the wrist view clear
TOP_LOOK = 0.04  # fingertips this far above the disc's top for the close look from above
V_DOWN, V_END, V_LIFT = 0.012, 0.004, 0.004  # m per step; the lift is slow: the holder's groove grips the disc
LIFT = 0.05
SQUEEZE = 4  # steps holding the fingers shut before pulling
GIVE_WAIT, GIVE_BACK = 3, 0.05
PRE_INSERT = 0.055  # disc's lowest point above the slot's opening at the first slot-guided look
NEAR = 0.012  # ... and at the second, close one
DEPTH = 0.008  # [src:hand-set] ... and below the opening when the hand lets go (the slot then guides it the rest of the way; development runs)
SAFE_UP = 0.07  # carry height of the disc's lowest point above the container's top (coarse first look)
CLEAR = 0.003  # [src:hand-set] clearance over the holder edge measured in the side view
PADS_SHARE = 0.60  # [src:hand-set] engage this fraction of the exposed disc while leaving clearance above the holder
RETRY_SHARE = 0.77  # [src:hand-set] move the pads lower after an empty lift
EMPTY = 0.006  # [src:calib] shut empty hand reading from gripper calibration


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
    can slide it out of the fingers)."""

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
    p, iou, ious = yield from ctx.call(V.fit_model, views, init, weights, thick=V.THICK, pool="cpu")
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
        # start values only (all are fitted): the radius from the head mask's extent along the disc's plane; the holder as long as the
        # disc, a third of that wide ([src:hand-set] shape of the start), its top at the disc's centre
        r0 = float(st["coin_r0"])
        p0 = np.array([xy[0], xy[1], psi, z_top - r0, r0, z_top - r0, r0, r0 / 3.0])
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
                st["largest_observed_radius"] = max(st.get("largest_observed_radius", 0.), disc["r"])
                # the disc's own pixels in this side view (SAM takes the holder with it): pin its top and where the holder hides it
                part, pinfo = yield from ctx.call(V.coin_part, v[0], st["_low_rgb"], v[1], disc["p"], pool="cpu")
                ctx.note("coin part", pinfo)
                if part is not None:
                    views.append((v[0], part, v[2], "disc"))
                    weights.append(1.5)
                    disc = yield from fit(ctx, views, disc["p"], "low+part", weights)
                    st["largest_observed_radius"] = max(st.get("largest_observed_radius", 0.), disc["r"])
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
        st["largest_observed_radius"] = max(st.get("largest_observed_radius", 0.), disc["r"])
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
                st["largest_observed_radius"] = max(st.get("largest_observed_radius", 0.), disc["r"])
    return disc


# ---------------------------------------------------------------------- the disc in the hand


def measure_in_hand(ctx, arm, st, c_hand, r, tag):
    """Where the disc is in this hand, from its own wrist camera (coin_in_hand_job). -> measured c_hand, or None if the disc is not
    seen hanging from the fingers where a held disc could be."""
    rgb, cam, sm, T = shot(ctx, arm)
    st.pop("_rim_at_limit", None)
    got, info = yield from ctx.call(V.coin_in_hand_job, cam, rgb, T, st["coin_prompts"], sm, c_hand, r)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": tag, "arm": arm})
    ctx.note("in hand", tag, info)
    if got is None:
        return None
    c = got["c_hand"]
    # a held disc hangs with its centre between the fingertips' depth and one radius below them, and about between the pads
    if not (P.TIP - 0.6 * r <= c[0] <= P.TIP + 1.4 * r) or abs(c[1]) > 0.004:
        # [src:measured] the close and oblique views can give different radii for a partly covered rim.
        # Retain a marginal silhouette only for a second wrist view from a different height.
        widest = max(r, st.get("largest_observed_radius", r))
        if P.TIP - 0.6*r <= c[0] <= P.TIP + 1.4*widest and abs(c[1]) <= 0.20*r:
            st["_rim_at_limit"] = (c.copy(), got["mask"])
        ctx.note("in hand", tag, "implausible", rnd(c))
        return None
    # the measurement sees a slip (the disc lower in the fingers) well; when it is shallower than expected it has mostly missed the
    # disc's lower rim in silhouette, so the depth is the larger of the expected and the measured one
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


def remember_bare_bank(ctx, st):
    """Record the empty container while the measured disc is still at the holder or at the handoff."""
    if st.get("approached_with_coin"):
        return
    poses = st.setdefault("bare_poses", [])
    # [src:hand-set] collect distinct arm configurations with different shadows, then preserve the original observations.
    if len(poses) >= 4 or any(float((ctx.q-q).abs().max()) < 0.12 for q in poses):
        return
    poses.append(ctx.q.clone())
    image = ctx.rgb("cam_head").copy()
    cover = robot_mask(ctx.head, ctx.arms, ctx.q, grow=1.5)  # [src:calib] normal conservative arm self-mask.
    st.setdefault("bare_bank", []).append((image, cover))


def heading_from_widths(samples, radius):
    """Fit the undirected face heading to contact widths at two or more known jaw orientations."""
    heads = np.linspace(-math.pi/2., math.pi/2., 181, endpoint=False)  # [src:hand-set] angular search at the wrist alignment resolution.
    # [src:calib] use the measured empty-pad separation as the intercept, not the commanded opening.
    narrow = calib.gap_of_reading(0.)
    losses = np.zeros_like(heads)
    for angle, gap, chord in samples:
        difference = heads - angle
        predicted = narrow*np.abs(np.cos(difference)) + chord*np.abs(np.sin(difference))
        losses += (gap-predicted)**2
    best = int(np.argmin(losses))
    # [src:hand-set] a poor fit needs a fresh observation of which part is between the pads.
    if math.sqrt(losses[best]/len(samples)) > 0.32*radius:
        return None
    return float(heads[best])


def take_disc(ctx, arm, disc, st, tries=2):
    """Straight down from the close look, close across the disc, squeeze, pull it slowly out of its holder; the head camera tells
    whether it left the holder (one more try, after another close look, if it did not). -> held dict(arm, c_hand, r) or None."""
    arms = ctx.arms
    samples = []
    retry_heading = None
    for t in range(tries + 2):  # [src:hand-set] allow two supported changes of heading when the initial contact is broad.
        if st.get("_top_mask") is not None:
            heading = V.holder_heading(st["_top_cam"], st["_top_rgb"], st["_top_mask"], disc)
            if heading is not None:
                ctx.note("groove heading", math.degrees(disc["psi"]), math.degrees(heading))
                disc = dict(disc, psi=heading)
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
        if retry_heading is not None:
            disc = dict(disc, psi=retry_heading)
        pads = (RETRY_SHARE if t and not samples else PADS_SHARE) * (disc["z_top"] - disc["z_low"])
        # [src:calib] The arm mounts straddle x=0. Try a pitched wrist on its own side only
        # if neither upright orientation is reachable from the close measured pose.
        near_side = int(disc["c"][0] > 0.) == arm
        g = yield from ctx.call(P.plan_grasp, arms, arm, ctx.q[arm], disc, 0.04, CLEAR, pads, allow_tilt=near_side, pool="cpu")
        if g is None:
            ctx.note("take: no grasp pose")
            return None
        ctx.note("grasp", {"flip": g["flip"], "tip_z": round(g["z_tip"], 4), "pos": rnd(g["pos"])})
        if samples:
            yield from to_pose(ctx, arm, g["q_pre"], OPEN, what="above_supported_rim")
        yield from line_to(ctx, arm, g["pos"], g["R"], OPEN, v=V_DOWN, v_end=V_END, end_len=0.02, cap=40, what="down")
        yield from ctx.run({arm: Grip(None, 0.0, min_t=4, cap=16, ramp=0.12, what="close")}, "close")
        yield from ctx.run({arm: Hold(None, 0.0, n=SQUEEZE, what="squeeze")}, "squeeze")
        p, R = P.tcp(arms, arm, ctx.q[arm])
        c_hand = R.T @ (np.array([disc["c"][0], disc["c"][1], disc["z_c"]]) - p)
        gap = calib.gap_of_reading(float(ctx.grip[arm]))
        radius = disc["r"]
        # [src:measured] the horizontal chord available above the pad tips depends on their actual height.
        tip_z = float((p + R[:, 0]*P.TIP)[2])
        above = max(0., tip_z - disc["z_c"])
        chord = 2. * math.sqrt(max(0., radius**2 - above**2))
        # [src:hand-set] a large fraction of the measured face between closed pads calls for measuring the contact direction.
        if chord > radius and 0.50*(2.*radius) < gap < 1.3*(2.*radius):
            heading = V.wrap_half(math.atan2(float(R[1, 1]), float(R[0, 1])) - math.pi/2.)
            samples.append((heading, gap, chord))
            ctx.note("supported jaw width", {"heading":round(math.degrees(heading),1),"jaw_mm":round(1000.*gap,1),"chord_mm":round(1000.*chord,1)})
            yield from ctx.run({arm:Grip(None, OPEN, min_t=2, cap=8, ramp=0.25, what="open_on_holder")}, "open_on_holder")
            yield from line_to(ctx, arm, p+np.array([0.,0.,max(2.*radius,0.025)]), R, OPEN, v=V_LIFT, what="above_holder")
            if len(samples) >= 3:
                return None
            if len(samples) == 1:
                # [src:hand-set] distinct orientations distinguish the two face headings consistent with a single opening.
                side = 1. if V.wrap_half(st["coin_psi"]-heading) >= 0. else -1.
                retry_heading = V.wrap_half(heading + side*math.radians(38.))
            else:
                retry_heading = heading_from_widths(samples, radius)
                if retry_heading is None:
                    return None
            ctx.note("supported reorientation", round(math.degrees(retry_heading),1))
            continue
        remember_bare_bank(ctx, st)
        closed_rgb = ctx.rgb(WR[arm])
        reference = V.pad_contrast(closed_rgb)
        width, colour = V.pad_band(closed_rgb)
        cam = ctx.wrist_cam(arm)
        _, _, plane_depth = cam.project((p+R@c_hand)[None])
        diameter = 2.*disc["r"]*cam.K[0] / float(plane_depth[0])
        ctx.note("closed gap", float(ctx.grip[arm]))
        lift = Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, LIFT]), R, 0.0,
                    V_LIFT, eased=True, cap=30, what="lift")
        yield from ctx.run({arm: lift}, "lift")
        yield from ctx.steps(1)
        trace(ctx, arm, "lifted", c_hand)
        seen = yield from measure_in_hand(ctx, arm, st, c_hand, disc["r"], "held")
        ctx.result.setdefault("held", []).append(seen is not None)
        gap = float(ctx.grip[arm])
        ctx.note("lift gap", gap)
        retained, ratio = V.edge_retained(reference, ctx.rgb(WR[arm]))
        ctx.note("edge after lift", retained, ratio)
        confirmed = retained is True or (retained is None and (seen is not None or gap > EMPTY))
        if not confirmed and V.same_rim(ctx.rgb(WR[arm]), width, colour, diameter):
            # [src:hand-set] lift sideways by a measured radius with the fingers closed. The two
            # images distinguish a rim that follows the wrist from the stationary holder below.
            p_test, R_test = P.tcp(arms, arm, ctx.q[arm])
            outward = np.array([-1. if arm == 0 else 1., 0., 0.])
            yield from line_to(ctx, arm, p_test+outward*disc["r"], R_test, 0., v=V_LIFT, what="check_lift")
            occupied = V.source_occupied(st["head_rgb0"], ctx.rgb("cam_head"), st["coin_head_mask"],
                                         robot_mask(ctx.head, arms, ctx.q, grow=1.0))
            confirmed = occupied is not True and V.same_rim(ctx.rgb(WR[arm]), width, colour, diameter)
        if confirmed:
            remember_bare_bank(ctx, st)
            st["giver_edge"] = reference
            st["rim_colour"] = colour
            return dict(arm=arm, c_hand=seen if seen is not None else c_hand, r=disc["r"], source=g, rim=(width, colour))
        # A disc can be in the pads even with weak wrist contrast. Return to its measured support before opening.
        yield from line_to(ctx, arm, p, R, 0., v=V_LIFT, what="support_before_reopen")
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
    coin_len = 2.0 * st["disc"]["r"] if st.get("disc") else 2.0 * float(st["coin_r0"])  # measured, else the head's coarse size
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


def restore_source(ctx, arm, held):
    """Keep the donor closed after an unconfirmed transfer until the disc is supported again."""
    source = held["source"]
    direction = np.array([0., 0., LIFT])
    hover = source["pos"] + direction
    q, ok = P.solve(ctx.arms, arm, hover, source["R"], ctx.q[arm])
    if ok:
        yield from to_pose(ctx, arm, q, 0., what="return_to_source", held=True)
    yield from line_to(ctx, arm, source["pos"], source["R"], 0., v=V_LIFT, what="replace_in_holder")
    yield from ctx.run({arm: Grip(None, OPEN, min_t=2, cap=8, ramp=0.25, what="leave_on_support")}, "leave_on_support")
    yield from line_to(ctx, arm, hover, source["R"], OPEN, v=V_LIFT, what="clear_holder")


def give(ctx, arm, held, st, max_wait=160):
    """The giving hand: to the meeting point, wait until the other hand has closed on the disc, open wide, wait, back away."""
    hand = st.get("hand")
    if hand is None:
        return False
    yield from to_pose(ctx, arm, hand["q_g"], 0.0, v=0.08, cap=100, what="to_hand", via=False, held=True)
    st["hand_centre"] = P.disc_world(ctx.arms, arm, ctx.q[arm], held["c_hand"])  # where the disc is now (the arm's actual pose)
    remember_bare_bank(ctx, st)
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
    nominal = hand["p_t"].copy()
    radius = st["disc"]["r"]
    # [src:measured] the giving hand's actual pose and the fitted disc give the exposed edge at the meeting point.
    far_rim = st["hand_centre"] + hand["d"] * radius
    # [src:hand-set] engage just over half a radius and keep the rest free to slide through the opening.
    tip = far_rim - hand["d"] * (0.55 * radius)
    extra = float((tip - (nominal - hand["d"] * P.TIP)) @ hand["d"])
    extra = float(np.clip(extra, 0.0, 0.45 * radius))  # [src:hand-set] bound the shift by the measured radius.
    targets = [nominal + hand["d"] * extra] if extra > 0 else []
    # The deeper positions are used only after an empty edge check while the giver still supports the disc.
    targets.extend((nominal, nominal - hand["d"] * (0.5 * P.HAND_GAP)))  # [src:hand-set] half the normal pad clearance.
    ctx.note("edge grip", {"extra_mm": round(extra * 1000.0, 2)})
    for target in targets:
        yield from line_to(ctx, arm, target, hand["R_t"], OPEN, v=0.010, v_end=0.004, end_len=0.012, cap=30, what="take_in")
        yield from ctx.run({arm: Grip(None, 0.0, min_t=4, cap=16, ramp=0.12, what="take_close")}, "take_close")
        yield from ctx.run({arm: Hold(None, 0.0, n=SQUEEZE, what="take_squeeze")}, "take_squeeze")
        reference = st["giver_edge"]
        closed_rgb = ctx.rgb(WR[arm])
        receiver_ref = V.pad_contrast(closed_rgb)
        receiver_width, receiver_colour = V.pad_band(closed_rgb)
        edge, ratio = V.edge_retained(reference, ctx.rgb(WR[arm]))
        ctx.note("receiver edge", edge, ratio)
        if edge is True or float(ctx.grip[arm]) > EMPTY:
            break
        yield from ctx.run({arm: Grip(None, OPEN, min_t=2, cap=8, ramp=0.25, what="receiver_reopen")}, "receiver_reopen")
    else:
        yield from to_pose(ctx, arm, hand["q_t_pre"], OPEN, what="receiver_clear")
        flag(ctx, "abort")
        return None
    flag(ctx, "taker_closed")
    yield from wait_flag(ctx, ("giver_open", "abort"), 40)
    c_hand = P.held_in_hand(ctx.arms, arm, ctx.q[arm], st["hand_centre"])
    ctx.note("taken", "c_hand", rnd(c_hand))
    seen = yield from measure_in_hand(ctx, arm, st, c_hand, st["disc"]["r"], "taken")
    ctx.result["taken_seen"] = seen is not None
    if seen is not None:
        c_hand = seen
    transferred, ratio = V.edge_retained(receiver_ref, ctx.rgb(WR[arm]))
    ctx.note("after handover", transferred, ratio)
    if seen is None and transferred is False and float(ctx.grip[arm]) <= EMPTY:
        p, R = P.tcp(ctx.arms, arm, ctx.q[arm])
        cam = ctx.wrist_cam(arm)
        _, _, depth = cam.project((p+R@c_hand)[None])
        radius = st["disc"]["r"]
        diameter = 2.*radius*cam.K[0] / float(depth[0])
        if not V.same_rim(ctx.rgb(WR[arm]), receiver_width, receiver_colour, diameter):
            return None
        # [src:hand-set] the donor is clear. Move a measured radius with closed fingers and
        # verify that the acquired rim keeps its width and colour from the new viewpoint.
        yield from line_to(ctx, arm, p+np.array([0., 0., radius]), R, 0., v=V_LIFT, what="check_transfer")
        if not V.same_rim(ctx.rgb(WR[arm]), receiver_width, receiver_colour, diameter):
            return None
    trace(ctx, arm, "handed_over", c_hand)
    return dict(arm=arm, c_hand=c_hand, r=st["disc"]["r"], rim=(receiver_width, receiver_colour))


# ---------------------------------------------------------------------- into the slot


def observed_rim(ctx, arm, held, centre):
    """Width and material in the calibrated pad gap, scaled by the measured disc diameter."""
    rgb = ctx.rgb(WR[arm])
    width, colour = V.pad_band(rgb)
    p, rot = P.tcp(ctx.arms, arm, ctx.q[arm])
    cam = ctx.wrist_cam(arm)
    depth = cam.project((p + rot @ centre)[None])[2][0]
    diameter = 2.0 * held["r"] * cam.K[0] / depth
    reference = held.get("rim")
    agrees = reference is not None and V.same_rim(rgb, *reference, diameter)
    return width, colour, diameter, agrees


def recheck_carried(ctx, arm, held, st):
    """Keep the jaws closed and observe the same pad gap against a different background."""
    previous = observed_rim(ctx, arm, held, held["c_hand"])
    p, rot = P.tcp(ctx.arms, arm, ctx.q[arm])
    # [src:measured] move one measured radius away from the surface while maintaining the grasp.
    yield from line_to(ctx, arm, p+np.array([0.,0.,held["r"]]), rot, 0., v=V_LIFT, what="check_carried_rim")
    seen = yield from measure_in_hand(ctx, arm, st, held["c_hand"], held["r"], "check_carried")
    _, _, diameter, agrees = observed_rim(ctx, arm, held, held["c_hand"])
    follows = V.same_rim(ctx.rgb(WR[arm]), *previous[:2], diameter)
    if seen is not None:
        held["c_hand"] = seen
    return seen is not None or (previous[3] and agrees and follows)


def insert(ctx, arm, held, st):
    """Carry the disc high over the slot with its plane along the slot, then two slot-guided looks on the way down (the slot's line
    against the plane the disc hangs in: the camera is in that plane, so what is measured is the misalignment itself), lower the
    disc's edge into the slot, let go, rise. -> True if it let go over the slot."""
    st["approached_with_coin"] = True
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
    guide_rims = []
    marginal = []
    visual_fit = False
    recent_slot = False
    for k, h in enumerate((PRE_INSERT, NEAR)):
        if k == 1:
            ins = yield from plan(-h)
            if ins is None:
                break
            yield from line_to(ctx, arm, ins["pos"], ins["R"], 0.0, v=0.01, v_end=0.004, end_len=0.01, cap=30, what="slot_near")
        yield from ctx.steps(2)
        st["_hand_mask"] = None
        seen = yield from measure_in_hand(ctx, arm, st, hc["c"], r, f"guide{k + 1}_hand")
        guide_rims.append(observed_rim(ctx, arm, held, hc["c"]))
        marginal.append(st.get("_rim_at_limit"))
        if seen is not None:
            hc["c"] = seen
            visual_fit = True
        got = yield from slot_view(ctx, arm, st, "partial", f"guide{k + 1}")
        m = None
        if got is not None:
            recent_slot = True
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
    held["c_hand"] = hc["c"]
    tracked = False
    if len(guide_rims) == 2 and all(item[3] for item in guide_rims):
        tracked = V.same_rim(ctx.rgb(WR[arm]), *guide_rims[0][:2], guide_rims[-1][2])
    if not (visual_fit or tracked) and len(marginal) == 2 and all(v is not None for v in marginal):
        (c1,m1),(c2,m2) = marginal
        w1,col1,_,_ = guide_rims[0]
        current = ctx.rgb(WR[arm])
        diameter = guide_rims[-1][2]
        # [src:hand-set] require the same grasp-relative outline and material while the wrist moves over a changing background.
        overlap = float((m1 & m2).sum()) / max(1, int((m1 | m2).sum()))
        old_colour = held.get("rim")
        colour_ok = old_colour is not None and np.linalg.norm(old_colour[1]-col1) < 32.
        if overlap > 0.67 and np.linalg.norm(c1-c2) < 0.18*r and colour_ok and V.same_rim(current,w1,col1,diameter):
            tracked = True
            ctx.note("rim follows wrist", round(overlap,2))
    if not (visual_fit or tracked):
        present = yield from recheck_carried(ctx, arm, held, st)
        if not present:
            st["uncertain_carry"] = True
            ctx.note("guide needs fresh grasp")
            return False
        hc["c"] = held["c_hand"]
    if not recent_slot:
        measured = yield from slot_view(ctx, arm, st, "partial", "confirm_opening")
        if measured is None:
            st["pending_insert"] = True
            return False
    st["uncertain_carry"] = False
    depth = DEPTH
    if st["slot"].get("seen"):
        # [src:measured] exposed length from the fitted disc and the robot's fingertip geometry.
        exposed = float(hc["c"][0] + r - P.TIP)
        # [src:hand-set] keep a small clearance between the finger pads and the rim.
        depth = max(0.0, exposed - 0.004)
    ins = yield from plan(depth)
    if ins is None:
        return False
    yield from line_to(ctx, arm, ins["pos"], ins["R"], 0.0, v=0.006, v_end=0.003, end_len=0.01, cap=20, what="insert")
    if st["slot"].get("seen"):
        # [src:hand-set] if contact arrests the descent, lift clear and use the next wrist view to realign.
        actual, _ = P.tcp(arms, arm, ctx.q[arm])
        if actual[2] - ins["pos"][2] > 0.004:
            retry = yield from plan(-NEAR)
            if retry is not None:
                yield from line_to(ctx, arm, retry["pos"], retry["R"], 0.0, what="clear_lip")
            st["pending_insert"] = True
            return False
    trace(ctx, arm, "before_let_go", hc["c"])
    # [src:hand-set] equalise finger pressure gradually while the slot guides the rim.
    yield from ctx.run({arm: Grip(None, 0.12, min_t=3, cap=10, ramp=0.04, what="ease_open")}, "ease_open")
    st["pending_insert"] = False
    yield from ctx.run({arm: Grip(None, 0.6, min_t=3, cap=10, ramp=0.2, what="let_go")}, "let_go")
    yield from ctx.steps(3)
    trace(ctx, arm, "after_let_go")
    p, R = P.tcp(arms, arm, ctx.q[arm])
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.05]), R, 0.6, 0.012, cap=15, what="rise")}, "rise")
    rgb, cam, robot, _ = shot(ctx, arm)
    st["surface_views"] = [(cam, rgb, robot)]
    return True


def recover_visible_rim(ctx, st):
    """Inspect an exposed rim in calibrated views before bringing the fingers up to its free edge."""
    arm, (mask, colour) = st["k"], st["surface_patch"]
    radius, slot = st["disc"]["r"], st["slot"]["c"]
    views = list(st.get("surface_views", []))
    u, v = V.pixels(mask)
    depth = ctx.mem.get("depth_head")
    aim = np.median(ctx.head.to_plane(u, v, slot[2]), axis=0)
    if depth is not None:
        samples = depth[v.astype(int), u.astype(int)]
        valid = np.isfinite(samples) & (samples > 0)
        if valid.any():
            measured = np.median(
                ctx.head.backproject(samples[valid], u[valid], v[valid]), axis=0
            )
            if (
                TZ <= measured[2] <= slot[2] + 2 * radius
            ):  # [src:measured] bracket the patch between table and lip.
                aim = measured
    # [src:hand-set] use oblique looks, from alternate sides of the exposed patch on successive attempts.
    angles = [(-35.0, 0.0, 35.0), (35.0, 0.0, -35.0)]
    previous = st.get("surface_looks", 0)
    st["surface_looks"] = previous + 1

    def locate():
        options = yield from ctx.call(
            V.surface_grips, ctx.head, mask, colour, views, slot, radius, pool="cpu"
        )
        if not options:
            return None
        return (
            yield from ctx.call(
                P.surface_grasp, ctx.arms, arm, ctx.q[arm], options, pool="cpu"
            )
        )

    grasp = yield from locate()
    for azimuths in (
        angles[previous % len(angles)],
        angles[(previous + 1) % len(angles)],
    ):
        if grasp is not None:
            break
        look = yield from ctx.call(
            ctx.rig.plan_look,
            arm,
            aim,
            ctx.q[arm],
            (0.17, 0.22),
            (32.0, 48.0),
            azimuths,
            float(slot[2]) + 0.025,
            pool="cpu",
        )  # [src:hand-set] keep the wrist clear of the shell.
        if look is None:
            continue
        yield from to_pose(ctx, arm, look["q"], OPEN, what="inspect_surface")
        yield from ctx.steps(2)  # [src:hand-set] let the moving wrist image settle.
        rgb, cam, robot, _ = shot(ctx, arm)
        views.append((cam, rgb, robot))
        grasp = yield from locate()
    if grasp is None:
        # A different pair of wrist views can resolve an edge hidden in the current one.
        st["surface_views"] = views[
            -2:
        ]  # [src:hand-set] retain the most recent unobstructed views.
        st["clear_for_check"] = True
        return False
    shape, pos, rot, pre = grasp
    yield from to_pose(ctx, arm, pre, OPEN, what="over_surface_edge")
    yield from line_to(ctx, arm, pos, rot, OPEN, v=V_LIFT, what="reach_surface_edge")
    actual, R = P.tcp(ctx.arms, arm, ctx.q[arm])
    if (
        np.linalg.norm(actual - pos) > 0.35 * radius
    ):  # [src:hand-set] an arrested approach needs a new angle.
        yield from to_pose(ctx, arm, pre, OPEN, what="clear_surface_edge")
        st["clear_for_check"] = True
        st["surface_views"] = []
        return False
    yield from ctx.run(
        {arm: Grip(None, 0.0, min_t=4, cap=16, ramp=0.12, what="surface_pinch")},
        "surface_pinch",
    )  # [src:calib] original rim pickup.
    local = R.T @ (shape["centre"] - actual)
    reference = V.pad_contrast(ctx.rgb(WR[arm]))
    surface_rim = V.pad_band(ctx.rgb(WR[arm]))
    yield from line_to(
        ctx,
        arm,
        actual + np.array([0.0, 0.0, LIFT]),
        R,
        0.0,
        v=V_LIFT,
        what="lift_surface_edge",
    )
    seen = yield from measure_in_hand(ctx, arm, st, local, radius, "surface_edge")
    retained, _ = V.edge_retained(reference, ctx.rgb(WR[arm]))
    free = mask & ~robot_mask(ctx.head, ctx.arms, ctx.q)
    # [src:hand-set] confirm that the original patch has cleared, or inspect the new wrist silhouette when it is occluded.
    changed = None
    if free.sum() >= 0.45 * mask.sum():
        fresh = V.lab_image(ctx.rgb("cam_head"))[..., 1:]
        changed = float(np.median(np.linalg.norm(fresh[free] - colour, axis=1))) > 20.0
    if (changed is True and (seen is not None or retained is True)) or (
        changed is None and seen is not None and retained is True
    ):
        st["held"] = dict(arm=arm, c_hand=seen if seen is not None else local, r=radius, rim=surface_rim)
        st.pop("surface_patch", None)
        st["surface_views"] = []
        st["clear_for_check"] = True
        st["released"] = bool((yield from insert(ctx, arm, st["held"], st)))
        return True
    yield from line_to(ctx, arm, actual, R, 0.0, v=V_LIFT, what="return_to_surface")
    yield from ctx.run(
        {arm: Grip(None, OPEN, what="leave_supported")}, "leave_supported"
    )
    yield from to_pose(ctx, arm, pre, OPEN, what="clear_surface_edge")
    st["surface_views"] = []
    st["clear_for_check"] = True
    return False


def clear_inspection_view(ctx, st):
    """Pick a clear head view on a short withdrawal and confirm visibility at the arm's actual joints."""
    source, bank = st["coin_head_mask"], st["bank_mask"]
    slot = st["slot"]["c"]
    u, v, depth = ctx.head.project(np.asarray(slot)[None])
    extent = st["disc"]["r"] * ctx.head.K[0] / depth[0]
    yy, xx = np.ogrid[:bank.shape[0], :bank.shape[1]]
    mouth = (xx-u[0])**2 + (yy-v[0])**2 <= (1.5*extent)**2  # [src:hand-set] include the visible lip around the opening.
    def clear(q):
        robot = robot_mask(ctx.head, ctx.arms, q, grow=1.0)
        # [src:hand-set] allow small edge occlusions but keep the opening and most of each search region visible.
        return not robot[mouth].any() and (~robot[source]).mean() >= 0.80 and (~robot[bank]).mean() >= 0.94
    if not clear(ctx.q):
        start = [q.clone() for q in ctx.q]
        home, wide = ctx.q_start, ctx.shell.q_wide
        # [src:calib] choose among known home and open-table viewing poses; the other arm can stay put if it is already clear.
        placing = st["k"]
        one_wide = [wide[a] if a == placing else start[a] for a in (0,1)]
        best = None
        for end in (home, one_wide, wide):
            for fraction in (0.33, 0.67, 1.0):  # [src:hand-set] compare intermediate visible poses before moving.
                q = [a + fraction*(b-a) for a,b in zip(start,end)]
                if not clear(q):
                    continue
                travel = max(float((x-y).abs().max()) for x,y in zip(start,q))
                back = max(float((x-y).abs().max()) for x,y in zip(q,home))
                if best is None or travel+back < best[0]:
                    best = (travel+back, q)
        target = wide if best is None else best[1]
        moves = {a:safe_joint_move(ctx.arms,a,start[a],target[a],1.0,via=wide[a],v=0.13,tol=0.02,cap=80,what="view_on_withdrawal")
                 for a in (0,1) if float((target[a]-start[a]).abs().max()) > 0.02}  # [src:calib] regular return profile.
        if moves:
            yield from ctx.run(moves, "view_on_withdrawal", until=lambda: clear(ctx.q))
        if not clear(ctx.q) and any(float((wide[a]-ctx.q[a]).abs().max()) > 0.03 for a in (0,1)):
            yield from S.observe_pose(ctx)
    yield from ctx.steps(1)  # [src:hand-set] obtain a new image after withdrawal.
