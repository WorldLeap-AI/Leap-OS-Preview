"""Seeing for putting slices into a toaster: which thing on the table is the toaster, its top (height, slots), its lever, and the
standing slices in a rack.

Inputs: the head and wrist RGB images, the camera models (head calibration; wrist = FK x hand-eye), SAM 3 masks, the calibrated table.
No asset, mesh, layout or simulator quantity. Generic priors, written where they are used: a toaster is a box, tall enough to hold a
slice standing, with one or two long openings in its top and a lever on the end that faces its user; a slice of bread is a thin plate
that stands on edge in a rack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .. import calib, disc_vision as DV, seg as SG, skills as S
from ..cameras import triangulate
from . import _make_toast_top as TP
from . import _make_toast_lever_edges as LE
from ._make_toast_move import Lever, Slice, Slot, hor

TZ = calib.TABLE_Z
# The toaster by words: the instruction's "toaster" (SAM 3 finds a plain box-shaped one under "box" / "device" only) and generic
# box / appliance words. Which candidate is the toaster is decided by looking at it from above (measure_toaster): the long openings.
TOASTER_PROMPTS = TP.BOX_PROMPTS
BREAD_PROMPTS = ("slice of bread", "bread slice", "bread", "toast")
END_BY_FINGER = True  # find_slices: choose the row's end by which finger will meet the slice first
# [src:hand-set] where along a slice's top edge, seen from above, the grasp line is taken: this far inside the edge's far rim (the rim
# away from the camera's foot point). A placement correction, not the slice's thickness; the value is kept from earlier versions (a
# dose curve of _make_toast_move.TAKE_SHIFT, which moves the same grasp line, was flat around where it puts the line).
EDGE_IN = 0.0025
# [src:hand-set] a strip under the camera narrower than this is one top edge seen from straight above (wider: something else is in it)
STRIP_ONE = 0.015
# [src:rl] strip width (mm, close top look) under which a standing slice is taken as leaning back onto its neighbour: where the
# take restarts' success curves of the two hand orientations cross (runs/tk1: towards the free side better under 12 mm, away better
# from 13-14 mm up)
STRIP_LEAN_MM = 13.0


@dataclass
class Toaster:
    found: object
    top: float
    slots: list
    lever: Lever | None
    head_mask: np.ndarray
    box: tuple | None = None  # its top's outline: (centre xy, heading of the long side, long, short)
    arm: int = 1  # the hand that looked at it (the one on its side)
    info: dict = field(default_factory=dict)
    opening_view: tuple | None = None


def _dil(m, px):
    k = 2 * int(px) + 1
    return cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)


# ---------------------------------------------------------------------- jobs (worker threads; no agent state)


def slices_job(cam, rgb, z_top, near_xy, radius=0.2, prompts=BREAD_PROMPTS, self_mask=None):
    """Standing slices in a (nearly) top-down wrist image: SAM 3 masks of slices, each measured on the plane of the slices' top
    edges. A slice seen from above shows its top edge and, by perspective, some of the face turned to the camera; the top edge is
    the strip's side away from the point under the camera. -> [dict(top=(x, y), u, n, width, ...)]."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.3, 200)
    cands = []
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            if m.sum() < 200:
                continue
            cands.append((float(s), m, text))
    cands = SG.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.6)
    nadir = np.asarray(cam.pos[:2], dtype=np.float64)
    out = []
    for s, m, text in cands:
        vs, us = np.nonzero(m)
        P = cam.to_plane(us.astype(np.float64) + 0.5, vs.astype(np.float64) + 0.5, z_top)
        P = P[np.isfinite(P).all(1)][:, :2]
        if len(P) < 100:
            continue
        c0, d, var = DV.line2d(P)
        if math.hypot(c0[0] - near_xy[0], c0[1] - near_xy[1]) > radius:
            continue
        el = math.sqrt(var[0] / max(var[1], 1e-12))
        if el < 2.0:  # not a strip (a slice lying flat, or a merged mask)
            continue
        nrm = np.array([-d[1], d[0]])
        al, ac = (P - c0) @ d, (P - c0) @ nrm
        lo, hi = float(np.percentile(al, 2)), float(np.percentile(al, 98))
        side = float((nadir - c0) @ nrm)
        a_lo, a_hi = float(np.percentile(ac, 4)), float(np.percentile(ac, 96))
        if a_lo < side < a_hi and a_hi - a_lo < STRIP_ONE:  # right under the camera: the strip is the top edge itself
            mid = 0.5 * (a_lo + a_hi)
        else:  # the strip's side away from under the camera is the top edge's far rim (held-out: taking the strip's middle for
            # a slice 1-2 cm off the camera's foot point put it 4-5 mm too near)
            mid = a_lo + EDGE_IN if side > 0.5 * (a_lo + a_hi) else a_hi - EDGE_IN
        top = c0 + 0.5 * (lo + hi) * d + mid * nrm
        out.append(dict(top=top, u=np.array([d[0], d[1], 0.0]), n=np.array([nrm[0], nrm[1], 0.0]), width=hi - lo, score=s, prompt=text,
                        strip_mm=round(1000 * (np.percentile(ac, 96) - np.percentile(ac, 4)), 1), px=int(m.sum())))
    return out


# ---------------------------------------------------------------------- skills


def _look(ctx, arm, plan, what):
    from ..motion import JointMove, safe_joint_move

    ms = {arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.015, cap=45, what=what)}
    o = 1 - arm
    # the other hand out of the way first - not with two hands at once (a two_hands hand's ctx: the other hand is busy with its
    # own work, and two_hands.go keeps the arms apart)
    if getattr(ctx, "_pr", None) is None and float((ctx.q[o] - ctx.shell.q_wide[o]).abs().max()) > 0.05:
        ms[o] = JointMove(ctx.shell.q_wide[o], float(ctx.tg[o]), v=0.13, tol=0.03, cap=60, what="park")
    yield from ctx.run(ms, what)
    yield from ctx.steps(2)
    return ctx.rgb(S.WR[arm]).copy(), ctx.wrist_cam(arm)




TOP_OFFS = ((0.0, 0.0), (0.0, -0.03), (0.03, 0.0), (-0.03, 0.0))
MIN_TOP = 0.07  # a toaster's top is at least this far over the table (it holds a slice of bread standing)
# [src:hand-set] when the monocular depth gives no height: the height over the table the first top-down looks aim at (the middle of
# the band the arms' wrist looks are planned for); the looks that follow measure the real one (the toaster's rim, the slices' tops by touch)
Z_LOOK = 0.135
PRE_SAME = 0.03  # [src:hand-set] the opening's close look counts for the row find_slices finds if their middles are this close (m)
ROW_R = 0.09  # [src:hand-set] how far from the middle of a group of head "bread" masks a mask still counts as part of that row
W_SANE = (0.03, 0.30)  # [src:hand-set] a safety range on a slice's measured width: it only catches a broken measurement
SEEN_PX = 120  # [src:hand-set] head-image pixels of a slice inside a slot's opening (cast into the image) for the slot to count as holding one


def closer_rim_view(ctx, found, target, arms):
    """When a high top view is unreachable, stay clear of the observed box and aim a wrist at its rim."""
    projected = ctx.head.mask_points_on_plane(found.mask, target[2])
    surface = projected[np.isfinite(projected).all(axis=1)]
    # [src:hand-set] Sample the visible box footprint for the robot model's clearance check.
    obstacle = surface[::max(1, (len(surface)+31)//32)] if len(surface) else None
    for arm in arms:
        # [src:model] The wrist rig's ordinary close top views use its calibrated hand-eye transform.
        plan = yield from ctx.call(ctx.rig.plan_top_look, arm, target, ctx.q[arm], obstacles=obstacle, pool="cpu")
        if plan is not None:
            return plan, arm
    for arm in arms:
        # [src:hand-set] Look steeply down from an offset when neither arm can get above the box.
        plan = yield from ctx.call(ctx.rig.plan_look, arm, target, ctx.q[arm], dists=(.24,.20,.16),
                                   elevs_deg=(65.,55.,45.), obstacles=obstacle, pool="cpu")
        if plan is not None:
            return plan, arm
    return None, None


def measure_toaster(ctx, found, xy, h, arms=None):
    """Look at a candidate from straight above with the wrist camera of the hand on its side: the outline of its top and the openings
    in it; a second look from 10 cm aside gives the height of the plane the openings lie in (TP.rim_sweep). It is the toaster if it
    has two slots (or one wide opening: a divider) in a top well over the table. Then two close looks at its end for the lever.
    -> Toaster or None (not a toaster, or it could not be looked at)."""
    z0 = TZ + (min(0.24, max(h, 0.06) + 0.03) if h else Z_LOOK)  # the monocular height runs low on tall things
    tgt = np.array([xy[0], xy[1], z0])
    plan, arm = None, None
    allowed = arms or ((1, 0) if xy[0] > 0 else (0, 1))
    for arm in allowed:
        plan = yield from ctx.call(ctx.rig.plan_top_look, arm, tgt, ctx.q[arm], (0.28, 0.32, 0.24, 0.36), TOP_OFFS, pool="cpu")
        if plan is not None:
            break
    close_view = plan is None
    if close_view:
        plan, arm = yield from closer_rim_view(ctx, found, tgt, allowed)
        if plan is not None:
            ctx.note("toaster: reachable close view", arm, round(plan["dist"], 3), round(plan["elev"]))
    if plan is None:
        ctx.note("toaster: no top look", np.round(xy, 3).tolist())
        return None
    rgb_a, cam_a = yield from _look(ctx, arm, plan, "look_top")
    from ._make_toast_seat import wrist_view
    opening_view = (ctx.q[arm].clone(), wrist_view(ctx, arm))
    top = yield from ctx.call(TP.top_masks_job, cam_a, rgb_a, S.wrist_self_mask(ctx, arm), xy, z0)
    if top["box"] is None or not top["opens"]:
        ctx.note("toaster: no openings in this one's top", top["info"])
        return None
    s = 1.0 if arm == 1 else -1.0
    z, iou = z0, None
    plan = yield from ctx.call(ctx.rig.plan_top_look, arm, tgt, ctx.q[arm], (0.22, 0.26, 0.19, 0.3),
                               ((0.10 * s, 0.0), (0.0, -0.10), (-0.10 * s, 0.0), (0.08 * s, -0.06), (0.06 * s, 0.0)), pool="cpu")
    if plan is not None:
        rgb_b, cam_b = yield from _look(ctx, arm, plan, "look_top_side")
        top_b = yield from ctx.call(TP.top_masks_job, cam_b, rgb_b, S.wrist_self_mask(ctx, arm), xy, z0)
        if top_b["opens"]:
            top, z, iou = yield from ctx.call(TP.stereo_housing, cam_a, top, cam_b, top_b, z0, pool="cpu")
            if iou < 0.35:  # the two looks do not show the same openings: no height from them
                ctx.note("toaster: the two top looks disagree", round(iou, 2))
                z, iou = z0, None
    sl, box, info = TP.slots_on_plane(cam_a, top, z)
    info.update(top["info"], z=round(z, 4), z0=round(z0, 4), iou=None if iou is None else round(iou, 2))
    # [src:common-sense] A single undivided opening on a generic box seen at close
    # range is ambiguous. Require a matching second view before inferring two slots.
    if close_view and info.get("kind") != "two openings" and iou is None:
        ctx.note("toaster: unconfirmed single opening", info)
        return None
    if len(sl) < 2 or z - TZ < MIN_TOP:
        ctx.note("toaster: not this one", info)
        return None
    slots = [Slot(c=np.asarray(q["c"], dtype=np.float64), d=hor(q["d"]), half=float(q["half"]), wide=float(q["wide"])) for q in sl[:2]]
    # [src:instruction] A generic box with a single hole needs another identifying
    # feature: the lever named by the user. Two independently seen slots already
    # supply that evidence, as does a semantic identification of the toaster.
    needs_lever = info.get("kind") != "two openings" and TOASTER_PROMPTS[0] not in (found.prompt, info.get("box_prompt"))
    measurements = [(np.round(q.c, 4).tolist(), round(math.degrees(math.atan2(q.d[1], q.d[0])), 1),
                     round(q.half, 4), round(q.wide, 4)) for q in slots]
    if not needs_lever:
        ctx.note("slots", round(z, 4), info, measurements)
    lever = yield from measure_lever(ctx, arm, box, z)
    if needs_lever:
        observed = lever is not None and (lever.info.get("how") == "two looks" or lever.info.get("on_slit", 0) > 0)
        if observed:
            ctx.note("slots", round(z, 4), info, measurements)
        else:
            info["needs_another_side"] = True
            ctx.note("toaster: opening without a verified lever", arm)
    return Toaster(found=found, top=z, slots=slots, lever=lever, head_mask=found.mask, box=box, arm=arm, info=info, opening_view=opening_view)


def measure_lever(ctx, arm, box, z_top, verify_face=False):
    """Two close looks (low and high) at the toaster's end that faces the robot (a toaster is set down with its lever towards whoever
    uses it), the lever's knob found in each (TP.lever_view_job) and placed in 3-D where the two looks agree (TP.lever_point). -> Lever or None."""
    bc, yaw, lo, sh = box
    ax = np.array([math.cos(yaw), math.sin(yaw)])
    if ax[1] > 0:
        ax = -ax
    end = np.asarray(bc) + 0.5 * lo * ax
    tgt = np.array([end[0], end[1], TZ + 0.55 * (z_top - TZ)])
    side = -1.0 if arm == 0 else 1.0
    az0 = math.degrees(math.atan2(ax[0], -ax[1])) * side  # plan_look's azimuth for a camera straight out of that end
    views, images = [], []
    # the two looks from different sides as well as different heights: a lever's slit runs up and down the end, and two cameras in
    # the plane of the slit cannot tell its knob from a dial further along it (their rays all meet somewhere in that plane)
    for kind, el, azs in (("lever_low", 35.0, (-25.0, -40.0, -10.0, 0.0, 15.0)), ("lever_high", 62.0, (25.0, 40.0, 10.0, 0.0, -15.0))):
        plan = yield from ctx.call(ctx.rig.plan_look, arm, tgt, ctx.q[arm], (0.2, 0.24, 0.17), (el, el + 8.0, el - 8.0),
                                   tuple(az0 + a for a in azs), pool="cpu")
        if plan is None:
            ctx.note("lever: no look", kind)
            continue
        rgb, cam = yield from _look(ctx, arm, plan, "look_" + kind)
        region = TP.box_region(cam, box, z_top + 0.01, TZ, rgb.shape[:2])
        robot = S.wrist_self_mask(ctx, arm)
        distance = float(plan["dist"])
        images.append((cam, rgb, robot, region, TP.LEVER_PROMPTS, distance))
        v = yield from ctx.call(TP.lever_view_job, *images[-1])
        views.append((cam, v))
    if not views:
        return None
    cam0, v0 = views[0]
    cam1, v1 = views[1] if len(views) > 1 else (cam0, None)
    P, info = TP.lever_point(cam0, v0, cam1, v1, end, ax, 0.5 * sh, z_top, TZ)
    # The provisional point lies on the assumed end plane. After a shallow contact
    # use both side silhouettes and the vertical guide before revisiting this point.
    provisional = info.get("how") == "one look on the end's plane"
    if len(images) == 2 and (P is None or (verify_face and provisional)):
        # The top can describe only the inner well. Bound the end using the two side silhouettes.
        body_a = yield from ctx.call(TP.side_housing, *images[0])
        body_b = yield from ctx.call(TP.side_housing, *images[1])
        if body_a is not None and body_b is not None:
            measured_end = TP.visible_end(box, ax, tgt[2], [(cam0, body_a[0]), (cam1, body_b[0])])
            if measured_end is not None:
                point, evidence = TP.lever_point(cam0, body_a[1], cam1, body_b[1], measured_end, ax, 0.5 * sh, z_top, TZ)
                ctx.note("side housing lever", np.round(measured_end, 4).tolist(), evidence, body_a[1]["info"], body_b[1]["info"])
                # [src:common-sense] A new point must have two rays plus a visible guide beside the knob.
                if point is not None and evidence.get("how") == "two looks" and evidence.get("on_slit"):
                    P, info = point, evidence
                    info["side_housing"] = True
                else:
                    point, edge_info = yield from ctx.call(LE.guided_face, images, (body_a[0], body_b[0]),
                                                           measured_end, ax, sh, z_top, tgt[2], pool="cpu")
                    ctx.note("side lever face", edge_info)
                    if point is not None:
                        P, info = point, edge_info
    info["views"] = [v["info"] for _, v in views]
    if P is None:
        ctx.note("lever not found", info)
        return None
    out = np.array([ax[0], ax[1], 0.0])
    ctx.note("lever", np.round(P, 4).tolist(), np.round(out, 3).tolist(), info)
    return Lever(p=np.asarray(P, dtype=np.float64), out=out, info=info)


def find_toaster(ctx, cands=None, arms=None):
    """The toaster: of the box-like things the head camera shows, the one that turns out to have slots in a top well over the table
    when looked at from above (the instruction's own word and a tall shape decide which is looked at first; a table can hold other
    devices and boxes). cands: toaster_cands' list if the head looked already; arms: the hands that may look.
    -> Toaster (top height, two slots, lever) or None."""
    if cands is None:
        cands = yield from toaster_cands(ctx)
    uncertain = []
    for val, f, xy, h in cands:
        t = yield from measure_toaster(ctx, f, xy, h, arms)
        if t is None:
            continue
        if not t.info.get("needs_another_side"):
            return t
        uncertain.append((f, xy, h, t.arm))
    for found, xy, height, previous in uncertain:
        other = 1 - previous
        if arms is not None and other not in arms:
            continue
        t = yield from measure_toaster(ctx, found, xy, height, (other,))
        if t is not None and not t.info.get("needs_another_side"):
            return t
    ctx.note("toaster: none of the candidates has slots")
    return None


def toaster_cands(ctx):
    """The head camera's box-like things, best first (find_toaster). -> [(value, found, xy, height or None)]."""
    founds = yield from S.see(ctx, TOASTER_PROMPTS, threshold=0.1, min_area=1500, max_area=60000)
    yield from S.scene(ctx)
    if not founds:
        ctx.note("toaster: nothing box-like")
        return []
    cands = []
    for f in founds[:10]:
        _, h = S.coarse_of(ctx, f.mask)
        P = ctx.head.mask_points_on_plane(f.mask, TZ + 0.5 * (h if h else Z_LOOK))
        P = P[np.isfinite(P).all(1)]
        if len(P) < 30:
            continue
        xy = np.median(P, 0)[:2]
        if abs(xy[0]) > 0.62 or not (-0.42 < xy[1] < 0.32):  # where a hand can work (the table is larger than that)
            continue
        val = float(f.score) + (1.0 if f.prompt == TOASTER_PROMPTS[0] else 0.0)
        if h is not None:  # a toaster stands tall (a keyboard, a book, a tablet do not)
            val += 0.5 if h >= 0.09 else (-0.5 if h < 0.05 else 0.0)
        cands.append((val, f, xy, h))
        ctx.note("toaster cand", f.prompt, round(float(f.score), 3), np.round(xy, 3).tolist(), None if h is None else round(h, 3), round(val, 2))
    cands.sort(key=lambda c: -c[0])
    return cands


def edge_offset_job(cam, rgb, self_mask, z_top, p_mid, n, u, free, prompts=BREAD_PROMPTS, reach=0.03):
    """The end slice about to be taken, seen from the pre-grasp pose: the wrist camera sits in the hand's own middle plane, so a
    slice that lies in that plane shows only its top edge, right under the camera, and one that lies e to the side shows its top
    edge e to that side (and some of the face turned to the camera, nearer the middle). On the plane of the tops the mask's side
    away from the camera is the top edge's far rim. Of the slices seen, the end one: the furthest towards the free side.
    -> (how far that slice's middle plane lies from p_mid along n, info) or (None, info).
    p_mid: where the slice's middle plane was taken to be (a point on the grasp line); u: along the top edge; free: unit normal
    towards the row's free side."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.3, 200)
    n2, u2 = np.asarray(n, dtype=np.float64)[:2], np.asarray(u, dtype=np.float64)[:2]
    sgn = 1.0 if float(np.asarray(free, dtype=np.float64)[:2] @ n2) > 0 else -1.0
    foot = float((np.asarray(cam.pos)[:2] - np.asarray(p_mid)[:2]) @ n2)  # the camera's own place along n
    found = []
    for text in prompts:
        sc, ms = res[text]
        for sc_, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            if m.sum() < 200:
                continue
            vs, us = np.nonzero(m)
            P = cam.to_plane(us.astype(np.float64) + 0.5, vs.astype(np.float64) + 0.5, z_top)
            P = P[np.isfinite(P).all(1)][:, :2]
            if len(P) < 100:
                continue
            a, b = (P - np.asarray(p_mid)[:2]) @ n2, (P - np.asarray(p_mid)[:2]) @ u2
            sel = np.abs(b) < 0.03
            if sel.sum() < 60:
                continue
            lo, hi = float(np.percentile(a[sel], 3)), float(np.percentile(a[sel], 97))
            if hi - lo > 0.045:  # several slices in one mask
                continue
            if lo - foot < 0.0 < hi - foot:  # the camera looks along it: both rims of the top edge show
                e = 0.5 * (lo + hi) if hi - lo < STRIP_ONE else foot
            elif lo - foot >= 0.0:
                e = hi - EDGE_IN
            else:
                e = lo + EDGE_IN
            if abs(e) <= reach:
                found.append((e, lo, hi, float(sc_)))
    if not found:
        return None, {"edge": "no slice seen"}
    best = max(found, key=lambda f: sgn * f[0])
    return best[0], {"edge_mm": round(1000 * best[0], 1), "strip_mm": [round(1000 * best[1], 1), round(1000 * best[2], 1)], "cam_mm": round(1000 * foot, 1),
                     "score": round(best[3], 2), "seen": len(found)}


def edge_offset(ctx, plan, sl: Slice):
    """At the pre-grasp pose: where the end slice really is across its plane (edge_offset_job) -> the (3,) shift for the grasp, or None."""
    from ._make_toast_move import PICK_N

    arm = plan.arm
    yield from ctx.steps(1)
    rgb, cam = ctx.rgb(S.WR[arm]).copy(), ctx.wrist_cam(arm)
    p_mid = np.asarray(plan.p_grasp, dtype=np.float64) - PICK_N * np.asarray(plan.free, dtype=np.float64)
    e, info = yield from ctx.call(edge_offset_job, cam, rgb, S.wrist_self_mask(ctx, arm), float(sl.top), p_mid, sl.n, sl.u, plan.free)
    if e is None:
        ctx.note("edge: no fix", info)
        return None
    ctx.note("edge fix", info)
    return e * np.asarray(sl.n, dtype=np.float64)


def held_slice_job(cam, rgb, robot, p_tcp, n, prompts=BREAD_PROMPTS):
    """How a slice sits in the hand that holds it up face-on to the head camera: its SAM 3 mask, laid out on the plane it lies in
    (the hand's middle plane: through the TCP, normal = the closing axis n, upright), and the smallest rectangle around that.
    The fingers hide a little of its top; the rectangle's lean and its place across are not changed by that.
    -> dict(up (3,) unit: the slice's own 'up' in the world, centre (3,): from the TCP to the rectangle's middle, wide, tall, score) or None."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.12, 150)
    n = np.asarray(n, dtype=np.float64)
    n = np.array([n[0], n[1], 0.0]) / max(math.hypot(n[0], n[1]), 1e-9)
    h = np.cross(np.array([0.0, 0.0, 1.0]), n)
    o = np.asarray(cam.pos, dtype=np.float64)
    p_tcp = np.asarray(p_tcp, dtype=np.float64)
    best = None
    for text in prompts:
        sc, ms = res[text]
        for sc_, m in zip(sc, ms):
            if robot is not None:
                m = m & ~robot
            if m.sum() < 150:
                continue
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float64)
            rays = np.asarray(cam.rays(c[:, 0] + 0.5, c[:, 1] + 0.5), dtype=np.float64)
            den = rays @ n
            ok = np.abs(den) > 1e-6
            t = ((p_tcp - o) @ n) / np.where(ok, den, 1.0)
            ok &= t > 0
            if ok.sum() < 20:
                continue
            P = o + t[ok, None] * rays[ok]
            a, b = (P - p_tcp) @ h, (P - p_tcp)[:, 2]
            if abs(float(a.mean())) > 0.09 or not (-0.15 < float(b.mean()) < 0.02):  # the held slice hangs below the TCP
                continue
            rect = cv2.minAreaRect((np.stack((a, b), 1) * 1000.0).astype(np.float32))
            box = cv2.boxPoints(rect) / 1000.0
            e1, e2 = box[1] - box[0], box[2] - box[1]
            up2, w2 = (e1, e2) if abs(e1[1]) / max(np.linalg.norm(e1), 1e-9) > abs(e2[1]) / max(np.linalg.norm(e2), 1e-9) else (e2, e1)
            tall, wide = float(np.linalg.norm(up2)), float(np.linalg.norm(w2))
            if not (0.05 < wide < 0.18 and 0.04 < tall < 0.18):
                continue
            up2 = up2 / tall * (1.0 if up2[1] > 0 else -1.0)
            ctr = box.mean(0)
            # the lower edge is the slice's cleanest line (the fingers hide part of its top, and a slice's top is rounded): the
            # outline's lowest quarter, as a line, gives the lean (held-out: the whole outline's rectangle read 3-4 deg off)
            Q = np.stack((a, b), 1)
            along = (Q - ctr) @ up2
            low = Q[along < np.percentile(along, 25)]
            if len(low) >= 12:
                c0, d0, _ = DV.line2d(low)
                d0 = d0 / max(np.linalg.norm(d0), 1e-9)
                cand = np.array([-d0[1], d0[0]])
                cand = cand if float(cand @ up2) > 0 else -cand
                if float(cand @ up2) > math.cos(math.radians(12.0)):  # the same edge the rectangle found, only measured better
                    w_axis = np.array([cand[1], -cand[0]])
                    side = (Q - ctr) @ w_axis
                    ctr = ctr + 0.5 * (float(side.max()) + float(side.min())) * w_axis
                    wide = float(side.max() - side.min())
                    up2 = cand
            val = float(sc_) - 2.0 * abs(float(a.mean()))
            if best is None or val > best[0]:
                best = (val, up2, ctr, wide, tall, float(sc_))
    if best is None:
        return None
    _, up2, ctr, wide, tall, sc_ = best
    return {"up": up2[0] * h + up2[1] * np.array([0.0, 0.0, 1.0]), "centre": ctr[0] * h + ctr[1] * np.array([0.0, 0.0, 1.0]), "wide": wide, "tall": tall,
            "score": sc_, "lean_deg": round(math.degrees(math.atan2(up2[0], up2[1])), 1)}


def held_slice(ctx, arm):
    """The slice in `arm`'s hand as the head camera sees it now (held_slice_job) -> its measurement, or None."""
    yield from ctx.steps(3)
    rgb = ctx.rgb("cam_head").copy()
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p, R = p.cpu().numpy().astype(np.float64), R.cpu().numpy().astype(np.float64)
    # no self-mask here: the slice's own mask is wanted whole, and the robot's rough outline covers most of a slice in its fingers
    # (held-out: with the outline cut away the slice was 'not seen' 9 times of 14, without it 4 of 4 and right)
    got = yield from ctx.call(held_slice_job, ctx.head, rgb, None, p, R[:, 1])
    if got is not None:
        uz = abs(float(got["up"][2]))
        top = float(got["centre"][2]) + 0.5 * (got["tall"] * uz + got["wide"] * math.sqrt(max(0.0, 1.0 - uz*uz)))
        if top < -calib.TIP:  # [src:calib] Even the top of this outline is below the very tips.
            ctx.note("held outline below fingers", round(top, 4))
            got = None
    if got is not None and (abs(float(got["centre"] @ np.cross(np.array([0.0, 0.0, 1.0]), hor(R[:, 1])))) > 0.06 or not (0.08 < got["wide"] < 0.15)
                            or abs(got["lean_deg"]) > 50.0):
        ctx.note("held slice: not a slice in this hand", got["lean_deg"], np.round(1000 * got["centre"]).tolist(), round(got["wide"], 3))
        got = None
    if got is None:
        ctx.note("held slice: not seen")
        return None
    ctx.note("held slice", got["lean_deg"], np.round(1000 * got["centre"]).tolist(), round(got["wide"], 3), round(got["tall"], 3), round(got["score"], 2))
    return got


def level_outline(cam, rgb, tcp, normal, toward):
    """Fit a segmented slice in the taker's measured pinch plane, with its gripped edge up."""
    normal = normal / np.linalg.norm(normal)
    along = toward - (toward @ normal) * normal
    along = along / max(np.linalg.norm(along), 1e-9)
    across = np.cross(normal, along)
    best = None
    # [src:hand-set] Reuse the held-slice segmentation confidence and pixel support.
    masks = SG.segmenter().many(rgb, list(BREAD_PROMPTS), 0.12, 150)
    for prompt in BREAD_PROMPTS:
        scores, instances = masks[prompt]
        for score, mask in zip(scores, instances):
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            pixels = max(contours, key=cv2.contourArea)[:, 0]
            rays = np.asarray(cam.rays(pixels[:, 0] + 0.5, pixels[:, 1] + 0.5))
            den = rays @ normal
            if np.min(np.abs(den)) < 1e-6:
                continue
            dist = (np.asarray(tcp - cam.pos) @ normal) / den
            if np.min(dist) <= 0:
                continue
            offset = np.asarray(cam.pos) + dist[:, None] * rays - tcp
            points = np.stack((offset @ along, offset @ across), axis=1).astype(np.float32)
            box = cv2.boxPoints(cv2.minAreaRect(points))
            centre = box.mean(axis=0)
            if centre[0] >= 0:  # [src:common-sense] The bread extends back towards the giving hand.
                continue
            if cv2.pointPolygonTest(box, (0.0, 0.0), True) < -calib.TIP:
                continue  # [src:calib] A mask farther from the TCP than a pad extends cannot be in this grip.
            edges = [box[1] - box[0], box[2] - box[1]]
            sizes = np.array([np.linalg.norm(edge) for edge in edges])
            if sizes.min() <= 2 * calib.TIP:
                continue  # [src:calib] A sliver narrower than the two pads is not a resolved outline.
            axes = [edge / size for edge, size in zip(edges, sizes)]
            j = int(np.argmax([abs(axis @ centre) for axis in axes]))
            up = axes[j] if axes[j] @ centre <= 0 else -axes[j]
            seen = dict(up=up[0]*along + up[1]*across, centre=centre[0]*along + centre[1]*across,
                        tall=float(sizes[j]), wide=float(sizes[1-j]))
            if best is None or score > best[0]:
                best = float(score), seen
    return best[1] if best else None


def transferred_slice(ctx, arm, toward):
    """Measure the held slice after the giver backs away, without turning the loaded wrist."""
    tcp, rot = ctx.arms.fk(arm, ctx.q[arm])
    rot = rot.cpu().numpy().astype(np.float64)
    seen = yield from ctx.call(level_outline, ctx.head, ctx.rgb("cam_head").copy(),
                               tcp.cpu().numpy().astype(np.float64), rot[:, 1], toward)
    prior = ctx.mem.pop("mt_giver_outline%d" % arm, None)
    if seen is not None and prior is not None:
        # [src:measured] A rigid edge cannot exceed the earlier measured rectangle's diagonal.
        # [src:calib] Allow a fingertip of edge uncertainty at either end before rejecting the estimate.
        diagonal = math.hypot(prior["wide"], prior["tall"])
        if max(seen["wide"], seen["tall"]) > diagonal + 2 * calib.TIP:
            ctx.note("transfer outline exceeds earlier diagonal", round(max(seen["wide"], seen["tall"]), 3), round(diagonal, 3))
            seen = dict(prior, centre=rot @ prior["centre"], up=rot @ prior["up"])
    if seen is not None:
        ctx.note("transfer outline", round(seen["wide"], 3), round(seen["tall"], 3))
        return seen, rot
    return None


def slots_seen_job(cam, rgb, slots, prompts, robot):
    """How much of a slice the head camera sees in each slot: SAM 3 masks of slices (the robot's own arms left out), and for each slot
    the image region of its opening and of the space a slice standing in it takes over the rim (up to 6 cm: [src:hand-set]). -> [the
    largest number of slice pixels in that region, per slot; None where the robot hides most of the region]."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.3, 50)
    masks = [m & ~robot for text in prompts for s_, m in zip(*res[text]) if s_ >= 0.3]
    out = []
    for q in slots:
        a = np.array([-q.d[1], q.d[0], 0.0])
        corners = np.array([q.c + sa * q.half * q.d + sb * 0.5 * q.wide * a + np.array([0.0, 0.0, dz]) for sa in (-1.0, 1.0) for sb in (-1.0, 1.0) for dz in (0.0, 0.06)])
        u, v, d = cam.project(corners)
        region = np.zeros(rgb.shape[:2], np.uint8)
        hull = cv2.convexHull(np.stack((u, v), 1).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(region, hull, 1)
        region = _dil(region.astype(bool), 3)
        if region.sum() == 0 or float((region & robot).sum()) > 0.5 * float(region.sum()):
            out.append(None)
            continue
        out.append(max((int((m & region).sum()) for m in masks), default=0))
    return out


def slots_seen(ctx, slots):
    """The head camera's look at the toaster's slots (slots_seen_job) from where the arms are now."""
    from ..cameras import robot_mask

    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    px = yield from ctx.call(slots_seen_job, ctx.head, rgb, list(slots), BREAD_PROMPTS, rm)
    return px


TOP_LOOK_OFFS = ((0.0, 0.0), (0.0, -0.02), (0.02, 0.0), (-0.02, 0.0), (0.0, -0.04))


def bread_row(ctx, avoid_mask=None):
    """The row of standing slices as the head camera sees it now, without moving a hand (find_slices' first part, for the opening of
    make_toast where the other hand looks at the toaster meanwhile): masks mostly on avoid_mask (the first toaster candidate's) left
    out. Needs S.scene's monocular depth of the same head image (toaster_cands). -> (middle (2,), direction (2,), the tops' height
    guess) or None."""
    # [src:hand-set] Wide head-view proposal threshold .07; retain 60–20000 pixel components.
    founds = yield from S.see(ctx, BREAD_PROMPTS, threshold=0.07, min_area=60, max_area=20000)
    if avoid_mask is not None:
        # [src:hand-set] Suppress bread proposals overlapping the housing after a 25 px expansion.
        tmask = _dil(avoid_mask, 25)
        founds = [f for f in founds if (f.mask & tmask).sum() < 0.3 * f.mask.sum()]
    if not founds:
        return None
    # [src:hand-set] Initial projection plane .08 m over the calibrated table until the rack top is measured.
    xy = np.array([np.nanmean(ctx.head.mask_points_on_plane(f.mask, TZ + 0.08), 0)[:2] for f in founds])
    ok = np.isfinite(xy).all(1)
    founds, xy = [f for f, k in zip(founds, ok) if k], xy[ok]
    if not len(xy):
        return None
    D = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    # [src:hand-set] Neighbouring proposals within .07 m form a row cluster.
    group = D < 0.07
    best = max(range(len(xy)), key=lambda k: (int(group[k].sum()), float(founds[k].score)))
    # [src:hand-set] Singletons need score .3; two nearby proposals can corroborate weaker masks.
    if int(group[best].sum()) < 2 and float(founds[best].score) < 0.3:
        return None
    keep = np.linalg.norm(xy - xy[group[best]].mean(0), axis=1) < ROW_R
    founds, xy = [f for f, k in zip(founds, keep) if k], xy[keep]
    if len(xy) >= 2:
        c0, d, _ = DV.line2d(xy)
    else:
        c0, d = xy[0], np.array([1.0, 0.0])
    if d[0] < 0:
        d = -d
    _, h_mono = S.coarse_of(ctx, founds[0].mask)
    return np.asarray(c0, dtype=np.float64), np.asarray(d, dtype=np.float64), TZ + (h_mono if h_mono else Z_LOOK)

def find_slices(ctx, toaster: Toaster, slot=None, arm_pref=1, exclude_arm=None, available_arm=None):
    """The slices still standing in the rack (not those in the toaster). From the head: where the row of slices is and which way it
    runs. Then a close look from straight above the row with the wrist camera of the hand that can take a slice (and, if possible,
    put it into the slot); the height of the slices' tops by touch, once (touch_top: remembered); each slice's top edge on that plane.
    Which end slice: the end taken from before (its neighbour is gone, so there is room for the fingers); else the hand's own side,
    unless a take failed there before (ctx.mem["mt_bad_free"]: the fingers must go between the end slice and its neighbour, and at
    one end of a row they can stand too close for that). -> [(Slice, arm, free normal)]; [] if none."""
    from ._make_toast_move import plan_pick, plan_place

    if available_arm is None:
        yield from S.observe_pose(ctx)
    # a low threshold: in the far head image standing slices are thin strips, and SAM 3 is often unsure of them (held-out: all
    # four at 0.08-0.12 in one layout). What makes them the row is that several stand side by side, a few cm apart.
    founds = yield from S.see(ctx, BREAD_PROMPTS, threshold=0.07, min_area=60, max_area=20000)
    tmask = _dil(toaster.head_mask, 25)
    founds = [f for f in founds if (f.mask & tmask).sum() < 0.3 * f.mask.sum()]
    if not founds:
        return []
    # coarse places from the head on a plane ~8 cm over the table (where slices standing in a rack are, roughly: only to aim the looks)
    xy = np.array([np.nanmean(ctx.head.mask_points_on_plane(f.mask, TZ + 0.08), 0)[:2] for f in founds])
    ok = np.isfinite(xy).all(1)
    founds, xy = [f for f, k in zip(founds, ok) if k], xy[ok]
    if not len(xy):
        return []
    # places where a close look from above found no standing slice: not the row (random scenes: the head's "bread" masks there were
    # other things on the table, a stack of wooden boards, a board-game box, and being the largest group they were picked again and
    # again until the time ran out; development seed 300, wrist images). Every place has failed once: start again.
    bad_rows = [np.asarray(b, dtype=np.float64) for b in ctx.mem.get("mt_bad_rows", [])]
    if bad_rows:
        far = np.array([min(float(np.linalg.norm(p - b)) for b in bad_rows) > ROW_R for p in xy])
        if far.any():
            founds, xy = [f for f, k in zip(founds, far) if k], xy[far]
        else:
            ctx.mem["mt_bad_rows"] = []
    D = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    group = D < 0.07
    best = max(range(len(xy)), key=lambda k: (int(group[k].sum()), float(founds[k].score)))
    if int(group[best].sum()) < 2 and float(founds[best].score) < 0.3:  # one unsure mask on its own: not the row
        ctx.note("bread: nothing sure", round(float(founds[best].score), 2))
        return []
    keep = np.linalg.norm(xy - xy[group[best]].mean(0), axis=1) < ROW_R
    founds, xy = [f for f, k in zip(founds, keep) if k], xy[keep]
    if len(xy) >= 2:
        c0, d, _ = DV.line2d(xy)
    else:
        c0, d = xy[0], np.array([1.0, 0.0])
    if d[0] < 0:
        d = -d
    ctx.mem["mt_row"] = (np.asarray(c0, dtype=np.float64).copy(), np.asarray(d, dtype=np.float64).copy())  # (the second hand's take)
    d3 = np.array([d[0], d[1], 0.0])
    key = (xy - c0) @ d
    z_top = ctx.mem.get("mt_slice_top")
    if z_top is None:
        yield from S.scene(ctx)
        _, h_mono = S.coarse_of(ctx, founds[0].mask)
        z_guess = TZ + (h_mono if h_mono else Z_LOOK)
    else:
        z_guess = z_top
    free_before = ctx.mem.get("mt_slice_free")
    fixed = None if free_before is None else (1.0 if float(np.asarray(free_before)[:2] @ d) > 0 else -1.0)
    bad = [1.0 if float(np.asarray(b)[:2] @ d) > 0 else -1.0 for b in ctx.mem.get("mt_bad_free", [])]
    if len(set(bad)) > 1:  # both ends failed once: start again
        bad = []
        ctx.mem["mt_bad_free"] = []
    # which hand: the first that can both take an end slice and put it into the slot (coarse places; checked again with the measured slice)
    choice, can_take = None, None
    for arm in ((1, 0) if arm_pref == 1 else (0, 1)):
        if arm == exclude_arm:
            continue
        ends = (fixed,) if fixed is not None else ((1.0, -1.0) if arm == 1 else (-1.0, 1.0))
        ends = tuple(e for e in ends if e not in bad) + tuple(e for e in ends if e in bad)
        for e in ends:
            k = int(np.argmax(key)) if e > 0 else int(np.argmin(key))
            rough = Slice(c=np.array([xy[k][0], xy[k][1], z_guess - 0.05]), n=d3, u=np.array([-d[1], d[0], 0.0]), top=z_guess, width=0.1)
            pp = yield from ctx.call(plan_pick, ctx.arms, arm, rough, ctx.q[arm], e * d3, pool="cpu")
            if pp is None:
                ctx.note("coarse: no pick plan", arm, e)
                continue
            if can_take is None:
                can_take = (arm, e)
            if slot is not None:
                pl = yield from ctx.call(plan_place, ctx.arms, arm, slot, pp.hang, 0.12, pp.q_pre, pool="cpu")
                if pl is None:
                    ctx.note("coarse: no place plan", arm, e)
                    continue
            choice = (arm, e)
            break
        if choice is not None:
            break
    mode = "direct"
    if choice is None:
        if can_take is None:
            ctx.note("no hand can take a slice")
            return []
        ctx.note("no single hand can take a slice and put it into the slot: hand it over", can_take[0])
        choice, mode = can_take, "handover"
    arm, e = choice
    if available_arm is not None and (available_arm != arm or z_top is None):
        ctx.note("parallel rack selection", available_arm, arm, mode, z_top is not None)
        return []
    # the close look from straight above the row
    pre = ctx.mem.pop("mt_pre_look", None)  # the close look the other hand took at the start (make_toast.opening)
    if pre is not None and float(np.linalg.norm(np.asarray(pre["c0"]) - c0)) < PRE_SAME:
        ctx.note("bread: the opening's close look", round(float(np.linalg.norm(np.asarray(pre["c0"]) - c0)), 3))
        rgb_t, cam_t, sm_t = pre["rgb"], pre["cam"], pre["sm"]
    elif available_arm is not None:
        return []
    else:
        got = yield from _top_look(ctx, arm, c0, z_guess)
        if got is None:
            return []
        rgb_t, cam_t, sm_t = got
    strips = yield from ctx.call(slices_job, cam_t, rgb_t, z_guess, c0, 0.12, BREAD_PROMPTS, sm_t)
    if not strips:
        ctx.note("bread: no slices in the close top look", np.round(c0, 3).tolist())
        ctx.mem.setdefault("mt_bad_rows", []).append([float(c0[0]), float(c0[1])])
        return []
    return (yield from _from_strips(ctx, toaster, slot, arm, e, mode, strips, cam_t, rgb_t, sm_t, c0, d, d3, z_top, z_guess, fixed, bad))


def _top_look(ctx, arm, c0, z_guess):
    """The close look from straight above the row (either hand's camera). -> (rgb, cam, self mask) or None."""
    plan, look_arm = None, arm
    for look_arm in (arm, 1 - arm):  # either hand's camera will do for the look (held-out: the taking hand could not get over
        # the row's middle once the row had lost its nearest slice)
        plan = yield from ctx.call(ctx.rig.plan_top_look, look_arm, np.array([c0[0], c0[1], z_guess]), ctx.q[look_arm], (0.18, 0.21, 0.15, 0.24, 0.13),
                                   TOP_LOOK_OFFS, pool="cpu")
        if plan is not None:
            break
    if plan is None:
        ctx.note("bread: no top look")
        return None
    rgb_t, cam_t = yield from _look(ctx, look_arm, plan, "look_bread_top")
    sm_t = S.wrist_self_mask(ctx, look_arm)
    if look_arm != arm:
        yield from S.retreat(ctx, look_arm)
    return rgb_t, cam_t, sm_t


def stereo_row(cam_a, strips_a, cam_b, strips_b, c0, d, z_guess):
    """Triangulate corresponding top edges before touching the rack. Both views are
    above the row. Match by order only when they resolve the same number of strips."""
    if len(strips_a) != len(strips_b) or len(strips_a) < 2:
        return None
    # [src:hand-set] A short baseline or nearly parallel rays do not resolve height.
    if np.linalg.norm(cam_a.pos[:2] - cam_b.pos[:2]) < .035:
        return None
    def order(strips):
        return sorted(strips, key=lambda st: float((st["top"] - c0) @ d))
    points = []
    for a, b in zip(order(strips_a), order(strips_b)):
        # [src:common-sense] Top edges seen in both looks should point alike.
        if abs(float(a["u"] @ b["u"])) < math.cos(math.radians(15)):
            continue
        pixels = []
        for cam, edge in ((cam_a, a), (cam_b, b)):
            u, v, depth = cam.project(np.r_[edge["top"], z_guess])
            pixels.append((u, v))
        rays = [cam.rays(*uv) for cam, uv in zip((cam_a, cam_b), pixels)]
        if np.linalg.norm(np.cross(*rays)) < .15:  # [src:hand-set] minimum useful parallax
            continue
        point, rms = triangulate([cam_a, cam_b], pixels)
        # [src:calib] Use the projected image scale and pad contact length to reject
        # mismatched edges, allowing several pixels for an imperfect silhouette.
        scale = max(np.linalg.norm(point-c.pos)/c.K[0] for c in (cam_a, cam_b))
        if rms > 5 * scale or abs(point[2] - z_guess) > PRE_BACK_HEIGHT or point[2] <= TZ:
            continue
        points.append(point)
    if len(points) < 2:
        return None
    heights = np.array([p[2] for p in points])
    middle = float(np.median(heights))
    # [src:calib] Two agreeing top edges within half a finger pad's contact length.
    good = np.abs(heights-middle) < .5 * calib.PAD_H
    # [src:hand-set] At least two and at least half of the measured strips must corroborate height.
    if good.sum() < max(2, (len(strips_a)+1)//2):
        return None
    return float(np.median(heights[good])), np.asarray(points)[good]


PRE_BACK_HEIGHT = .07  # [src:hand-set] coarse height search range of the initial overhead look


def row_height_from_views(ctx, arm, c0, d, z_guess, cam, strips):
    if len(strips) < 2:
        return None
    # [src:hand-set] Translate the camera 65 mm along the row to give the top edges
    # parallax perpendicular to their length. Try the same-side view first.
    side = 1.0 if float((cam.pos[:2]-c0) @ d) >= 0 else -1.0
    # [src:hand-set] Shift by .065 m for parallax; reuse wrist height or try .18/.21 m.
    offsets = [tuple(cam.pos[:2] - c0 + s * .065 * d) for s in (side, -side)]
    plan = yield from ctx.call(ctx.rig.plan_top_look, arm, np.r_[c0, z_guess], ctx.q[arm],
                               (float(cam.pos[2]-z_guess), .18, .21), offsets, pool="cpu")
    if plan is None:
        return None
    rgb_b, cam_b = yield from _look(ctx, arm, plan, "bread height second view")
    # [src:hand-set] The second image uses the same .12 m rack search radius as the first.
    seen = yield from ctx.call(slices_job, cam_b, rgb_b, z_guess, c0, .12, BREAD_PROMPTS, S.wrist_self_mask(ctx, arm))
    measurement = stereo_row(cam, strips, cam_b, seen, c0, d, z_guess)
    if measurement is None:
        ctx.note("bread height from two views", None, len(strips), len(seen))
        return None
    height, points = measurement
    ctx.mem["mt_measured_edges"] = points
    ctx.note("bread height from two views", height, len(strips), len(seen), np.round(points,4).tolist())
    return height


def _from_strips(ctx, toaster, slot, arm, e, mode, strips, cam_t, rgb_t, sm_t, c0, d, d3, z_top, z_guess, fixed, bad):
    """find_slices from the close look's strips on: the tops' height by touch (once), then which end slice."""
    from ._make_toast_move import plan_pick, plan_place, touch_top

    if z_top is None:
        st = min(strips, key=lambda q: float(np.linalg.norm(np.asarray(q["top"]) - c0)))
        zt = yield from row_height_from_views(ctx, arm, c0, d, z_guess, cam_t, strips)
        if zt is None:
            zt = yield from touch_top(ctx, arm, st["top"], st["n"], st["u"], z_guess)
        if zt is None:  # this hand cannot come down on it: the other one (this one out of its way first; held-out: the other
            # hand came down on the looking hand's camera and took that for the slice)
            yield from S.retreat(ctx, arm)
            zt = yield from touch_top(ctx, 1 - arm, st["top"], st["n"], st["u"], z_guess)
            yield from S.retreat(ctx, 1 - arm)
        # the monocular guess runs low by a few cm on thin standing things, never high by much: a touch far above it met something else
        if zt is not None and z_guess - 0.03 < zt < z_guess + 0.07 and TZ + 0.04 < zt < TZ + 0.30:
            z_top = float(zt)
            ctx.mem["mt_slice_top"] = z_top
            ctx.note("slice tops measured", round(z_top, 4), "guess was", round(z_guess, 4))
            strips = yield from ctx.call(slices_job, cam_t, rgb_t, z_top, c0, 0.12, BREAD_PROMPTS, sm_t)
            if not strips:
                return []
        else:
            ctx.note("bread: no top height by touch; the guess", round(z_guess, 4))
            z_top = z_guess
    pos = np.array([float((np.asarray(q["top"]) - c0) @ d) for q in strips])
    order = np.argsort(pos)
    ctx.note("strips (mm along the row)", [round(1000 * float(v), 1) for v in pos[order]])

    measured = ctx.mem.pop("mt_measured_edges", None)

    def end_slice(e):
        """The end slice at the row's end e (+1 / -1) as measured -> (strip, Slice, unit normal to its free side)."""
        st = strips[int(order[-1] if e > 0 else order[0])]
        free = e * d3
        width = float(np.clip(st["width"], *W_SANE))
        # how tall, until the head camera sees the held slice (before a handover, MV.hand_over; at the slot, carry_and_insert):
        # [src:common-sense] a slice of bread is about as tall as wide (its top edge as measured here is a little shorter than the
        # slice: rounded corners)
        height = width
        c = np.array([st["top"][0], st["top"][1], z_top - 0.5 * height])
        sl = Slice(c=c, n=np.asarray(st["n"], dtype=np.float64), u=np.asarray(st["u"], dtype=np.float64), top=z_top, width=width,
                   info={"strip_mm": st["strip_mm"], "n_strips": len(strips), "mode": mode, "end": e})
        if measured is not None:
            dist = np.linalg.norm(measured[:, :2] - sl.c[:2], axis=1)
            idx = int(dist.argmin())
            # [src:calib] Accept an individual stereo top within half a finger pad
            # of this edge only when the closest measured slice is unambiguous.
            if dist[idx] < .5 * calib.PAD_H and np.count_nonzero(dist <= 2*dist[idx]) == 1:
                sl.top = float(measured[idx,2])
                sl.c = np.r_[measured[idx,:2], sl.top - .5 * sl.width]
        return st, sl, (sl.n if float(sl.n @ free) > 0 else -sl.n)

    if END_BY_FINGER and fixed is None and len(strips) >= 2 and -e not in bad:
        # Which end: the one where the taking hand's closing axis will point AWAY from the slice's free side. The hand stands a
        # little off the slice towards the free side, and the finger on the closing-axis side (the one whose joint the gripper
        # reading reports) must meet the slice first: the other finger first shoves the slice across and the fingers end
        # one-sided (takes restarted in simulation: closing axis away from the free side 55 of 60 held; as planned before 37 of
        # 47, those of them with the closing axis towards the free side about 6 of 14). Judged on the take as it will be planned
        # for the measured slice; the other end only if this hand can take from it (and put it into the slot, when it is to do
        # that itself) and no take failed there before.
        def towards_free(e_):
            _, sl_, nf_ = end_slice(e_)
            pl_ = yield from ctx.call(plan_pick, ctx.arms, arm, sl_, ctx.q[arm], nf_, pool="cpu")
            if pl_ is None:
                return None, None
            return float(pl_.R.cpu().numpy()[:, 1] @ nf_), pl_

        y_e, _ = yield from towards_free(e)
        if y_e is None or y_e > 0:
            y_o, pl_o = yield from towards_free(-e)
            ok_o = y_o is not None and y_o < 0
            if ok_o and mode == "direct" and slot is not None:
                ok_o = (yield from ctx.call(plan_place, ctx.arms, arm, slot, pl_o.hang, 0.12, pl_o.q_pre, pool="cpu")) is not None
            ctx.note("end by finger order", arm, e, None if y_e is None else round(y_e, 2), "other", None if y_o is None else round(y_o, 2), "->", -e if ok_o else e)
            if ok_o:
                e = -e
    if fixed is not None and len(strips) >= 2 and -e not in bad and STRIP_LEAN_MM is not None:
        # The end taken from before: once its outer slice is gone, the next one often leans back onto its neighbour (seen from
        # above it shows only its top edge: a narrow strip), and such a slice is hard to take; the row's other end, if its
        # slice shows a wide strip (it leans outward), is taken instead when this hand can take it (and put it in, when it is
        # to do that itself).
        w_e, w_o = (float(end_slice(x)[0]["strip_mm"]) for x in (e, -e))
        if w_e < STRIP_LEAN_MM <= w_o:
            _, sl_o, nf_o = end_slice(-e)
            pl_o = yield from ctx.call(plan_pick, ctx.arms, arm, sl_o, ctx.q[arm], nf_o, axis_pref=-1, pool="cpu")
            ok_o = pl_o is not None
            if ok_o and mode == "direct" and slot is not None:
                ok_o = (yield from ctx.call(plan_place, ctx.arms, arm, slot, pl_o.hang, 0.12, pl_o.q_pre, pool="cpu")) is not None
            ctx.note("end by lean", arm, e, "strips mm", w_e, w_o, "->", -e if ok_o else e)
            if ok_o:
                e = -e
    st, sl, nf = end_slice(e)
    c, width = sl.c, sl.width
    ctx.note("slice", arm, np.round(c, 4).tolist(), round(sl.top, 4), round(width, 3), st["strip_mm"], len(strips), "end", e,
             "u_deg", round(math.degrees(math.atan2(sl.u[1], sl.u[0])), 1))
    return [(sl, arm, nf)]
