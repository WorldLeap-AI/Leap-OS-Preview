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
from . import _make_toast_top as TP
from ._make_toast_move import Lever, Slice, Slot, hor

TZ = calib.TABLE_Z
# The toaster by words: the instruction's "toaster" (SAM 3 finds a plain box-shaped one under "box" / "device" only) and generic
# box / appliance words. Which candidate is the toaster is decided by looking at it from above (measure_toaster): the long openings.
TOASTER_PROMPTS = TP.BOX_PROMPTS
BREAD_PROMPTS = ("slice of bread", "bread slice", "bread", "toast")
SLICE_THICK = 0.005  # a slice of bread is about half a centimetre thick (only used to go from its top edge's outer side to its middle)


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
        if a_lo < side < a_hi and a_hi - a_lo < 3.0 * SLICE_THICK:  # right under the camera: the strip is the top edge itself
            mid = 0.5 * (a_lo + a_hi)
        else:  # the strip's side away from under the camera is the top edge's far rim (held-out: taking the strip's middle for
            # a slice 1-2 cm off the camera's foot point put it 4-5 mm too near)
            mid = a_lo + 0.5 * SLICE_THICK if side > 0.5 * (a_lo + a_hi) else a_hi - 0.5 * SLICE_THICK
        top = c0 + 0.5 * (lo + hi) * d + mid * nrm
        out.append(dict(top=top, u=np.array([d[0], d[1], 0.0]), n=np.array([nrm[0], nrm[1], 0.0]), width=hi - lo, score=s, prompt=text,
                        strip_mm=round(1000 * (np.percentile(ac, 96) - np.percentile(ac, 4)), 1), px=int(m.sum())))
    return out


# ---------------------------------------------------------------------- skills


def _look(ctx, arm, plan, what):
    from ..motion import JointMove, safe_joint_move

    ms = {arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.015, cap=45, what=what)}
    o = 1 - arm
    if float((ctx.q[o] - ctx.shell.q_wide[o]).abs().max()) > 0.05:
        ms[o] = JointMove(ctx.shell.q_wide[o], float(ctx.tg[o]), v=0.13, tol=0.03, cap=60, what="park")
    yield from ctx.run(ms, what)
    yield from ctx.steps(2)
    return ctx.rgb(S.WR[arm]).copy(), ctx.wrist_cam(arm)


def _dump(ctx, rgb, cam, kind, arm):
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": kind, "arm": arm, "extra": {"self_mask": S.wrist_self_mask(ctx, arm)}})


TOP_OFFS = ((0.0, 0.0), (0.0, -0.03), (0.03, 0.0), (-0.03, 0.0))
MIN_TOP = 0.07  # a toaster's top is at least this far over the table (it holds a slice of bread standing)


def measure_toaster(ctx, found, xy, h):
    """Look at a candidate from straight above with the wrist camera of the hand on its side: the outline of its top and the openings
    in it; a second look from 10 cm aside gives the height of the plane the openings lie in (TP.rim_sweep). It is the toaster if it
    has two slots (or one wide opening: a divider) in a top well over the table. Then two close looks at its end for the lever.
    -> Toaster or None (not a toaster, or it could not be looked at)."""
    z0 = TZ + (min(0.24, max(h, 0.06) + 0.03) if h else 0.14)  # the monocular height runs low on tall things
    tgt = np.array([xy[0], xy[1], z0])
    plan, arm = None, None
    for arm in ((1, 0) if xy[0] > 0 else (0, 1)):
        plan = yield from ctx.call(ctx.rig.plan_top_look, arm, tgt, ctx.q[arm], (0.28, 0.32, 0.24, 0.36), TOP_OFFS, pool="cpu")
        if plan is not None:
            break
    if plan is None:
        ctx.note("toaster: no top look", np.round(xy, 3).tolist())
        return None
    rgb_a, cam_a = yield from _look(ctx, arm, plan, "look_top")
    _dump(ctx, rgb_a, cam_a, "toaster_top", arm)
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
        _dump(ctx, rgb_b, cam_b, "toaster_top_side", arm)
        top_b = yield from ctx.call(TP.top_masks_job, cam_b, rgb_b, S.wrist_self_mask(ctx, arm), xy, z0)
        if top_b["opens"]:
            z, iou, iou0 = yield from ctx.call(TP.rim_sweep, [(cam_a, [o[1] for o in top["opens"][:6]]), (cam_b, [o[1] for o in top_b["opens"][:6]])],
                                               z0, 0.09, 0.003, pool="cpu")
            if iou < 0.35:  # the two looks do not show the same openings: no height from them
                ctx.note("toaster: the two top looks disagree", round(iou, 2))
                z, iou = z0, None
    sl, box, info = TP.slots_on_plane(cam_a, top, z)
    info.update(top["info"], z=round(z, 4), z0=round(z0, 4), iou=None if iou is None else round(iou, 2))
    if len(sl) < 2 or z - TZ < MIN_TOP:
        ctx.note("toaster: not this one", info)
        return None
    slots = [Slot(c=np.asarray(q["c"], dtype=np.float64), d=hor(q["d"]), half=float(q["half"]), wide=float(q["wide"])) for q in sl[:2]]
    ctx.note("slots", round(z, 4), info, [(np.round(q.c, 4).tolist(), round(math.degrees(math.atan2(q.d[1], q.d[0])), 1), round(q.half, 4), round(q.wide, 4)) for q in slots])
    if ctx.shell.hook:
        ctx.shell.hook("toaster", ctx, {"z": z, "slots": [q.c for q in slots], "box": box})
    lever = yield from measure_lever(ctx, arm, box, z)
    return Toaster(found=found, top=z, slots=slots, lever=lever, head_mask=found.mask, box=box, arm=arm, info=info)


def measure_lever(ctx, arm, box, z_top):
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
    views = []
    # the two looks from different sides as well as different heights: a lever's slit runs up and down the end, and two cameras in
    # the plane of the slit cannot tell its knob from a dial further along it (their rays all meet somewhere in that plane)
    for kind, el, azs in (("lever_low", 35.0, (-25.0, -40.0, -10.0, 0.0, 15.0)), ("lever_high", 62.0, (25.0, 40.0, 10.0, 0.0, -15.0))):
        plan = yield from ctx.call(ctx.rig.plan_look, arm, tgt, ctx.q[arm], (0.2, 0.24, 0.17), (el, el + 8.0, el - 8.0),
                                   tuple(az0 + a for a in azs), pool="cpu")
        if plan is None:
            ctx.note("lever: no look", kind)
            continue
        rgb, cam = yield from _look(ctx, arm, plan, "look_" + kind)
        _dump(ctx, rgb, cam, kind, arm)
        region = TP.box_region(cam, box, z_top + 0.01, TZ, rgb.shape[:2])
        v = yield from ctx.call(TP.lever_view_job, cam, rgb, S.wrist_self_mask(ctx, arm), region, TP.LEVER_PROMPTS, float(plan["dist"]))
        views.append((cam, v))
    if not views:
        return None
    cam0, v0 = views[0]
    cam1, v1 = views[1] if len(views) > 1 else (cam0, None)
    P, info = TP.lever_point(cam0, v0, cam1, v1, end, ax, 0.5 * sh, z_top, TZ)
    info["views"] = [v["info"] for _, v in views]
    if P is None:
        ctx.note("lever not found", info)
        return None
    out = np.array([ax[0], ax[1], 0.0])
    ctx.note("lever", np.round(P, 4).tolist(), np.round(out, 3).tolist(), info)
    if ctx.shell.hook:
        ctx.shell.hook("lever", ctx, {"p": P})
    return Lever(p=np.asarray(P, dtype=np.float64), out=out, info=info)


def find_toaster(ctx):
    """The toaster: of the box-like things the head camera shows, the one that turns out to have slots in a top well over the table
    when looked at from above (the instruction's own word and a tall shape decide which is looked at first; a table can hold other
    devices and boxes). -> Toaster (top height, two slots, lever) or None."""
    founds = yield from S.see(ctx, TOASTER_PROMPTS, threshold=0.1, min_area=1500, max_area=60000)
    yield from S.scene(ctx)
    if not founds:
        ctx.note("toaster: nothing box-like")
        return None
    cands = []
    for f in founds[:10]:
        _, h = S.coarse_of(ctx, f.mask)
        P = ctx.head.mask_points_on_plane(f.mask, TZ + 0.5 * (h if h else 0.12))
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
    for val, f, xy, h in cands[:3]:
        t = yield from measure_toaster(ctx, f, xy, h)
        if t is not None:
            return t
    ctx.note("toaster: none of the candidates has slots")
    return None


def edge_offset_job(cam, rgb, self_mask, z_top, p_mid, n, u, free, prompts=BREAD_PROMPTS, thick=SLICE_THICK, reach=0.03):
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
                e = 0.5 * (lo + hi) if hi - lo < 3.0 * thick else foot
            elif lo - foot >= 0.0:
                e = hi - 0.5 * thick
            else:
                e = lo + 0.5 * thick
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
    _dump(ctx, rgb, cam, "pre_grasp", arm)
    p_mid = np.asarray(plan.p_grasp, dtype=np.float64) - PICK_N * np.asarray(plan.free, dtype=np.float64)
    e, info = yield from ctx.call(edge_offset_job, cam, rgb, S.wrist_self_mask(ctx, arm), float(sl.top), p_mid, sl.n, sl.u, plan.free)
    if e is None:
        ctx.note("edge: no fix", info)
        return None
    ctx.note("edge fix", info)
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": p_mid + e * np.asarray(sl.n, dtype=np.float64)})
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
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": ctx.head, "view": None, "kind": "held", "arm": arm})
    # no self-mask here: the slice's own mask is wanted whole, and the robot's rough outline covers most of a slice in its fingers
    # (held-out: with the outline cut away the slice was 'not seen' 9 times of 14, without it 4 of 4 and right)
    got = yield from ctx.call(held_slice_job, ctx.head, rgb, None, p, R[:, 1])
    if got is not None and (abs(float(got["centre"] @ np.cross(np.array([0.0, 0.0, 1.0]), hor(R[:, 1])))) > 0.06 or not (0.08 < got["wide"] < 0.15)
                            or abs(got["lean_deg"]) > 50.0):
        ctx.note("held slice: not a slice in this hand", got["lean_deg"], np.round(1000 * got["centre"]).tolist(), round(got["wide"], 3))
        got = None
    if got is None:
        ctx.note("held slice: not seen")
        return None
    ctx.note("held slice", got["lean_deg"], np.round(1000 * got["centre"]).tolist(), round(got["wide"], 3), round(got["tall"], 3), round(got["score"], 2))
    return got


TOP_LOOK_OFFS = ((0.0, 0.0), (0.0, -0.02), (0.02, 0.0), (-0.02, 0.0), (0.0, -0.04))

def find_slices(ctx, toaster: Toaster, slot=None, arm_pref=1, exclude_arm=None):
    """The slices still standing in the rack (not those in the toaster). From the head: where the row of slices is and which way it
    runs. Then a close look from straight above the row with the wrist camera of the hand that can take a slice (and, if possible,
    put it into the slot); the height of the slices' tops by touch, once (touch_top: remembered); each slice's top edge on that plane.
    Which end slice: the end taken from before (its neighbour is gone, so there is room for the fingers); else the hand's own side,
    unless a take failed there before (ctx.mem["mt_bad_free"]: the fingers must go between the end slice and its neighbour, and at
    one end of a row they can stand too close for that). -> [(Slice, arm, free normal)]; [] if none."""
    from ._make_toast_move import plan_pick, plan_place, touch_top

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
    D = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    group = D < 0.07
    best = max(range(len(xy)), key=lambda k: (int(group[k].sum()), float(founds[k].score)))
    if int(group[best].sum()) < 2 and float(founds[best].score) < 0.3:  # one unsure mask on its own: not the row
        ctx.note("bread: nothing sure", round(float(founds[best].score), 2))
        return []
    keep = np.linalg.norm(xy - xy[group[best]].mean(0), axis=1) < 0.09
    founds, xy = [f for f, k in zip(founds, keep) if k], xy[keep]
    if len(xy) >= 2:
        c0, d, _ = DV.line2d(xy)
    else:
        c0, d = xy[0], np.array([1.0, 0.0])
    if d[0] < 0:
        d = -d
    d3 = np.array([d[0], d[1], 0.0])
    key = (xy - c0) @ d
    z_top = ctx.mem.get("mt_slice_top")
    if z_top is None:
        yield from S.scene(ctx)
        _, h_mono = S.coarse_of(ctx, founds[0].mask)
        z_guess = TZ + (h_mono if h_mono else 0.13)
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
    # the close look from straight above the row
    plan, look_arm = None, arm
    for look_arm in (arm, 1 - arm):  # either hand's camera will do for the look (held-out: the taking hand could not get over
        # the row's middle once the row had lost its nearest slice)
        plan = yield from ctx.call(ctx.rig.plan_top_look, look_arm, np.array([c0[0], c0[1], z_guess]), ctx.q[look_arm], (0.18, 0.21, 0.15, 0.24, 0.13),
                                   TOP_LOOK_OFFS, pool="cpu")
        if plan is not None:
            break
    if plan is None:
        ctx.note("bread: no top look")
        return []
    rgb_t, cam_t = yield from _look(ctx, look_arm, plan, "look_bread_top")
    sm_t = S.wrist_self_mask(ctx, look_arm)
    _dump(ctx, rgb_t, cam_t, "bread_top", look_arm)
    if look_arm != arm:
        yield from S.retreat(ctx, look_arm)
    strips = yield from ctx.call(slices_job, cam_t, rgb_t, z_guess, c0, 0.12, BREAD_PROMPTS, sm_t)
    if not strips:
        ctx.note("bread: no slices in the close top look")
        return []
    if z_top is None:
        st = min(strips, key=lambda q: float(np.linalg.norm(np.asarray(q["top"]) - c0)))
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
            ctx.note("slice tops by touch", round(z_top, 4), "guess was", round(z_guess, 4))
            strips = yield from ctx.call(slices_job, cam_t, rgb_t, z_top, c0, 0.12, BREAD_PROMPTS, sm_t)
            if not strips:
                return []
        else:
            ctx.note("bread: no top height by touch; the guess", round(z_guess, 4))
            z_top = z_guess
    pos = np.array([float((np.asarray(q["top"]) - c0) @ d) for q in strips])
    order = np.argsort(pos)
    ctx.note("strips (mm along the row)", [round(1000 * float(v), 1) for v in pos[order]])
    st = strips[int(order[-1] if e > 0 else order[0])]
    free = e * d3
    width = float(np.clip(st["width"], 0.06, 0.16))
    # how tall: a slice is about as tall as wide; its top corners are rounded, so the top edge measured on the top's plane is
    # shorter than the slice (held-out: ~95 mm of ~117 mm)
    height = float(np.clip(1.25 * width, 0.08, 0.2))
    c = np.array([st["top"][0], st["top"][1], z_top - 0.5 * height])
    sl = Slice(c=c, n=np.asarray(st["n"], dtype=np.float64), u=np.asarray(st["u"], dtype=np.float64), top=z_top, width=width,
               info={"strip_mm": st["strip_mm"], "n_strips": len(strips), "mode": mode, "end": e})
    nf = sl.n if float(sl.n @ free) > 0 else -sl.n
    ctx.note("slice", arm, np.round(c, 4).tolist(), round(z_top, 4), round(width, 3), st["strip_mm"], len(strips), "end", e,
             "u_deg", round(math.degrees(math.atan2(sl.u[1], sl.u[0])), 1))
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": c})
    return [(sl, arm, nf)]
