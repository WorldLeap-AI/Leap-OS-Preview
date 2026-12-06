"""hang_mugs V3R: the free hand watches the hang. While the holding hand turns the cup to the peg, the other hand takes its wrist camera
to a viewpoint on the peg tip; before the slide the watcher measures where the handle is against the peg (and the hand shifts the slide
when the handle is clearly off), after the slide it checks that the handle is on the peg before the fingers open; if it is not, the cup
goes back out beyond the tip and the hand tries again. After the release it checks that the cup stayed.

The measurement is geometric (no learned regressor): the cup's mask (SAM 3, the instruction's noun) in the head image, the watching
wrist image and the holding wrist image taken at the same control step, carved into a small voxel hull around where the plan puts the
handle; the handle's top and its middle across the peg, against the plan / against the peg's axis (from the rack's own perception).

A watcher has generator methods (they move the free arm and run perception through ctx.call):
  shift, info = yield from w.measure(ctx, rl, cs, peg, arm)    hand shift (world, m) before the slide; info None = no measurement
  ok, info = yield from w.confirm(ctx, rl, cs, peg, arm)        the handle is on the peg (release); info None = could not tell (release)
"""

from __future__ import annotations

import math
import os

import cv2
import numpy as np
import torch

from .. import skills as S
from ..motion import JointMove
from . import _hang_mugs_move as HM

RETRIES = int(os.environ.get("RDSK_HANG_RETRIES", "2"))  # slides again after one that did not put the handle on the peg
MAX_SHIFT = 0.025  # the slide's shift from the plan, all tries together, at most this on each axis (m)
MODE = os.environ.get("RDSK_HANG_WATCH", "off")  # off = V2R | capture = look and record, no shift / no check (development) | on


def _view(ctx, arm, tgt, az, el, d, side, q_near):
    ar = math.radians(az) * side
    horiz = np.array([math.sin(ar), -math.cos(ar), 0.0])
    pos = tgt + d * (math.cos(math.radians(el)) * horiz + np.array([0.0, 0.0, math.sin(math.radians(el))]))
    got = ctx.rig.solve_view(arm, pos, tgt, q_near)
    return None if got is None else got[0]


def look_plan(ctx, hold_arm, peg, q_hold_end, min_gap=0.05):
    """The free arm's joints for a wrist view of the peg's tip region (where the handle goes on), from above on the free arm's side; of
    the views the IK reaches, the one that keeps the arms furthest apart (the holding arm at the end of its turn), at least min_gap.
    -> (q (6,), (az, el, d)) or (None, None)."""
    other = 1 - hold_arm
    tip = np.asarray(peg.tip, dtype=np.float64)
    tgt = tip + 0.01 * np.asarray(peg.d, dtype=np.float64)
    side = -1.0 if other == 0 else 1.0
    best = None
    for el in (50.0, 65.0, 35.0, 78.0):
        for az in (30.0, 0.0, 60.0, -20.0, 90.0):
            for dist in (0.32, 0.40):
                q = _view(ctx, other, tgt, az, el, dist, side, ctx.shell.q_wide[other])
                if q is None:
                    continue
                qs = (q_hold_end, q) if hold_arm == 0 else (q, q_hold_end)
                g = float(ctx.arms.gap(qs[0], qs[1]))
                if g >= min_gap and (best is None or g > best[0] + 0.01):
                    best = (g, q, (az, el, dist, round(g, 3)))
        if best is not None and best[0] >= 0.10:
            break
    return (None, None) if best is None else (best[1], best[2])


def peg_axes(d):
    """3x3 with columns: along the peg (out), up square to it, sideways (the peg frame of _hang_mugs_move.peg_frame)."""
    d = np.asarray(d, dtype=np.float64)
    d = d / np.linalg.norm(d)
    up = np.array([0.0, 0.0, 1.0])
    hz = up - (up @ d) * d
    hz /= np.linalg.norm(hz)
    return np.stack((d, hz, np.cross(d, hz)), 1)


def top_slab(P, hdir, slab=0.008):
    """The handle's top: the centroid of the points within `slab` of the outermost along hdir (98th percentile, so a stray voxel does not
    decide it). -> (3,) or None."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 5:
        return None
    h = P @ hdir
    top = np.percentile(h, 98)
    sel = P[h > top - slab]
    return sel.mean(0) if len(sel) else None


def cup_points(C, cs, n_ang=24):
    """Points on the cup the plan believes in (cup frame C: x toward the handle, z up from the base): body cylinder and the handle's
    rectangle in its plane. Only to pick the cup's mask among SAM 3's and to centre the voxel box."""
    a = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    zs = np.linspace(0.0, cs.height, 6)
    body = np.array([[cs.r * np.cos(t), cs.r * np.sin(t), z] for t in a for z in zs])
    xs = np.linspace(cs.r, cs.reach, 5)
    hz = np.linspace(cs.h_lo, cs.h_hi, 5)
    hand = np.array([[x, 0.0, z] for x in xs for z in hz])
    P = np.concatenate([body, hand])
    return P @ C[:3, :3].T + C[:3, 3]


def cup_surface(C, cs, n_ang=72, n_z=14):
    """Dense points on the cup the plan believes in (cup frame C), for silhouette fits: the body cylinder's wall and rim, the base disc's
    edge, and the handle as a thick bar (the rectangle between the body and the handle's reach, BAR thick)."""
    a = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    zs = np.linspace(0.0, cs.height, n_z)
    body = np.array([[cs.r * np.cos(t), cs.r * np.sin(t), z] for t in a for z in zs])
    xs = np.linspace(cs.r, cs.reach, 8)
    hz = np.linspace(cs.h_lo, cs.h_hi, 10)
    ys = np.linspace(-0.5 * HM.BAR, 0.5 * HM.BAR, 3)
    hand = np.array([[x, y, z] for x in xs for y in ys for z in hz if (x > cs.reach - HM.BAR or z < cs.h_lo + HM.BAR or z > cs.h_hi - HM.BAR)])
    P = np.concatenate([body, hand])
    return P @ C[:3, :3].T + C[:3, 3]


def swing_fit(seg, cam, rgb, prompts, P, point, approach, closing, robot, yaw_deg=(-12.0, 12.0, 3.0), pitch_deg=(-40.0, 40.0, 2.5)):
    """How the cup has turned in the pinch, from one close view (the holding hand's own wrist camera): the silhouette of our measured
    cup shape P (as the plan believes it), turned by yaw about the approach axis and pitch about the closing axis through the TCP
    (handover.in_hand_motion), against SAM 3's cup masks (any size: the cup fills a wrist view), the robot's own pixels left out.
    -> (yaw, pitch, iou, iou at (0, 0), info) or (0, 0, None, None, info)."""
    from ..handover import in_hand_motion

    H, W = rgb.shape[:2]
    free = ~robot if robot is not None else np.ones((H, W), bool)
    ker = np.ones((9, 9), np.uint8)

    def raster(yaw, pitch):
        u, v, d = cam.project(in_hand_motion(P, point, approach, closing, yaw, pitch))
        ok = (d > 0.02) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        r = np.zeros((H, W), np.uint8)
        r[v[ok].astype(int), u[ok].astype(int)] = 1
        return cv2.morphologyEx(r, cv2.MORPH_CLOSE, ker).astype(bool) & free

    ys = np.radians(np.arange(yaw_deg[0], yaw_deg[1] + 1e-6, yaw_deg[2]))
    ps = np.radians(np.arange(pitch_deg[0], pitch_deg[1] + 1e-6, pitch_deg[2]))
    grid = [(y, p_, raster(y, p_)) for y in ys for p_ in ps]
    region = np.zeros((H, W), bool)
    for _, _, r in grid:
        region |= r
    m = np.zeros((H, W), bool)
    for text, (sc, ms) in seg.many(rgb, list(prompts), 0.1, 40).items():
        for s_, mm in zip(sc, ms):
            n = int(mm.sum())
            if n >= 200 and float(s_) >= 0.3 and float((mm & region).sum()) / n >= 0.6:
                m |= mm
    m &= free
    if int(m.sum()) < 500:
        return 0.0, 0.0, None, None, {"why": "no cup mask"}

    def iou(r):
        return float((r & m).sum()) / max(1, int((r | m).sum()))

    scores = [(iou(r), y, p_) for y, p_, r in grid]
    best = max(scores)
    iou0 = iou(raster(0.0, 0.0))
    return best[1], best[2], best[0], iou0, {"mask_px": int(m.sum())}


def predicted_top(C, cs, slab=0.008):
    """The handle's top the plan expects (same definition as top_slab on the handle: the outermost slab along the cup's x)."""
    return C[:3, :3] @ np.array([cs.reach - 0.5 * slab, 0.0, 0.5 * (cs.h_lo + cs.h_hi)]) + C[:3, 3]


def _pick_mask(seg, cam, rgb, prompts, pred_pts, min_px=150, min_cover=0.35):
    """The cup's mask in this view: of SAM 3's candidates, the one most inside the plan's silhouette (dilated); None when the cup is
    hidden (the mask covers less than min_cover of the plan's own silhouette: an arm in front of it would carve the cup away)."""
    sil = cam.silhouette(pred_pts, dilate=25)
    sil0 = cam.silhouette(pred_pts, dilate=3)
    if sil is None or not sil.any():
        return None, 0.0
    best = (None, 0.0, 0.0)
    for text, (sc, ms) in seg.many(rgb, list(prompts), 0.1, 40).items():
        for score, m in zip(sc, ms):
            inter = int((m & sil).sum())
            if inter < min_px:
                continue
            frac = inter / max(1, int(m.sum()))
            if frac * float(score) > best[2]:
                best = (m, float(score), frac * float(score))
    if best[0] is not None and sil0 is not None and sil0.any():
        if int((best[0] & cv2.dilate(sil0.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)).sum()) < min_cover * int(sil0.sum()):
            return None, best[1]
    return best[0], best[1]


def handle_top_job(seg, views, prompts, C_pred, cs, res=0.002, margin=0.035, use=None):
    """The handle's top from the cup's masks in several views taken at the same moment (geometric: a small voxel hull, no learned
    regression). views: [(cam, rgb, unknown mask or None, name)]; C_pred: the cup frame the plan believes in (4x4).
    -> (top point (3,) world or None, info)."""
    pred = cup_points(C_pred, cs)
    masks = []
    info = {}
    for cam, rgb, unk, name in views:
        if use is not None and name not in use:
            continue
        m, score = _pick_mask(seg, cam, rgb, prompts, pred)
        info[name] = None if m is None else round(score, 2)
        if m is not None:
            masks.append((cam, m, unk))
    if len(masks) < 2:
        return None, dict(info, why="the cup is in fewer than two views")
    xs = np.arange(cs.r - 0.01, cs.reach + margin, res)
    ys = np.arange(-margin, margin, res)
    zs = np.arange(cs.h_lo - margin, cs.h_hi + margin, res)
    G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    P = G @ C_pred[:3, :3].T + C_pred[:3, 3]
    keep = np.ones(len(P), dtype=bool)
    for cam, m, unk in masks:
        md = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if unk is not None:
            md |= unk
        u, v, d = cam.project(P)
        ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
        inside = (d > 0.02) & (ui >= 0) & (ui < md.shape[1]) & (vi >= 0) & (vi < md.shape[0])
        ok = np.ones(len(P), dtype=bool)
        ok[inside] = md[vi[inside], ui[inside]]
        keep &= ok
    info["voxels"] = int(keep.sum())
    if keep.sum() < 20:
        return None, dict(info, why="the hull is empty")
    top = top_slab(P[keep], C_pred[:3, :3] @ np.array([1.0, 0.0, 0.0]))
    return top, info


def _env_f(name, default):
    return float(os.environ.get(name, default))


# calibration of the measurement (fitted on the training layouts' recorded samples, tasks_dev/hang_mugs/rl/watch_eval.py; never on the
# validation or comparison layouts)
GATE = _env_f("RDSK_HANG_WATCH_GATE_MM", "10") / 1000.0  # shift before the slide only when the handle is this far off the plan (up, side together)
BIAS = np.array([0.0, _env_f("RDSK_HANG_WATCH_BIAS_UP_MM", "0"), _env_f("RDSK_HANG_WATCH_BIAS_SIDE_MM", "0")]) / 1000.0  # measured - true, peg frame
ON_UP = (_env_f("RDSK_HANG_ON_UP_LO_MM", "0") / 1000.0, _env_f("RDSK_HANG_ON_UP_HI_MM", "40") / 1000.0)  # handle top above the peg's axis when on it
ON_SIDE = _env_f("RDSK_HANG_ON_SIDE_MM", "15") / 1000.0  # and this close to the axis sideways
ON_ALONG = (0.1, 0.9)  # and between these shares of the peg's length from the pole (past the tip, not off the root)
STAYED = _env_f("RDSK_HANG_STAYED_MM", "25") / 1000.0  # after the release: the handle within this of where it was on the peg


class CamWatch:
    """The free hand's camera watcher (see the module doc). mode 'capture': looks and records (development hook), never shifts or
    blocks the release; 'on': measures and acts."""

    def __init__(self, mode):
        self.mode = mode
        self.q_view = None
        self.last_top = None
        self.seg = None

    def observer_motion(self, ctx, hold_arm, peg, q_hold_end):
        """(generator) The free arm's move to its view of the peg tip, planned in a worker (a few dozen view IKs), or None."""
        q, spec = yield from ctx.call(look_plan, ctx, hold_arm, peg, q_hold_end, pool="cpu")
        ctx.note("watch: look", None if spec is None else list(spec))
        self.q_view = q
        if q is None:
            return None
        return JointMove(q, 1.0, v=0.12, tol=0.02, cap=80, what="watch_look")

    def _images(self, ctx, what):
        if ctx.shell.hook:  # development: restarts render on request (an eval run has the images of every step)
            ctx.shell.hook("rl_need_images", ctx, {"what": what})
        if ctx.vision is None:
            return None
        return {c: ctx.rgb(c).copy() for c in ("cam_head", S.WR[0], S.WR[1])}

    def _look(self, ctx, rl, cs, peg, arm, what, C_fixed=None):
        """Images now (head + both wrists) -> the handle's top (world) measured in them, the plan's cup frame (from the hand, or C_fixed
        once the hand has let go), info."""
        imgs = self._images(ctx, what)
        if imgs is None:
            return None, None, {"why": "no images"}
        if ctx.shell.hook:
            ctx.shell.hook("rl_watch", ctx, {"what": what, "images": imgs, "arm": arm, "q": ctx.q.clone(), "cs": cs, "peg": peg,
                                             "attempt": getattr(rl, "attempt", 0), "rel": getattr(rl, "rel_now", None)})
        if self.mode != "on" or getattr(rl, "rel_now", None) is None:
            return None, None, None
        from .. import seg as SG

        if C_fixed is not None:
            C_pred = C_fixed
        else:
            p, R = ctx.arms.fk(arm, ctx.q[arm])
            C_pred = HM._T(R, p.numpy()) @ np.linalg.inv(rl.rel_now)
        views = [(ctx.head, imgs["cam_head"], None, "head"), (ctx.rig.cam(0, ctx.q[0]), imgs[S.WR[0]], None, "w0"),
                 (ctx.rig.cam(1, ctx.q[1]), imgs[S.WR[1]], None, "w1")]
        prompts = list(getattr(rl, "prompts", None) or ("cup",))
        top, info = yield from ctx.call(handle_top_job, SG.segmenter(), views, prompts, C_pred, cs, pool="gpu")
        return top, C_pred, info

    def measure(self, ctx, rl, cs, peg, arm):
        top, C_pred, info = yield from self._look(ctx, rl, cs, peg, arm, "pre")
        if top is None:
            return np.zeros(3), info
        Fp = peg_axes(peg.d)
        dev = Fp.T @ (top - predicted_top(C_pred, cs)) - BIAS
        dev[0] = 0.0  # along the peg is the slide's own business
        out = {"dev_mm": np.round(1000 * dev, 1).tolist(), **(info or {})}
        if float(np.linalg.norm(dev)) <= GATE:
            return np.zeros(3), out | {"shift_mm": [0.0, 0.0, 0.0]}
        c = np.clip(-dev, -0.02, 0.02)
        return Fp @ c, out | {"shift_mm": np.round(1000 * c, 1).tolist()}

    def confirm(self, ctx, rl, cs, peg, arm):
        top, C_pred, info = yield from self._look(ctx, rl, cs, peg, arm, "post")
        if top is None:
            return True, info  # could not tell: let go as V2R does
        Fp = peg_axes(peg.d)
        root, tip = np.asarray(peg.root, dtype=np.float64), np.asarray(peg.tip, dtype=np.float64)
        L = float(np.linalg.norm(tip - root))
        v = Fp.T @ (top - root) - BIAS
        on = (ON_ALONG[0] * L < v[0] < ON_ALONG[1] * L) and (ON_UP[0] < v[1] < ON_UP[1]) and abs(v[2]) < ON_SIDE
        self.last_top, self.last_C = (top, C_pred) if on else (None, None)
        return bool(on), {"along_share": round(v[0] / L, 2), "up_mm": round(1000 * v[1], 1), "side_mm": round(1000 * v[2], 1), **(info or {})}

    def after_release(self, ctx, rl, cs, peg, arm):
        top, C_pred, info = yield from self._look(ctx, rl, cs, peg, arm, "released", C_fixed=getattr(self, "last_C", None))
        if top is None or self.last_top is None:
            return True, info
        moved = float(np.linalg.norm(top - self.last_top))
        return moved < STAYED, {"moved_mm": round(1000 * moved, 1), **(info or {})}


def deployed(ctx):
    """The camera watcher of the free hand (RDSK_HANG_WATCH: off = V2R)."""
    return None if MODE == "off" else CamWatch(MODE)


def watcher(ctx, actor=None):
    """Development runs hand a watcher in through the training actor (a truth oracle for diagnosis); else the deployed one."""
    w = getattr(actor, "watch", None) if actor is not None else None
    return w if w is not None else deployed(ctx)
