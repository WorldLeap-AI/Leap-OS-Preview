"""Helpers for scripts/pack_objects_into_box.py ("place all the objects into the <container> with their front sides facing <side>").

Everything here comes from the images, the joints, the instruction and the robot/camera calibration: no object meshes, no asset data,
no layout or config facts. What is assumed is common sense, written where it is used:
- what "the front" of a kind of thing is (a shoe's toe, a hammer's head, a toothbrush's brush head, a car's nose);
- a box has an open top (its walls' thickness is not assumed: things are planned a stated margin inside its measured outline);
- things lying in a box may rest on each other.

Parts that other tasks may want (requests/pack_objects_into_box.md): placing into a container with a finger clearance height map,
grasp planning that checks the turned place pose, a wrist look from a chosen azimuth, the "front" of an object.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import math

import numpy as np
import torch

from . import _pack_objects_into_box_rise as RISE
from . import _pack_objects_into_box_pad_arrival as ARRIVAL
from . import _pack_objects_into_box_clear as CLR
from .. import calib, grasp as G, objects as O, seg as SG, skills as S
from ..hull import View, rect_of
from ..kin import hand_rot
from ..motion import Grip, Hold, JointMove, Line, safe_joint_move
from ._pack_objects_into_box_rl import gain

TZ = calib.TABLE_Z
# closing flat pads on a thing's side turns it square to them (skills.flush_turn; sweep_blocks: 28/28 within 2 deg once allowed for):
# plan the place with that turn (plan_pick_place). A grasp whose hand poses (or the way down to them) meet the box walls is charged
# WALL_PEN.
# [src:hand-set] (p_pack, w2i; main 12-02 09:56: a grasp touching the box model only when every grasp does) the cost of a grasp whose
# hand poses touch the box model; was 0.3, which a cheaper way could outweigh (dev: such grasps pushed the box in 11 % of uses, 2.4 %
# for the others)
WALL_PEN = 3.0
# (o_pack) what counts as touching the box model, and the extra cost per metre the arm model goes into it (so that of the grasps that
# touch it the shallowest is taken): CLR.clearance, fingers as open as the grasp opens them
WALL_MARGIN = 0.006  # [src:hand-set] = the margin the check had
WALL_DEPTH = 30.0  # [src:hand-set] 1 cm deeper costs 0.3, more than the usual cost spread between grasps of one thing
# the ways to the front of the box (plan_pick_place): turn where the thing sweeps clear of the box; V2R's way (turning on the way, the
# turn ending next to the near wall) only when neither of those reaches
# [src:hand-set] (p_pack) how much dearer a plan may be to get the raised entry for a tall thing (a 'slide' way is +0.04, 10 deg more
# lean +0.015)
TALL_COST = 0.08
WAY_COST = {"side": 0.06, "slide": 0.04, "clear": 0.0, "back": 0.01, "near": 0.12, "over": 0.0}
WR = calib.WRIST_NAMES
FINGER_T = 0.012  # finger thickness across the closing axis (robot model)
FINGER_W = 0.022  # finger width along the jaw (robot model: pads +-11 mm)
FINGER_LEN = calib.FINGER_LEN  # fingertip to cross beam
BEAM_HALF = calib.BEAM_HALF  # cross beam half sizes (along the closing axis, across it)

# the vocabulary, the front rules and front_of() live in the shared module rdskills/fronts.py (merged from this file, 11-11)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def axes(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])


# ---------------------------------------------------------------------------------------------------------------- the container


@dataclass
class Box:
    """An open container seen from outside: its body (the walls' footprint), wall height, highest point (end flaps), interior."""

    centre: np.ndarray  # body centre (x, y)
    yaw: float  # heading of the body's long side, (-pi/2, pi/2]
    length: float  # body along `yaw`
    width: float  # body across
    wall_h: float  # wall top above the table
    top_h: float  # highest point of the box (flaps) above the table
    s_in: float  # interior half length
    t_in: float  # interior half width
    points: np.ndarray  # hull voxels (env)
    contents: list = field(default_factory=list)  # [(s0, s1, t0, t1, top height above the floor)] what was put in (box frame)
    info: dict = field(default_factory=dict)

    def frame(self, xy):
        """env xy (..., 2) -> box frame (s along the long side, t across)."""
        es, et = axes(self.yaw)
        d = np.asarray(xy, dtype=np.float64) - self.centre
        return np.stack((d @ es, d @ et), -1)

    def env(self, s, t):
        es, et = axes(self.yaw)
        return self.centre + s * es + t * et

    def wall_points(self, step=0.015):
        """Points on the walls (and on what stands above them: the flaps), for arm clearance checks: the box interior is free space."""
        es, et = axes(self.yaw)
        hs, ht = 0.5 * self.length, 0.5 * self.width
        top = self.wall_h
        zs = np.append(np.arange(0.01, top - 0.005, step), top)
        pts = []
        for s in np.arange(-hs, hs + 1e-6, step):
            for t in (-ht, ht):
                for z in zs:
                    pts.append([*(self.centre + s * es + t * et), TZ + z])
        for t in np.arange(-ht, ht + 1e-6, step):
            for s in (-hs, hs):
                for z in zs:
                    pts.append([*(self.centre + s * es + t * et), TZ + z])
        P = np.array(pts)
        hi = self.points[self.points[:, 2] > TZ + self.wall_h + 0.005]  # above the walls and outside the body: the flaps
        if len(hi):
            f = self.frame(hi[:, :2])
            # only beyond the end walls: over the hollow and over the long walls a hull keeps a wedge that is not there
            hi = hi[(np.abs(f[:, 0]) > 0.5 * self.length + 0.005) & (np.abs(f[:, 1]) < 0.5 * self.width)]
        if len(hi):
            hi = hi[:: max(1, len(hi) // 400)]
            P = np.concatenate((P, hi))
        return P


# [src:hand-set] the box's body is measured from the hull voxels in this band of its measured wall height: above what lies on the table
# around its foot, below the wall tops where flaps fold out (V3R: a quarter to four fifths of the measured wall height)
BODY_BAND = (0.25, 0.8)
# [src:hand-set] things are planned this far inside the box's measured outer outline on every side: room for its walls (their thickness
# is not measured) and for the outline's own error (a hull voxel is 3 mm); a stated safety margin, not tuned (= V4R's value)
INSET = 0.009


def box_of(est: O.Estimate):
    """The box body from its visual hull. Long axis: the rectangle of the whole outline seen from above (with flaps that fold out at
    the ends it is clearly longer than wide; the body alone is nearly square). Body: the voxels between a quarter and 80 % of the
    measured wall height (the walls; outward flaps start at the wall tops), measured along that axis. Wall height: the column tops along
    the far long wall (the low look sees that wall's top edge against the background; the near wall and the hollow are hidden behind it,
    so their columns stay too tall in a hull). Highest point: the hull's top. Interior: the body less INSET on every side."""
    P = est.points
    h = P[:, 2] - est.table_z
    xy_all = O.columns(P, est.res)[0]
    _, _, yaw = rect_of(xy_all, pad=0.5 * est.res)
    es, et = axes(yaw)
    cxy, _, zlo, zhi = O.columns(P, est.res)
    s_all, t_all = cxy @ es, cxy @ et
    # wall height: the column tops along the far long wall, in the middle of the outline
    sm = 0.5 * (np.percentile(s_all, 1) + np.percentile(s_all, 99))
    t_far = np.percentile(t_all, 99)
    far = (np.abs(s_all - sm) < 0.06) & (t_all > t_far - 0.012)
    wall_h = float(np.percentile(zhi[far] - est.table_z, 75)) + 0.5 * est.res if far.sum() > 5 else float(est.height)
    wall_h = float(np.clip(wall_h, 0.03, est.height))
    # the body: columns standing on the table that are not taller than the walls (a flap folding out from a wall top makes the
    # columns beyond the end walls taller; a hull does not carve the space under a flap)
    # (along the long side: the long walls' own columns run the whole body length; across: the voxels 2-7 cm up within that length,
    # the hollow included - a hull fills it)
    low = (zhi - est.table_z <= wall_h + 0.015) & (zlo - est.table_z < 0.02)
    if low.sum() < 30:
        low = np.ones(len(cxy), bool)
    s0, s1 = np.percentile(s_all[low], 1), np.percentile(s_all[low], 99)
    h = P[:, 2] - est.table_z
    bp = P[(h > BODY_BAND[0] * wall_h) & (h < BODY_BAND[1] * wall_h)]
    if len(bp) < 30:
        bp = P
    bs, bt = bp[:, :2] @ es, bp[:, :2] @ et
    inb = (bs > s0) & (bs < s1)
    bt = bt[inb] if inb.sum() > 30 else bt
    t0, t1 = np.percentile(bt, 1), np.percentile(bt, 99)
    lo, sh = float(s1 - s0) + est.res, float(t1 - t0) + est.res
    c = 0.5 * (s0 + s1) * es + 0.5 * (t0 + t1) * et
    b = Box(np.asarray(c, dtype=np.float64), yaw, lo, sh, wall_h, float(est.height), 0.5 * lo - INSET, 0.5 * sh - INSET, P)
    sel = far
    # check: the column tops over the middle of the body (a hull fills the hollow up to about the walls). A far-wall estimate far
    # below them is a far side the views did not bound (a cut-off look): take the middle tops instead (too high is safe, too low
    # makes the carried thing hit the wall)
    fr = b.frame(cxy)
    midb = (np.abs(fr[:, 0]) < 0.25 * lo) & (np.abs(fr[:, 1]) < 0.5 * sh)
    if midb.sum() > 5:
        p25 = float(np.percentile(zhi[midb] - est.table_z, 25))
        if b.wall_h < 0.6 * p25:
            b.wall_h = min(p25, b.top_h)
            b.info["wall_from"] = "middle"
    b.info.update({"centre": np.round(b.centre, 4).tolist(), "yaw_deg": round(math.degrees(yaw), 1), "body": [round(lo, 3), round(sh, 3)],
                   "wall_h": round(b.wall_h, 3), "top_h": round(b.top_h, 3), "wall_cols": int(sel.sum())})
    return b


# ---------------------------------------------------------------------------------------------------------------- looking


def _box_view_job(cam, rgb, prompts, region_pts, self_mask, name):
    """The container's mask in a wrist image (SAM 3 for its prompts, the candidate most inside the projection of its coarse shape;
    things nearer the camera and the hand's own fingers are 'unknown'). -> (View or None, info). Same steps as the library's
    wrist look, from public pieces."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts) + ["object"], 0.1, 30)
    cands = []
    for text in list(prompts) + ["object"]:
        sc, ms = res[text]
        for s_, m in zip(sc, ms):
            m = m & ~self_mask if self_mask is not None else m
            if 30 <= m.sum() <= 250000:
                cands.append((float(s_), m, text))
    region = O.cone_region(cam, region_pts, rgb.shape)
    info = {"n_cands": len(cands), "region_px": int(region.sum())}
    own = [c for c in cands if c[2] in prompts]
    k, inside = O.associate(own, region, min_inside=0.6)
    if k is None:
        return None, info
    s_, m, text = own[k]
    unk = O.occluders(cam, SG.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.8), m, self_mask)
    border = bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())
    info.update(sam=round(s_, 3), inside=round(inside, 2), area=int(m.sum()), border=border)
    return View(cam, m, unk, dilate=2, name=name, unknown_near=0.07, truncated=border), info


# [src:hand-set] a wrist look at the box starts from where the box's length, as the head camera sees it (its mask on the plane 5 cm up:
# flaps and the walls' tops included), spans this share of the wrist image's height (a cut-off silhouette bounds nothing: a look that
# cuts it is taken again from farther away); the other distances tried are these multiples of that one (V4R's own list, 0.46 / 0.42 /
# 0.50 / 0.38 m and 0.44 / ... / 0.32 m, divided by its first entry). (fix_o4 dev smoke, seed 110: that length read 0.39-0.46 m)
FILL = 0.72
LOW_DISTS = (1.0, 0.913, 1.087, 0.826)
STEEP_DISTS = (0.957, 0.870, 1.043, 0.783, 0.696)
# [src:hand-set] the box's hull is carved up to its height from the head view (see head_height) plus this; if no view bounds its top,
# it is cut at the monocular-depth height (skills.coarse_of) plus the same
HULL_UP = 0.04


def head_height(cam, mask, xy):
    """How high the thing in a head mask reaches above the table at most: where the rays through the highest mask pixels come nearest
    the vertical line through xy (a point inside its footprint). The far top edge lies beyond that line, so this is on the high side."""
    vs, us = np.nonzero(mask)
    top = vs <= np.percentile(vs, 0.5)  # [src:hand-set] the highest 0.5 % of the mask's pixels
    D = cam.rays(us[top] + 0.5, vs[top] + 0.5)
    p = np.asarray(cam.pos, dtype=np.float64)
    rel = p[:2] - np.asarray(xy, dtype=np.float64)
    t = -(D[:, :2] @ rel) / np.maximum((D[:, :2] ** 2).sum(1), 1e-9)
    return float(np.median(p[2] + t * D[:, 2])) - TZ


def measure_box(ctx, found, prompts):
    """The container's visual hull from the head mask and two low wrist looks taken from far enough to have all of it in the image (a
    cut-off silhouette bounds nothing; how far: from its length in the head view): one from the robot's side, one from an oblique side.
    -> Estimate or None."""
    coarse, h_mono = S.coarse_of(ctx, found.mask)
    if not coarse.ok:
        return None
    obst, _ = S.obstacles_except(ctx, found.mask)
    P = ctx.head.mask_points_on_plane(found.mask, TZ + 0.05)
    c = np.nanmedian(P[np.isfinite(P).all(1)], 0)
    (_, _), (lo_head, _), _ = rect_of(P[np.isfinite(P).all(1)][:, :2])
    fx, fy, cx_, cy_ = calib.WRIST_K
    d0 = float(lo_head) / (2.0 * FILL * (cy_ / fy))  # [src:calib] the wrist camera's vertical half view (intrinsics)
    zmax = head_height(ctx.head, found.mask, c[:2]) + HULL_UP
    guess = (h_mono + HULL_UP) if h_mono is not None else zmax
    target = np.array([c[0], c[1], TZ + 0.08])
    order = (1, 0) if c[0] > 0 else (0, 1)
    views = [View(ctx.head, found.mask, None, dilate=1, name="head")]
    est, infos = coarse, []
    # (the arms cannot hold a camera high enough straight above a box this long: the outline from above is taken steeply from the robot's
    # side instead; >= 65 deg counts as a view from above for the hull's outline). A cut-off view bounds nothing where it is cut:
    # then once or twice more from farther away / another side.
    def take(kind, a, plan):
        ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], plan["q"], 1.0, via=ctx.shell.q_wide[a], v=0.13, tol=0.015, cap=45, what=f"box_{kind}", obstacles=obst)}
        o = 1 - a
        if float((ctx.q[o] - ctx.shell.q_wide[o]).abs().max()) > 0.05:
            ms[o] = JointMove(ctx.shell.q_wide[o], float(ctx.tg[o]), v=0.13, tol=0.03, cap=60, what="park")
        yield from ctx.run(ms, f"box_{kind}")
        yield from ctx.steps(2)
        rgb = ctx.rgb(WR[a]).copy()
        cam = ctx.wrist_cam(a)
        view, vinfo = yield from ctx.call(_box_view_job, cam, rgb, list(prompts), est.points, S.wrist_self_mask(ctx, a), kind)
        vinfo.update(kind=kind, arm=a, elev=plan["elev"], azim=plan["azim"], dist=plan["dist"])
        infos.append(vinfo)
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": view, "kind": kind, "arm": a})
        return view

    ctx.note("box: head view", {"lo_head": round(float(lo_head), 4), "d0": round(d0, 3), "zmax": round(zmax, 3), "guess": round(guess, 3)})
    for kind, azims, elevs, dists, tries in (("low", (0.0, 15.0, -15.0, 30.0, -30.0), (32.0, 26.0, 40.0), tuple(round(k * d0, 3) for k in LOW_DISTS), 2),
                                             ("steep", (0.0, 20.0, -20.0, 40.0, -40.0), (70.0, 66.0, 75.0), tuple(round(k * d0, 3) for k in STEEP_DISTS), 3)):
        done_ = set()
        for k in range(tries):
            plan = None
            for a in order:
                for e in elevs:
                    for az in azims:
                        for d in dists:
                            if (a, e, az, d) in done_:
                                continue
                            if done_ and az in {x[2] for x in done_} and d <= max(x[3] for x in done_) + 1e-6:
                                continue  # a retry: from farther away, or from another side
                            plan = ctx.rig.plan_look(a, target, ctx.q[a], dists=(d,), elevs_deg=(e,), azims_deg=(az,), obstacles=obst)
                            if plan is not None:
                                done_.add((a, e, az, d))
                                break
                        if plan is not None:
                            break
                    if plan is not None:
                        break
                if plan is not None:
                    break
            if plan is None:
                infos.append({"kind": kind, "plan": None})
                break
            view = yield from take(kind, plan["arm"], plan)
            if view is None:
                continue
            views.append(view)
            est = yield from ctx.call(O.from_views, list(views), 0.003, zmax, TZ, guess)
            if not view.truncated:
                break
    if not any(v.name in ("steep", "top") and not v.truncated for v in views):  # no whole outline from above: straight down at least
        plan = None
        for a in order:
            plan = ctx.rig.plan_top_look(a, target, ctx.q[a], heights=(0.30, 0.26, 0.22, 0.18), obstacles=obst)
            if plan is not None:
                break
        if plan is not None:
            view = yield from take("top", plan["arm"], plan)
            if view is not None:
                views.append(view)
                est = yield from ctx.call(O.from_views, list(views), 0.003, zmax, TZ, guess)
    ctx.note("box looks", infos)
    if len(views) < 2 or est is None or not est.ok:
        return None
    est.views = views
    return est


def measure(ctx, found, prompts, side_look=True, arm=None):
    """The thing's shape: S.inspect with a top look (outline, long axis) and a low look from across its long axis (the height profile
    along it; a look along the axis would not show which end is higher). The long axis for aiming the low look comes from the head
    mask's coarse shape. arm: only that hand looks and the other is not moved (p_pack: inside ctx.parallel); None = the hand on the
    thing's side, the other parked. -> (Estimate, {'top': (rgb, cam, View)}) or (None, {})."""
    coarse, _ = S.coarse_of(ctx, found.mask)
    if not coarse.ok:
        return None, {}
    a = (1 if coarse.centre[0] > 0 else 0) if arm is None else int(arm)
    ar = (wrap(coarse.yaw) + math.pi / 2) % math.pi - math.pi / 2  # camera beside the long axis: azimuth = the axis heading mod pi
    base = math.degrees(ar) * (-1.0 if a == 0 else 1.0)
    azims = tuple(x for x in (base, base + 20.0, base - 20.0, base + 40.0, base - 40.0, 0.0) if -95.0 <= x <= 95.0)
    looks = ("top", "low") if side_look else ("top",)
    est = yield from S.inspect(ctx, found, prompts, looks=looks, arm=a, azims=azims, keep_images=True, v=0.16, only_arm=arm is not None)
    if est is None or not est.ok:
        return None, {}
    extra = {}
    imgs = est.info.get("images", {})
    for v in est.views:
        if v.name in imgs:
            extra[v.name] = (imgs[v.name], v.cam, v)
    return est, extra


# ---------------------------------------------------------------------------------------------------------------- where it goes


def tip_height(box: Box, s_c, t_c, length, half_open, margin=0.008):
    """Lowest fingertip height above the box floor for a hand whose fingers straddle (across the box) the point (s_c, t_c), each finger
    `half_open` from it: fingers outside the interior must stay above the walls, fingers over things already put in above those, and
    the cross beam (FINGER_LEN above the tips, wider than the box) a little above the walls and the things under it."""
    beam = FINGER_LEN - 0.02  # the beam's sample points and their radius (robot model) clear the walls by >= 8 mm
    need = box.wall_h - beam
    for (a0, a1, b0, b1, top) in box.contents:
        if s_c + BEAM_HALF[1] > a0 and s_c - BEAM_HALF[1] < a1 and t_c + BEAM_HALF[0] > b0 and t_c - BEAM_HALF[0] < b1:
            need = max(need, top - beam)
    for sgn in (-1.0, 1.0):
        t0 = t_c + sgn * half_open - 0.5 * FINGER_T
        t1 = t_c + sgn * half_open + 0.5 * FINGER_T
        s0, s1 = s_c - 0.5 * FINGER_W, s_c + 0.5 * FINGER_W
        if min(t0, t1) < -box.t_in or max(t0, t1) > box.t_in or s0 < -box.s_in or s1 > box.s_in:
            need = max(need, box.wall_h + margin)
        for (a0, a1, b0, b1, top) in box.contents:
            if s1 > a0 and s0 < a1 and t1 > b0 and t0 < b1:
                need = max(need, top + margin)
    return need


def contents_points(box: Box, step=0.012):
    """Points on the top faces of what was put in (for the hand's clearance check when it comes down into the box)."""
    pts = []
    for (a0, a1, b0, b1, top) in box.contents:
        for s in np.arange(a0, a1 + 1e-6, step):
            for t in np.arange(b0, b1 + 1e-6, step):
                pts.append([*box.env(s, t), TZ + top])
    return np.array(pts) if pts else np.zeros((0, 3))


def landing(box: Box, s0, s1, t0, t1):
    """Where a thing with this box-frame footprint comes to rest: (height above the floor, share of its footprint over other things).
    It rests on what lies under at least 40 % of it; a smaller overlap makes it slide off beside it (partly tilted)."""
    h, part = 0.0, 0.0
    for (a0, a1, b0, b1, top) in box.contents:
        ov = max(0.0, min(s1, a1) - max(s0, a0)) * max(0.0, min(t1, b1) - max(t0, b0)) / max(1e-9, (s1 - s0) * (t1 - t0))
        if ov >= 0.4:
            h = max(h, top)
        else:
            part = max(part, ov)
    return h, part


def choose_slots(box: Box, length, width, height, half_open, grasp_u=0.0, wide=None, n=4, min_sep=0.015):  # [src:hand-set] n, min_sep
    """choose_slot's places ranked by its cost (p_pack): the best and up to n - 1 more, each at least min_sep across the box from the
    ones before (when the best one cannot be reached with any grasp, the next ones are tried before a relay)."""
    out, cands = [], []
    wide = (width > 0.045) if wide is None else wide
    lim = max(0.0, box.t_in - 0.5 * width)
    for t_c in np.linspace(-lim, lim, 25):
        tip = tip_height(box, grasp_u, t_c, length, half_open)
        land, part = landing(box, -0.5 * length, 0.5 * length, t_c - 0.5 * width, t_c + 0.5 * width)
        drop = max(0.0, tip - land)
        room = abs(t_c) / max(lim, 1e-6)
        cost = drop + (2.0 if wide else 0.2) * land + 0.1 * part + 0.01 * (1.0 - room)
        cands.append({"s": 0.0, "t": float(t_c), "tip": float(tip), "land": float(land), "drop": float(drop), "cost": float(cost)})
    for c in sorted(cands, key=lambda c: c["cost"]):
        if all(abs(c["t"] - o["t"]) >= min_sep for o in out):
            out.append(c)
        if len(out) >= n:
            break
    return out


def choose_slot(box: Box, length, width, height, half_open, grasp_u=0.0, wide=None):
    """Where across the box (t) to put a thing of this footprint, lying along the box and centred lengthwise: the place with the
    smallest drop from where the fingers can let go, then the one that leaves most room. -> dict(s, t, tip, land, drop)."""
    best = None
    wide = (width > 0.045) if wide is None else wide
    lim = max(0.0, box.t_in - 0.5 * width)
    for t_c in np.linspace(-lim, lim, 25):
        tip = tip_height(box, grasp_u, t_c, length, half_open)
        land, part = landing(box, -0.5 * length, 0.5 * length, t_c - 0.5 * width, t_c + 0.5 * width)
        drop = max(0.0, tip - land)
        room = abs(t_c) / max(lim, 1e-6)  # prefer a side: the other side stays free for the next wide thing
        # a wide thing belongs on the floor (on top of another wide thing it topples); a thin one may lie on top of others
        cost = drop + (2.0 if wide else 0.2) * land + 0.1 * part + 0.01 * (1.0 - room)
        if best is None or cost < best["cost"] - 1e-9:
            best = {"s": 0.0, "t": float(t_c), "tip": float(tip), "land": float(land), "drop": float(drop), "cost": float(cost)}
    return best


# ---------------------------------------------------------------------------------------------------------------- pick and place
# The arms are short: a hand straight down reaches only ~8-14 cm above the table where a box usually stands (and nothing in the middle
# of the table at that height), so the thing is carried low (just over the walls), brought in from the robot's side over the near
# wall (never over the end flaps), and the hand may lean forward, turning the thing about its own long axis (that changes neither
# its long axis nor where its front points).


@dataclass
class PlacePlan:
    arm: int
    g: G.Grasp
    R: torch.Tensor  # hand at the grasp
    R1: torch.Tensor  # hand turned (dyaw) and leaning forward (roll) for the place
    pos: np.ndarray
    pre: np.ndarray
    lift: np.ndarray
    q: torch.Tensor
    q_pre: torch.Tensor
    q_lift: torch.Tensor
    way: list  # [(name, TCP, R, q)] after the lift: up, (back), front, turn, entry, release
    total: float
    zt: float = 0.0
    roll: float = 0.0
    info: dict = field(default_factory=dict)


def rot_axis(k, a):
    k = np.asarray(k, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


def place_pose(pos, R, est, dyaw, roll, e_s, centre_xy, bottom_z, turn=0.0):
    """Hand pose (TCP, rotation) that puts the held thing's footprint centre over centre_xy with its lowest point at bottom_z above the
    table, turned by dyaw about the vertical and rolled by `roll` about e_s (its long axis after the turn; roll > 0 leans the hand's
    approach towards +e_t, away from the robot when the box's e_t points away).
    turn: how far the thing turned about the grasp point when the fingers closed (flat pads square the side they close on:
    skills.flush_turn); the hand then turns dyaw - turn, and the thing's centre sits turned by `turn` about the grasp point."""
    Rw = rot_axis([e_s[0], e_s[1], 0.0], roll) @ rz(dyaw - turn)
    h, w = float(est.height), float(est.size[1])
    c0 = np.array([est.centre[0], est.centre[1], est.table_z + 0.5 * h])
    v0 = np.asarray(pos, dtype=np.float64) - c0
    v0[:2] = rz(turn)[:2, :2] @ v0[:2]
    v = Rw @ v0
    c1 = np.array([centre_xy[0], centre_xy[1], TZ + bottom_z + 0.5 * h * math.cos(roll) + 0.5 * w * abs(math.sin(roll))])
    R1 = Rw @ (R.numpy().astype(np.float64) if hasattr(R, "numpy") else np.asarray(R, dtype=np.float64))
    return c1 + v, torch.tensor(R1, dtype=torch.float32)


def box_reach_s(box: Box):
    """Half length of the box with what stands out beyond its end walls (the flaps), from its hull."""
    hs = 0.5 * box.length
    hi = box.points[box.points[:, 2] > TZ + box.wall_h + 0.005] if len(box.points) else box.points
    if len(hi):
        f = box.frame(hi[:, :2])
        f = f[np.abs(f[:, 1]) < 0.5 * box.width]
        if len(f):
            hs = max(hs, float(np.quantile(np.abs(f[:, 0]), 0.98)))
    return hs


def _carry_ways(pos, R, est, dyaw, roll, e_s, tn, box, hi, front1, R1, transit, clear_r, reach_s, t_front, slide=False, side=False, near=True):
    """Ways from over the grasp (hi, the hand as grasped) to in front of the box (front1, turned). -> [(kind, [(name, TCP, R)])]
    'clear': the thing turns over where it was picked when it sweeps clear of the box (body and flaps) there; then back to the line in
      front of the box and along it (V2R held-out: most box knocks were while the thing turned on its way, the turn ending next to the
      near wall);
    'back': otherwise straight back towards the robot first, until it sweeps clear; turn there; then to the front;
    'near': V2R's way, back towards the robot if it was beside the box, then to the front turning on the way."""
    out = []
    c = np.asarray(est.centre[:2], dtype=np.float64)
    s_c, t_c = (float(v) for v in box.frame(c))
    ht = 0.5 * box.width
    d = math.hypot(max(abs(s_c) - reach_s, 0.0), max(abs(t_c) - ht, 0.0))
    if WAY_COST["near"] >= 0:
        if d >= clear_r:
            turn_p, _ = place_pose(pos, R, est, dyaw, roll, e_s, c, transit, tn)
            ps = [("turned", turn_p, R1)]
            if t_c > t_front + 0.02:
                pb, _ = place_pose(pos, R, est, dyaw, roll, e_s, box.env(s_c, t_front), transit, tn)
                ps.append(("back", pb, R1))
            out.append(("clear", ps + [("front", front1, R1)]))
        t2 = -ht - clear_r
        if t_c > t2 + 0.03:  # also when it is clear where it was picked: the arm may not reach the turned hand there
            c2 = box.env(s_c, t2)
            pb = np.asarray(hi, dtype=np.float64) + np.r_[c2 - c, 0.0]  # the hand as grasped, moved straight back
            turn_p, _ = place_pose(pos, R, est, dyaw, roll, e_s, c2, transit, tn)
            out.append(("back", [("back", pb, R), ("turned", turn_p, R1), ("front", front1, R1)]))
        if slide:
            # 'slide' (pack_rl): the thing, as grasped, along the line in front of the box on which its turning circle stays clear of
            # the box (t2), to a point nearer the box's middle where the arm reaches the turned hand; turned there; straight to the
            # front. A thing beside or behind the box first goes outwards past the box's end, then back to that line.
            t_q = min(t_c, t2)
            for frac in (0.5, 0.0):
                s_q = frac * s_c
                if abs(s_q - s_c) < 0.05:
                    continue
                ps, s_now = [], s_c
                if t_c > -ht - 0.02 and abs(s_c) < reach_s + clear_r:
                    s_now = math.copysign(reach_s + clear_r, s_c if abs(s_c) > 1e-3 else 1.0)
                    ps.append(("along", np.asarray(hi, dtype=np.float64) + np.r_[box.env(s_now, t_c) - c, 0.0], R))
                if t_c > t_q + 0.03:
                    ps.append(("back", np.asarray(hi, dtype=np.float64) + np.r_[box.env(s_now, t_q) - c, 0.0], R))
                cq = box.env(s_q, t_q)
                ps.append(("along", np.asarray(hi, dtype=np.float64) + np.r_[cq - c, 0.0], R))
                turn_p, _ = place_pose(pos, R, est, dyaw, roll, e_s, cq, transit, tn)
                out.append(("slide", ps + [("turned", turn_p, R1), ("front", front1, R1)]))
        if side:
            # 'side' (pack_rl round 2): for a thing that lies out beyond an end of the box. As grasped, back to the line in front of
            # the box (the front pose's own distance from the near wall) and along it to just outside the box's end, where it
            # turns over clear of the corner; then along the wall, already turned, to the front. (V3R: when neither the turn in
            # place nor the 'slide' line was within reach, turning on the way moved the box in 57 % of 91 carries.)
            s_side = math.copysign(reach_s + 0.5 * float(est.size[0]) + 0.02, s_c if abs(s_c) > 1e-3 else 1.0)
            if abs(s_c) >= abs(s_side) - 0.02:
                ps = []
                if t_c > t_front + 0.03:
                    ps.append(("back", np.asarray(hi, dtype=np.float64) + np.r_[box.env(s_c, t_front) - c, 0.0], R))
                cq = box.env(s_side, min(t_c, t_front))
                if float(np.linalg.norm(cq - box.env(s_c, min(t_c, t_front)))) > 0.03:
                    ps.append(("along", np.asarray(hi, dtype=np.float64) + np.r_[cq - c, 0.0], R))
                turn_p, _ = place_pose(pos, R, est, dyaw, roll, e_s, cq, transit, tn)
                out.append(("side", ps + [("turned", turn_p, R1), ("front", front1, R1)]))
    ps = [("turned", front1, R1)]
    if hi[1] > front1[1] + 0.02:  # beside or behind the box: first back towards the robot
        ps.insert(0, ("back", np.array([hi[0], front1[1], hi[2]]), R))
    if near:  # (p_pack) the caller may leave it out
        out.append(("near", ps))
    return out


def plan_pick_place(arms, est, cands, q_now, order, used, dyaw, box, slot, transit, release_tip, land, walls, others,
                    tilts_deg=(0, 12, -12, 25, -25), rolls_deg=(0, 20, 35, 50), pre_d=0.07, lift=0.05, far_arm_cost=0.03, dbg=None, top_k=10, kn=None,
                    fixed=None, no_near=False, stage_sweep=False):
    """Grasp + carry + place plan. box/slot: where it goes (box frame); slot None = a free spot on the table (slot dict with 'xy').
    fixed: a PlacePlan whose grasp has been made (p_pack: the hand holds the thing over where it lay): only stage 2 below, for that
    hand, grasp and hand rotation (the box or what is in it changed since that plan was made).
    no_near: (p_pack) without the 'near' way (turning on the way to the front of the box): in dev it put 13 of 35 things in (the other
    ways 81-88 %) and pushed the box > 25 mm 16 times; the caller relays the thing instead.
    transit: the thing's bottom above the table while carried; release_tip: lowest fingertip height for letting go (above the table);
    land: where the thing's bottom will rest (it is let go 4 mm above that, or higher if the fingers must stay higher).
    Stage 1: grasp, pre-grasp, lift, straight up to transit (batched IK, one branch); stage 2 for the cheapest top_k: in front of the
    box at transit (hand as grasped, then turned/leaning), over the near wall (entry), the release (clear of walls and contents).
    -> PlacePlan or None."""
    best = None
    wall_g = set()  # (p_pack) the grasps (by object id) whose hand poses touch the box model: noted in the plan's info
    kn = kn or {}  # learned per-item offsets (scripts/_pack_objects_into_box_rl.py); none = this planner as it was
    if slot.get("xy") is not None:  # table spot: no box; come straight over it
        target, e_s, e_t = np.asarray(slot["xy"], dtype=np.float64), np.array([1.0, 0.0]), np.array([0.0, 1.0])
        t_front = t_entry = None
    else:
        e_s, e_t = axes(box.yaw)
        target = box.env(slot["s"], slot["t"])
        w = float(est.size[1])
        t_entry = min(slot["t"], -box.t_in + 0.5 * w + 0.012 + 0.012 * kn.get("entry", 0.0))  # near edge just inside the near wall
        t_front = -0.5 * box.width - 0.5 * w - 0.025 - 0.02 * kn.get("front", 0.0)
        h_ = float(est.height)
        clear_r = 0.5 * math.hypot(float(est.size[0]), w) + 0.02 + 0.02 * kn.get("clear", 0.0)  # what the thing sweeps when it turns about its centre, and a margin
        reach_s = box_reach_s(box)
    allopts = []  # (p_pack) every arm's options (the tall-thing choice below)
    for rank, arm in enumerate(order):
        D = dbg.setdefault(arm, {}) if dbg is not None else {}
        combos, poses = [], []
        for g in (cands if fixed is None else ()):
            if g.side or G.similar(g, used):
                continue
            for tilt in tilts_deg:
                for flip in (0.0, math.pi):
                    R = hand_rot(g.ang + flip, math.radians(tilt))
                    a = R[:, 0].numpy().astype(np.float64)
                    pos = g.pos.copy()
                    low = pos[2] + a[2] * calib.TIP - 0.011 * abs(math.sin(math.radians(tilt)))
                    need = TZ + min(0.003, g.zt)
                    if low < need:
                        pos[2] += need - low
                    pre = pos - a * pre_d
                    up = pos + np.array([0.0, 0.0, lift])
                    # up over the thing to carry height where the arm reaches that high there, else as high as it does (it then rises
                    # on the way to the front of the box, near the robot where the arms reach higher)
                    his = [pos + np.array([0.0, 0.0, z + 0.003]) for z in (transit, transit - 0.04, max(0.06, lift + 0.01))]
                    combos.append((g, tilt, R, pos, pre, up, his, len(poses)))
                    poses += [(pos, R), (pre, R), (up, R)] + [(h_, R) for h_ in his]
        if not poses and fixed is None:
            continue
        sol = arms.solve_many(arm, poses, q_now[arm]) if poses else []
        ok1 = []
        for g, tilt, R, pos, pre, up, his, k in combos:
            (q, ok), (qp, okp), (ql, okl) = sol[k : k + 3]
            hs = sol[k + 3 : k + 3 + len(his)]
            D["n"] = D.get("n", 0) + 1
            if not (ok and okp and okl):
                D["grasp_ik"] = D.get("grasp_ik", 0) + 1
                continue
            j_hi = next((j for j, (_, o) in enumerate(hs) if o and float((hs[j][0] - ql).abs().max()) <= 1.2), None)
            if j_hi is None:
                D["transit_ik"] = D.get("transit_ik", 0) + 1
                continue
            hi, qh = his[j_hi], hs[j_hi][0]
            if float((qp - q).abs().max()) > 1.2 or float((ql - q).abs().max()) > 1.2:
                D["branch"] = D.get("branch", 0) + 1
                continue
            if others is not None and len(others) and not bool(arms.clear(arm, qp[None], obstacles=others, obstacle_margin=0.01)[0]):
                D["others"] = D.get("others", 0) + 1
                continue
            move = float((qp - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
            cost = g.cost + 0.002 * abs(tilt) + 0.005 * move + far_arm_cost * rank
            # the box's walls and flaps: the hand coming down beside the box, and straight up from there (V2R held-out: the box was
            # knocked often on the way down to a grasp). Such a grasp only when there is no other (a thing lying against the box).
            # (p_pack) the way down to the grasp too (dev: the descent pushed the box in ~3 % of the episodes): the joint midpoint between
            # the pre-grasp and the grasp, and a quarter and three quarters of the way
            q_down = [qp + f_ * (q - qp) for f_ in (0.25, 0.5, 0.75)]  # [src:hand-set] three checks on the way down
            clr = CLR.clearance(arms, arm, torch.stack([qp, q, ql, qh] + q_down), walls, half=g.half) if (walls is not None and len(walls)) else 9.0
            if clr < WALL_MARGIN:
                D["grasp_walls"] = D.get("grasp_walls", 0) + 1
                if float(kn.get("wallx", 0.0)) > 0.5:  # (pack_rl round 2) not at all: the caller relays the thing via the other arm
                    continue
                cost += WALL_PEN + WALL_DEPTH * (WALL_MARGIN - clr)
                wall_g.add(id(g))
            ok1.append((cost, g, tilt, R, pos, pre, up, hi, q, qp, ql, qh))
        ok1.sort(key=lambda o: o[0])
        # (p_pack, w2i) the cheapest grasps that keep clear of the box model, and after them at most 3 that touch it: those are planned
        # too, but with WALL_PEN they win only when no other grasp gives a whole plan
        ok1 = [o for o in ok1 if id(o[1]) not in wall_g][:top_k] + [o for o in ok1 if id(o[1]) in wall_g][:3]
        if fixed is not None:
            if arm != fixed.arm:
                continue
            ok1 = [(0.0, fixed.g, fixed.info.get("tilt", 0), fixed.R, fixed.pos, fixed.pre, fixed.lift, fixed.way[0][1], fixed.q, fixed.q_pre,
                    fixed.q_lift, fixed.way[0][3])]
        if not ok1:
            continue
        # stage 2
        poses, idx = [], []
        axis = np.array([math.cos(est.yaw), math.sin(est.yaw)])
        for j, (cost, g, tilt, R, pos, pre, up, hi, q, qp, ql, qh) in enumerate(ok1):  # noqa: B007
            zt = max(0.0, pos[2] - calib.TIP - TZ)
            # closing squares the thing's sides to the pads: a straight narrow thing (a handle) turns by that in the hand
            tn = S.flush_turn(R, axis) if float(est.size[1]) <= 0.05 else 0.0
            for roll_d in rolls_deg:
                roll = math.radians(roll_d)
                if t_front is not None:
                    # a thing rolled about its long axis is wider across the box: half w cos + h sin (V3R dev: a shoe leaned 50 deg
                    # touched the near wall at the front pose, which kept the upright width)
                    wr = 0.5 * (w * math.cos(roll) + h_ * abs(math.sin(roll)))
                    t_fr = t_front - (wr - 0.5 * w)
                    t_en = min(slot["t"], t_entry + (wr - 0.5 * w)) if t_entry < slot["t"] else t_entry
                    cr = clear_r + max(0.0, wr - 0.5 * w)
                    pf = box.env(slot["s"], t_fr)
                    pe = box.env(slot["s"], t_en)
                    rb = max(land + 0.004, release_tip - zt + 0.015 * kn.get("rel_z", 0.0))
                    front1, R1 = place_pose(pos, R, est, dyaw, roll, e_s, pf, transit, tn)
                    entry, _ = place_pose(pos, R, est, dyaw, roll, e_s, pe, transit, tn)
                    rel, _ = place_pose(pos, R, est, dyaw, roll, e_s, target, max(rb, box.wall_h + 0.02), tn)
                    rel_want, _ = place_pose(pos, R, est, dyaw, roll, e_s, target, rb, tn)
                    tail = [("entry", entry, R1), ("release_safe", rel, R1)]
                    for kind, ps in _carry_ways(pos, R, est, dyaw, roll, e_s, tn, box, hi, front1, R1, transit, cr, reach_s, t_fr,
                                                slide=float(kn.get("slide", 0.0)) > 0.5, side=float(kn.get("side", 0.0)) > 0.5, near=not no_near):
                        idx.append((j, roll, R1, ps + tail, rel_want, zt, len(poses), kind))
                        poses += [(p_, R_) for _, p_, R_ in ps + tail]
                else:
                    rb = max(land + 0.004, release_tip - zt + 0.015 * kn.get("rel_z", 0.0))
                    over, R1 = place_pose(pos, R, est, dyaw, roll, e_s, target, transit, tn)
                    rel_want, _ = place_pose(pos, R, est, dyaw, roll, e_s, target, rb, tn)
                    ps = [("over", over, R1), ("release_safe", rel_want, R1)]
                    idx.append((j, roll, R1, ps, rel_want, zt, len(poses), "over"))
                    poses += [(p_, R_) for _, p_, R_ in ps]
        sol = arms.solve_many(arm, poses, ql)
        options = []
        for j, roll, R1, ps, rel_want, zt, k, kind in idx:
            cost, g, tilt, R, pos, pre, up, hi, q, qp, ql_, qh = ok1[j]
            qs = sol[k : k + len(ps)]
            if not all(o for _, o in qs):
                D["place_ik"] = D.get("place_ik", 0) + 1
                for (nm, _, _), (_, o) in zip(ps, qs):
                    if not o:
                        D["ik_" + nm] = D.get("ik_" + nm, 0) + 1
                continue
            jumps = [float((qs[i + 1][0] - qs[i][0]).abs().max()) for i in range(len(qs) - 1) if ps[i + 1][0] != "turned"]
            if ps[0][0] in ("back", "along") and float((qs[0][0] - qh).abs().max()) > 1.0:
                jumps.append(9.0)
            if jumps and max(jumps) > 1.0:
                D["place_branch"] = D.get("place_branch", 0) + 1
                continue
            chk = qs if kind != "near" else qs[1:]
            tip_checked = False
            if walls is not None:
                clear = arms.clear(arm, torch.stack([qq for qq, _ in chk]), obstacles=walls, obstacle_margin=0.006)
                if not bool(clear.all()):
                    if stage_sweep and t_front is None and bool(clear[:-1].all()):
                        from ._pack_objects_into_box_table_clear import table_release
                        tip_checked = table_release(arms, arm, chk[-1][0], walls)
                    if not tip_checked:
                        D["walls"] = D.get("walls", 0) + 1
                        continue
            D["ok_" + kind] = D.get("ok_" + kind, 0) + 1
            total = cost + 0.0015 * math.degrees(roll) + WAY_COST[kind]
            way = [("up", hi, R, qh)] + [(nm, p_, R_, qq) for (nm, p_, R_), (qq, _) in zip(ps, qs)]
            options.append((total, PlacePlan(arm, g, R, R1, pos, pre, up, q, qp, ql_, way, total, zt, roll,
                                             {"arm": arm, "tilt": tilt, "roll": round(math.degrees(roll)), "ang_deg": round(math.degrees(g.ang), 1),
                                              "cw": round(g.cw, 4), "zt": round(zt, 4), "way": kind, "grip_turn": round(math.degrees(tn), 1), "cost": round(float(total), 3),
                                              "wall_grasp": bool(id(g) in wall_g or (fixed is not None and fixed.info.get("wall_grasp"))),
                                              "rule": (est.info or {}).get("front_rule")})))
            options[-1][1].info["_want"] = rel_want
            if tip_checked:
                options[-1][1].info["table_end_verified"] = True
        if options:
            allopts += options
            cand = min(options, key=lambda o: o[0])[1]
            if best is None or cand.total < best.total:
                best = cand
    if best is None:
        return None
    if stage_sweep and t_front is None and walls is not None:
        from . import _pack_objects_into_box_stage_sweep as sweep
        best = sweep.choose(arms, allopts, est, walls, carry_gain(kn, best, "over"), _line, None if dbg is None else dbg.setdefault("sweeps", []))
        if best is None:
            return None
    # (p_pack) footwear by its recognized kind (fronts.FRONT_RULES 'low': shoe, sneaker, boot, slipper; the caller puts the rule in
    # est.info), not by its measured height
    tall = (est.info or {}).get("front_rule") == "low" and float(kn.get("ehi", 0.0)) > 0.5 and t_front is not None
    if tall:
        # (p_pack) a tall thing (footwear) hangs and turns in the fingers: its low end met the near wall in 21-24 % of the entries
        # that could not be raised >= 3 cm, 6 % of those that could (dev: 274 entries of things >= 5.5 cm tall; others 3-6 % either
        # way). Among the cheapest plans (within TALL_COST of the best) the first whose entry can be raised that far.
        top = sorted(allopts, key=lambda o: o[0])
        for tot, pl in top[:6]:
            if tot > best.total + TALL_COST:
                break
            fp = _finish(arms, pl, walls, kn, t_front)
            # [src:hand-set] the upper two of _finish's four entry raises (4, 3 cm); the dev knock counts by raise (comment above) chose
            # the structure, not this value
            if float(fp.info.get("ehi", 0.0)) >= 0.03 - 1e-9:
                if pl is not best:
                    fp.info["tall_pref"] = round(float(tot - best.total), 3)
                return fp
    return _finish(arms, best, walls, kn, t_front)


def _finish(arms, best, walls, kn, t_front):
    """(the end of plan_pick_place, on a copy of the chosen plan) the release lowered, the entry raised. -> PlacePlan"""
    best = dataclasses.replace(best, way=list(best.way), info=dict(best.info))
    # lower the release from the safe height as far as the hand model stays clear (walls, contents), in 1 cm steps
    want = best.info.pop("_want")
    name, p_safe, R1, q_safe = best.way[-1]
    rel = (p_safe, q_safe)
    if walls is not None and p_safe[2] > want[2] + 0.004:
        for z in np.arange(want[2], p_safe[2], 0.01):
            p = np.array([want[0], want[1], z])
            q, ok = arms.follow(best.arm, p, R1, q_safe, iters=40)
            if not ok or float((q - q_safe).abs().max()) > 0.8:
                continue
            if bool(arms.clear(best.arm, q[None], obstacles=walls, obstacle_margin=0.004)[0]):
                rel = (p, q)
                break
    elif walls is None:
        rel = (want, q_safe)
    best.way[-1] = ("release", rel[0], R1, rel[1])
    best.info["rel_z"] = round(float(rel[0][2] - TZ), 4)
    if float(kn.get("ehi", 0.0)) > 0.5 and t_front is not None:
        # (pack_rl round 2) over the near wall as high as the arm reaches there. V3R: what the hand holds turns in the fingers
        # (tilt >= 20 deg in 44 % of the carries with a level hand) and its low end met the near wall in a third of those; the
        # whole carry cannot be higher (the arm does not reach the turned poses then), the last step in front of the wall can.
        i_en = next((i for i, w in enumerate(best.way) if w[0] == "entry"), None)
        if i_en is not None and i_en >= 1:
            _, p_fr, _, q_fr = best.way[i_en - 1]
            _, p_en, _, _ = best.way[i_en]
            for dz in (0.04, 0.03, 0.02, 0.01):
                up = np.array([0.0, 0.0, dz])
                q1, ok1 = arms.follow(best.arm, np.asarray(p_fr, dtype=np.float64) + up, R1, q_fr, iters=40)
                if not ok1 or float((q1 - q_fr).abs().max()) > 0.6:
                    continue
                q2, ok2 = arms.follow(best.arm, np.asarray(p_en, dtype=np.float64) + up, R1, q1, iters=40)
                if not ok2 or float((q2 - q1).abs().max()) > 0.8:
                    continue
                if walls is not None and not bool(arms.clear(best.arm, torch.stack([q1, q2]), obstacles=walls, obstacle_margin=0.006).all()):
                    continue
                best.way[i_en] = ("entry", np.asarray(p_en, dtype=np.float64) + up, R1, q2)
                best.way.insert(i_en, ("frontup", np.asarray(p_fr, dtype=np.float64) + up, R1, q1))
                best.info["ehi"] = dz
                break
    return best


def across_grasps(est: O.Estimate, cands, max_off_deg=30.0):
    """Top grasps whose closing axis runs across the thing's long axis (the hand then holds it along the jaw and it can be laid along a
    container whose walls are close on both sides)."""
    out = []
    for g in cands:
        if g.side:
            continue
        d = abs(wrap(2.0 * (g.ang - (est.yaw + math.pi / 2)))) / 2.0
        if math.degrees(d) <= max_off_deg:
            out.append(g)
    return out


def pick_place(ctx, est, cands, order, dyaw, box, slot, transit, release_tip, land, walls, others, retries=2, relook=None, kn=None, veto=None):
    """Grasp (top, across), lift, carry low to in front of the box, turn there, in over the near wall, down, let go a little, rise,
    back out, open. A miss after closing: open, back up, the next grasp. A slip on the way: it fell somewhere (the caller looks again).
    -> (placed: bool, PlacePlan or None, why)."""
    arms = ctx.arms
    used, tries = [], 0
    ctx.mem["pick_place_tries"] = 0  # (p_pack) how many grasps this call tried (the caller's 'did anything move')
    while True:
        dbg = {}
        plan = yield from ctx.call(plan_pick_place, arms, est, cands, ctx.q.clone(), order, tuple(used), dyaw, box, slot, transit, release_tip, land,
                                   walls, others, dbg=dbg, kn=kn, pool="cpu")
        if plan is None:
            ctx.note("place: no plan", len(cands), "grasps", "dyaw", round(math.degrees(dyaw), 1), dbg)
            return False, None, "no plan"
        if veto is not None and tries == 0 and veto(plan):  # the caller does not want this plan now (pack_rl round 2)
            return False, None, "veto"
        a, g = plan.arm, plan.g
        used.append((g.pos, g.ang))
        tries += 1
        ctx.mem["pick_place_tries"] = tries
        ctx.note("place plan", plan.info, "tries", tries)
        oc = G.open_cmd(g.half)
        o = 1 - a
        fa = gain(kn, "v_app", 0.4)
        m_pre, r_info = CLR.checked_move(ctx, a, plan.q_pre, oc, ctx.shell.q_wide[a], walls if walls is not None and len(walls) else None, 0.01,
                                         min(0.19, 0.16 * gain(kn, "v_app", 0.3)), 0.02, 70, "to_pre")
        ctx.note("to_pre route", a, r_info)
        ms = {a: m_pre}
        if float((ctx.q[o] - ctx.shell.q_wide[o]).abs().max()) > 0.05:
            ms[o] = JointMove(ctx.shell.q_wide[o], 1.0, v=0.16, tol=0.03, cap=60, what="park")
        yield from ctx.run(ms, "to_pre")
        descent = _line(arms, a, ctx.q[a], plan.pre, plan.pos, plan.R, oc, plan.q, v=0.012 * fa, v_end=0.005 * fa, end_len=0.02, what="down")
        reason = yield from ctx.run({a: descent}, "down", until=ARRIVAL.guard(ctx, a, descent, plan, est, _stall(ctx, a)))
        blocked = reason and reason != "pads at grasp"
        if blocked:  # a finger came down on the thing: up, and the next grasp
            ctx.note("place: blocked on the way down")
            p, R = arms.fk(a, ctx.q[a])
            p = p.numpy().astype(np.float64)
            yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.06]), R, oc, 0.014, cap=14, what="up")}, "up")
            if tries > retries:
                return False, plan, "blocked"
            continue
        yield from ctx.run({a: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
        yield from ctx.run({a: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
        ref = float(ctx.grip[a])
        thin = g.cw <= 0.012
        why = None
        if ref < (S.EMPTY_READ if thin else S.SLIP_READ):
            why = "missed"
        else:
            def slipped(ref=ref, a=a, thin=thin):
                r = float(ctx.grip[a])
                if thin:
                    return "slipped" if r < S.EMPTY_READ else None
                return "slipped" if ref > S.HELD_READ and r < S.SLIP_READ else None

            # slowly off the table (V1R official: most slips were on the lift, shoes most)
            why = yield from ctx.run({a: _line(arms, a, ctx.q[a], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=0.007, what="lift")}, "lift", until=slipped)
            if not why:
                why = yield from _carry(ctx, plan, slipped, kn)
                if not why:
                    return True, plan, None
        ctx.note("place:", why, round(float(ctx.grip[a]), 3))
        p, R = arms.fk(a, ctx.q[a])
        p = p.numpy().astype(np.float64)
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.012, cap=12, what="up")}, "up")
        if why != "missed" or tries > retries:
            return False, plan, why
        if relook is not None:  # the fingers closed on nothing: where is it really (it may have been nudged)? grasps from there
            prompts, regrasp = relook
            est2, rinfo = yield from S.track_estimate(ctx, est, a, prompts)
            if rinfo.get("moved_mm") is not None:
                est2.info.setdefault("front_rule", (est.info or {}).get("front_rule"))  # (w4a) the recognized kind stays
                est = est2
                cands = yield from regrasp(est)
                used = []


def _stall(ctx, a, lag=0.03, n=5, also=None):
    """until() for ctx.run: 'blocked' once the arm has lagged its target by > lag rad without moving for n steps (the hand rests on
    something: a finger on the thing's edge, the held thing on what is below). V1R held-out: 6 of 46 descents ran 200 steps into
    their cap this way."""
    st = {"k": 0, "q": ctx.q[a].clone()}

    def f():
        if also is not None:
            w = also()
            if w:
                return w
        q = ctx.q[a]
        lagging = float((ctx.tq[a] - q).abs().max()) > lag
        still = float((q - st["q"]).abs().max()) < 0.002
        st["q"] = q.clone()
        st["k"] = st["k"] + 1 if (lagging and still) else 0
        return "blocked" if st["k"] >= n else None

    return f


# (o_pack) a line whose arm cannot get to its end (held up by something, at the edge of its reach) ends this many control steps after
# its reference has, instead of at its 200-step cap: in V9R's held-out 332 (100 episodes) 5 grasp descents, a release, a way out and a
# way to a pre-grasp ran the full 200 steps. A free line ends within a few steps of its reference (the arm lags it by ~1-3 steps).
LINE_OVER = 25  # [src:hand-set]


def capped(m):
    """The motion m (a Line) with its step cap at most LINE_OVER steps past the end of its reference."""
    m.cap = min(int(m.cap), len(m.traj) + LINE_OVER)
    return m


def _line(arms, a, q0, p0, p1, R, grip, q_fallback, v=0.012, v_end=None, what="line", R1=None, eased=False, end_len=0.04, lim=0.05):
    m = Line(arms, a, q0, p0, p1, R, grip, v=v, v_end=v_end, end_len=end_len, R1=R1, lim=lim, eased=eased, cap=200, what=what)
    if m.ok:
        return capped(m)
    return JointMove(q_fallback, grip, v=0.05, tol=0.02, cap=200, what=what + "_joint")


# (p_pack, w4a) the free part of a carry (up from the table, the turn over clear ground, back / along, to the front of the box) goes
# CARRY_FAST times faster for things other than footwear (the recognized kind's front rule is not 'low'); over the wall, into the box
# and the release keep their speed. Dev hd6 + hd7 (all arms; 'slipped' = the script's own gripper reading, kind = the recognized
# one): carry slips of footwear 209 / 788 (26.5 %), of everything else 36 / 1999 (1.8 %). On the critical path (the hand on the
# box's side) the carry is ~80 of an item's ~255 steps.
CARRY_FAST = 1.5  # [src:hand-set] = NativeMotion's K_FREE for an empty hand
# (w6a) not the turn itself: in hd9 (cand9 vs V8R, 100 pairs) long thin things ended off the box axis more often (toothbrush 2 -> 6,
# hammer 4 -> 7; footwear, not sped up, 5 -> 5), and on dev seed 313 the faster turn saved no steps (non-footwear 187 vs 188 a thing)
FAST_WAYS = ("up", "back", "along", "front")


def carry_gain(kn, plan, name):
    """The carry speed factor of way segment `name` of `plan` (the learned v_carry gain, times CARRY_FAST on the free part for
    things other than footwear)."""
    g = gain(kn, "v_carry", 0.4)
    if name in FAST_WAYS and (plan.info or {}).get("rule") != "low":
        return g * CARRY_FAST
    return g


def _carry(ctx, plan: PlacePlan, slipped, kn=None):
    """The planned way from the lift pose: straight lines between the waypoints (a joint move for the turn), slow and eased; let go a
    little; rise; back out the way it came in; open fully. -> None or why it stopped ('slipped')."""
    arms, a = ctx.arms, plan.arm
    fc, fe = gain(kn, "v_carry", 0.4), gain(kn, "v_exit", 0.5)
    lc, le = min(0.09, 0.05 * fc), min(0.09, 0.05 * fe)  # joint step caps: a Line is as slow as its largest joint step allows
    prev_p, _ = arms.fk(a, ctx.q[a])
    prev_p = prev_p.numpy().astype(np.float64)
    prev_R = plan.R
    descent = []
    box_delivery = any(w[0] == 'entry' for w in plan.way)
    for name, p, R, q in plan.way:
        fc = carry_gain(kn, plan, name)
        lc = min(0.09, 0.05 * fc)
        if name == "turned":  # to the front of the box, turning on the way
            m = capped(Line(arms, a, ctx.q[a], prev_p, p, prev_R, 0.0, v=0.015 * fc, R1=R, lim=lc, eased=True, cap=200, what="turned"))
            if not m.ok:
                m = JointMove(q, 0.0, v=min(0.19, 0.08 * fc), tol=0.02, cap=120, what="turn")
        else:
            v = 0.013 * fc
            same = np.allclose(R.numpy(), prev_R.numpy() if hasattr(prev_R, "numpy") else prev_R, atol=1e-4)
            # down to the release: quick, then slow for the last 4 cm
            m = _line(arms, a, ctx.q[a], prev_p, p, prev_R, 0.0, q, v=v, v_end=0.006 if name == "release" else None, eased=name in ("front", "over"),
                      R1=None if same else R, what=name, lim=lc)
        guard = _stall(ctx, a, also=slipped) if name == "release" else slipped
        if box_delivery and name == "release":
            guard = RISE.recording(guard, descent, ctx, a)
        why = yield from ctx.run({a: m}, name, until=guard)
        if why == "blocked":  # what it holds rests on something already: let go here
            ctx.note("carry: release blocked, letting go here")
            break
        if why:
            return why
        prev_p, prev_R = p, R
    half = 0.5 * calib.gap_of_reading(float(ctx.grip[a])) + 0.008
    yield from ctx.run({a: Grip(None, G.open_cmd(half), min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(4)
    # out the way it came: up to the entry height, back over the near wall to the front, then open
    names = ("entry", "front", "over") if any(w[0] == "front" for w in plan.way) else ("entry", "turned", "over")
    back = [w for w in plan.way if w[0] in names]
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    if back:
        top = np.array([p[0], p[1], max(p[2] + 0.03, back[0][1][2])])
        rise = _line(arms, a, ctx.q[a], p, top, plan.R1, G.open_cmd(half), back[0][3], v=0.014 * fe, what="rise", lim=le)
        if box_delivery:
            rise = RISE.checked_rise(ctx,a,rise,p,top,G.open_cmd(half),0.014*fe,le,descent)
        yield from ctx.run({a: rise}, "rise")
        for name, pw, Rw, qw in reversed(back):
            p, _ = arms.fk(a, ctx.q[a])
            p = p.numpy().astype(np.float64)
            pw = np.array([pw[0], pw[1], max(pw[2], p[2])])
            yield from ctx.run({a: _line(arms, a, ctx.q[a], p, pw, plan.R1, G.open_cmd(half), qw, v=0.016 * fe, what="out_" + name, lim=le)}, "out")
    else:
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.05]), plan.R1, G.open_cmd(half), 0.014 * fe, lim=min(0.09, 0.06 * fe), cap=40, what="rise")}, "rise")
    yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
    return None


def free_spot(box: Box, L, W, heading, others, near=(0.0, -0.16), margin=0.02):
    """The first of free_spots (nearest `near`), or None."""
    s = free_spots(box, L, W, heading, others, near, margin, first=True)
    return s[0] if s else None


def free_spots(box: Box, L, W, heading, others, near=(0.0, -0.16), margin=0.02, first=False):
    """Spots in front of the robot between the arms (both reach there) where a thing of L x W laid along `heading` fits clear of the
    other things' coarse points and of the box. Nearest `near` first. -> [xy] (only the first one when first=True)."""
    out = []
    eu, ev = axes(heading)
    P = others[:, :2] if others is not None and len(others) else np.zeros((0, 2))
    # [src:hand-set] (p_pack) the grid reaches x +-0.20 and y -0.28 (was +-0.12, -0.24): pack_rl found a free place in 56 of 101 'no relay
    # spot' cases; the nearer spots are still tried first, so only what the old grid could not place changes
    spots = [np.array([x, y]) for y in (-0.16, -0.12, -0.20, -0.24, -0.08, -0.28) for x in (0.0, 0.04, -0.04, 0.08, -0.08, 0.12, -0.12, 0.16, -0.16, 0.20, -0.20)]
    spots.sort(key=lambda p: float(np.linalg.norm(p - np.asarray(near))))
    bs, bt = axes(box.yaw)
    for p in spots:
        # the thing's footprint vs the box's (both rectangles, by their corners and centres)
        corners = [p + sx * 0.5 * L * eu + sy * 0.5 * W * ev for sx in (-1, 0, 1) for sy in (-1, 0, 1)]
        fb = [(c - box.centre) for c in corners]
        if any(abs(v @ bs) < 0.5 * box.length + 0.06 + margin and abs(v @ bt) < 0.5 * box.width + margin for v in fb):
            continue
        if len(P):
            q = P - p
            if ((np.abs(q @ eu) < 0.5 * L + margin) & (np.abs(q @ ev) < 0.5 * W + margin)).any():
                continue
        out.append(p)
        if first:
            break
    return out
