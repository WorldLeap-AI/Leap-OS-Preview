"""Skills: generator functions a script calls with `yield from skill(ctx, ...)`; ctx is the env's policy.Agent.

Perception: observe_pose (arms out of the head camera's view), see (SAM 3 on the head image), scene (everything on the table with coarse
shapes: monocular depth is used here, for the coarse first look only), inspect (move a wrist camera to known poses and intersect the
masks into a metric visual hull: the precise estimate). Manipulation: pick (grasp from the perceived shape, with slip/miss detection and
retry), go_home. Nothing here knows a task name, an asset or a layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

import numpy as np
import torch

from . import calib, grasp as G, objects as O, seg as S
from .cameras import Cam, finger_free_region, robot_mask
from .hull import View, view_elevation
from .motion import Chain, Grip, Hold, JointMove, Line, Path, line_or_move, safe_joint_move

WR = calib.WRIST_NAMES
TZ = calib.TABLE_Z
MONO = os.environ.get("RDSK_MONO", "da2")  # monocular depth model for the coarse first look ("" = none: height prior)


@dataclass
class Found:
    """Something seen in the head image."""

    score: float
    mask: np.ndarray
    prompt: str
    xy: np.ndarray  # where the mask's centre ray meets the table (2 cm up): coarse
    coarse: O.Estimate | None = None  # coarse shape (cone cut at the monocular / prior height)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------- jobs (run in worker threads; no agent state inside)


def _head_job(cam, rgb, prompts, consensus, exclude, kw):
    seg = S.segmenter()
    fn = S.consensus if consensus else S.candidates
    return fn(seg, cam, rgb, list(prompts), exclude=exclude, **kw)


def _scene_job(cam, rgb, exclude, prompts, mono_name, height_prior):
    """Everything on the table: masks for generic prompts, a metric depth map from the monocular model rescaled to the calibrated table
    (coarse), and a coarse shape per mask."""
    seg = S.segmenter()
    cands = S.candidates(seg, cam, rgb, list(prompts), threshold=0.15, exclude=exclude, max_area=90000)
    depth = None
    if mono_name:
        try:
            from . import depth as D

            raw = D.mono(mono_name).raw(rgb, cam)
            tm = D.bare_table_mask(cam, [c[1] for c in cands], exclude)
            if tm.sum() > 2000:
                a, b, _ = D.table_fit(raw, cam, tm)
                depth = a * raw + b
        except Exception as ex:  # the coarse look falls back to a height prior
            print(f"[skills] monocular depth unavailable: {ex!r}", flush=True)
    items = []
    for s, m, text, xy in cands:
        e = O.from_depth(cam, m, depth) if depth is not None else O.from_head(cam, m, height=height_prior)
        items.append(Found(float(s), m, text, np.asarray(xy), e))
    return items, depth


def _wrist_job(cam, rgb, prompts, region_pts, self_mask, name, generic=("object",)):
    """The object's mask in a wrist image: SAM 3 with the object's prompts (then generic ones), the candidate most inside the projection
    of the current 3D estimate; things standing nearer the camera and the robot's own fingers are 'unknown'. -> (View, info) or (None, info)."""
    seg = S.segmenter()
    texts = list(prompts) + [g for g in generic if g not in prompts]
    res = seg.many(rgb, texts, 0.1, 30)
    cands = []
    for text in texts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            m = m & ~self_mask if self_mask is not None else m
            if 30 <= m.sum() <= 150000:
                cands.append((float(s), m, text))
    region = O.cone_region(cam, region_pts, rgb.shape)
    info = {"n_cands": len(cands), "region_px": int(region.sum())}
    if region.sum() < 20:
        return None, info
    own = [c for c in cands if c[2] in prompts]
    k, inside = O.associate(own, region)
    pool = own
    if k is None:
        pool = [c for c in cands if c[2] not in prompts]
        k, inside = O.associate(pool, region, min_cover=0.15)
    if k is None:
        return None, info
    s, m, text = pool[k]
    unk = O.occluders(cam, S.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.8), m, self_mask)
    lab = lab_of(rgb, m)
    border = bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())
    info.update(sam=round(s, 3), inside=round(inside, 2), area=int(m.sum()), prompt=text, border=border, lab=None if lab is None else [round(float(x), 1) for x in lab])
    from .hull import up_cut

    top_cut = up_cut(cam, m, np.asarray(region_pts).mean(0)) if border else False
    info["top_cut"] = top_cut
    return View(cam, m, unk, dilate=2, name=name, unknown_near=0.07, truncated=border, top_cut=top_cut), info


def _hull_job(views, res, guess_height):
    return O.from_views(views, res=res, guess_height=guess_height)


_SELF = {}


def wrist_self_mask(ctx, arm):
    """The arm's own fingers in its wrist image: a calibrated image mask for the open hand (rdskills/data/wrist_self_open.npz, measured
    as the pixels that never change over many viewpoints), plus the projected finger boxes for the current opening."""
    if not _SELF:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "wrist_self_open.npz")
        if os.path.exists(p):
            z = np.load(p)
            _SELF.update({k: z[k].astype(bool) for k in z.files})
        else:
            _SELF["none"] = True
    cam = ctx.wrist_cam(arm)
    m = finger_free_region(cam, arm, ctx.rig, ctx.q[arm], float(ctx.grip[arm]))
    if WR[arm] in _SELF:
        m = m | _SELF[WR[arm]]
    return m


# ---------------------------------------------------------------------- perception skills


def observe_pose(ctx, settle=3, v=0.13):
    """Both arms to the observation pose (hands up and back): the head camera sees the whole table, the wrist cameras its far half."""
    qw = ctx.shell.q_wide
    ms = {a: JointMove(qw[a], float(ctx.tg[a]), v=v, tol=0.02, cap=60, what="observe") for a in (0, 1) if float((qw[a] - ctx.q[a]).abs().max()) > 0.02}
    yield from ctx.run(ms, "observe_pose")
    yield from ctx.steps(settle)


def see(ctx, prompts, consensus=False, threshold=0.1, min_area=40, max_area=60000, weights=None):
    """SAM 3 on the head image for the prompts. -> [Found] best first. The robot's own arms are masked out (robot model)."""
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    if all(float((ctx.q[a] - ctx.shell.q_wide[a]).abs().max()) < 0.06 for a in (0, 1)):
        ctx.mem["head_ref"] = rgb  # the scene with both arms out of the head camera's way: the reference for 'what changed since'
    kw = dict(threshold=threshold, min_area=min_area, max_area=max_area, weights=weights)
    cands = yield from ctx.call(_head_job, ctx.head, rgb, prompts, consensus, rm, kw)
    out = [Found(float(s), m, text, np.asarray(xy)) for s, m, text, xy in cands]
    for f in out:  # appearance, for grounding by colour words and for telling look-alikes apart
        hsv = S.median_hsv(rgb, f.mask)
        f.info.update(hsv=hsv, colour=S.colour_name(hsv), area_px=int(f.mask.sum()))
    ctx.note("see", list(prompts), [(f.prompt, round(f.score, 3), np.round(f.xy[:2], 3).tolist(), f.info.get("colour")) for f in out[:6]])
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": rgb, "found": out, "prompts": list(prompts)})
    return out


def scene(ctx, prompts=("object", "toy", "tool"), height_prior=0.08):
    """The coarse first look at everything on the table: [Found] with coarse shapes (monocular depth rescaled to the table, else a height
    prior). Stored in ctx.mem['scene'] / ['depth_head']; use obstacles_except() for the arm-clearance points."""
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    items, depth = yield from ctx.call(_scene_job, ctx.head, rgb, rm, prompts, MONO, height_prior)
    ctx.mem["scene"], ctx.mem["depth_head"] = items, depth
    ctx.note("scene", len(items), "mono" if depth is not None else "prior")
    return items


def _estimate_all_job(head, items, wrists, depth, res, guess_height):
    """Shapes of several things at once from the images at hand: each one's head mask plus its mask in every wrist image that shows
    it. items: [(mask, prompts)]; wrists: [(Cam, rgb, self_mask, name)]. One SAM 3 pass per wrist image for all prompts."""
    seg = S.segmenter()
    texts = []
    for _, prompts in items:
        texts += [p for p in prompts if p not in texts]
    if "object" not in texts:
        texts.append("object")
    per_wrist = []
    for cam, rgb, self_mask, name in wrists:
        res_w = seg.many(rgb, texts, 0.1, 30)
        cands = []
        for text in texts:
            sc, ms = res_w[text]
            for s_, m in zip(sc, ms):
                m = m & ~self_mask if self_mask is not None else m
                if 30 <= m.sum() <= 150000:
                    cands.append((float(s_), m, text))
        per_wrist.append((cam, cands, self_mask, name, rgb.shape))
    out = []
    for mask, prompts in items:
        h_mono = None
        if depth is not None:
            e0 = O.from_depth(head, mask, depth)
            h_mono = e0.height if e0.ok else None
        coarse = O.from_head(head, mask, height=min(0.25, h_mono + 0.03) if h_mono else 0.25, res=0.004)
        views = [View(head, mask, None, dilate=1, name="head")]
        if coarse.ok:
            for cam, cands, self_mask, name, shape in per_wrist:
                region = O.cone_region(cam, coarse.points, shape)
                if region.sum() < 20:
                    continue
                own = [c for c in cands if c[2] in prompts]
                k, _ = O.associate(own, region)
                pool = own
                if k is None:
                    pool = [c for c in cands if c[2] not in prompts]
                    k, _ = O.associate(pool, region, min_cover=0.15)
                if k is None:
                    continue
                m = pool[k][1]
                if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
                    continue  # cut by the image border: the silhouette is not the whole thing
                unk = O.occluders(cam, S.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.8), m, self_mask)
                views.append(View(cam, m, unk, dilate=2, name=name, unknown_near=0.07))
        if len(views) > 1:
            est = O.from_views(views, res=res, guess_height=h_mono or guess_height)
        else:
            est = O.from_head(head, mask, height=h_mono or guess_height)
            est.source = "head+mono" if h_mono else "head+prior"
        est.views = views
        est.info.update(n_views=len(views), h_mono=None if h_mono is None else round(h_mono, 4))
        out.append(est)
    return out


def estimate_all(ctx, founds, prompts=None, res=0.003, guess_height=0.05, use_wrists=False):
    """Shapes of many things in one go and with NO extra motion: for each Found (a head mask), the head cone cut at the height the
    monocular depth gives (call skills.scene first: it makes the depth map; without it the height is `guess_height`).
    Held-out accuracy of this cheap estimate (general_pickup clutter, 40 objects): centre 3.9 mm median (p90 11 mm), height 6 mm;
    flared or transparent things (bowls, glass) come out ~2 cm off: use inspect(..., looks=("low", "top")) on the ones that need it.
    use_wrists: also intersect with the wrist images as they are (the observation pose's far, shallow views): measured, it does not
    help (6.2 mm / 13 mm), so it is off. prompts: one list for all, or one list per Found (only used with use_wrists).
    -> [Estimate], same order; also stored in each Found.coarse."""
    if not founds:
        return []
    head = ctx.head
    per = [list(prompts) if prompts and isinstance(prompts[0], str) else (list(prompts[k]) if prompts else [f.prompt]) for k, f in enumerate(founds)]
    wrists = [(ctx.wrist_cam(a), ctx.rgb(WR[a]).copy(), wrist_self_mask(ctx, a), WR[a]) for a in (0, 1)] if use_wrists else []
    ests = yield from ctx.call(_estimate_all_job, head, [(f.mask, per[k]) for k, f in enumerate(founds)], wrists, ctx.mem.get("depth_head"), res, guess_height)
    for f, e in zip(founds, ests):
        f.coarse = e
    ctx.note("estimate_all", [(e.source, e.info.get("n_views"), round(e.height, 3), [round(e.centre[0], 3), round(e.centre[1], 3)]) for e in ests])
    return ests


def by_colour(founds, word):
    """The found things whose colour word (median hue of the head mask, seg.colour_name) is `word` ('grey' and 'gray' are the same)."""
    w = {"gray": "grey", "golden": "yellow", "gold": "yellow"}.get(word.lower(), word.lower())
    return [f for f in founds if f.info.get("colour") == w]


def obstacles_except(ctx, mask, max_pts=1500, min_h=0.008):
    """Arm-clearance points (N, 3) and a head-image mask of everything in ctx.mem['scene'] that is not `mask`'s object."""
    pts, other = [], np.zeros(calib.IMAGE_SHAPE, bool)
    for f in ctx.mem.get("scene", []):
        if mask is not None and (f.mask & mask).sum() > 0.3 * min(f.mask.sum(), mask.sum()):
            continue
        other |= f.mask
        if f.coarse is not None and f.coarse.ok and f.coarse.height > min_h:
            P = f.coarse.points
            pts.append(P[:: max(1, len(P) // 200)])
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(P) > max_pts:
        P = P[np.random.default_rng(0).choice(len(P), max_pts, replace=False)]
    return P, other


def coarse_of(ctx, mask, margin=0.03, prior=0.25):
    """Coarse shape of a head mask: its cone cut `margin` above the monocular-depth height (ctx.mem['depth_head']), else the whole cone."""
    depth = ctx.mem.get("depth_head")
    if depth is not None:
        e = O.from_depth(ctx.head, mask, depth)
        if e.ok:
            return O.from_head(ctx.head, mask, height=min(prior, e.height + margin), res=0.004), e.height
    return O.from_head(ctx.head, mask, height=prior, res=0.004), None


DROP_TOP_SHARE = 0.6  # [src:hand-set] see inspect(drop_bad_top): a correct top mask trims a hull's sides, not most of its height


def inspect(ctx, found: Found, prompts, looks=("low",), arm=None, res=0.0025, guess_height=0.05, v=0.13, park_other=True, only_arm=False,
            azims=None, keep_images=False, plan_h=None, drop_bad_top=False):
    """The precise multi-view estimate of one object: for each look ('low' = low oblique from the robot's side, 'top' = top-down,
    'side' = oblique from another azimuth) the arm on the object's side moves its wrist camera to a planned pose (clear of the table
    and of the other objects), the object's mask there is found by projecting the current estimate, and the head mask and all wrist
    masks are intersected into a visual hull (camera poses from FK x hand-eye). -> Estimate (or the coarse one if no look worked).
    azims: azimuths (deg) to try for the 'low' look, in order (0 = from the robot's side, positive = from the arm's outer side;
    default (0, 30, 60, -30, 90)): e.g. across a long thing's axis to see its height profile.
    keep_images: est.info["images"] = {look kind: the wrist RGB taken there} (to find details in the same image: holes, pins, print).
    plan_h: the height (m) the looks are planned for when the monocular depth gives none (default: a 6 cm thing; a low look planned for
    that stands so close to a tall thing that its top is out of the picture, and nothing then bounds the hull's top; from o2_pour).
    drop_bad_top: a top look whose mask cuts the hull to under DROP_TOP_SHARE of the height the side views had bounded disagrees with
    them (a wrong or partial mask from straight above: the hull is the intersection, so one short mask shortens everything): it is
    left out (from o2_pour)."""
    head = ctx.head
    coarse, h_mono = coarse_of(ctx, found.mask)
    if not coarse.ok:
        ctx.note("inspect: empty cone")
        return None
    obst, other = obstacles_except(ctx, found.mask)
    P = head.mask_points_on_plane(found.mask, TZ + (0.5 * h_mono if h_mono else 0.03))
    c = np.nanmedian(P, 0)
    # the looks are planned for how tall the thing seems (the monocular height runs 4-6 cm low on 18 cm bottles: a margin on top):
    # a low look aimed at mid-height from far enough to have the whole thing in the image, a top look from 14+ cm above its top
    h_plan = min(0.24, 1.3 * h_mono + 0.02) if h_mono else (plan_h or 0.06)
    target = np.array([c[0], c[1], TZ + min(0.11, 0.5 * h_plan)])
    d_low = max(0.26, 0.9 * h_plan + 0.14)
    up_top = max(0.0, h_plan - 2.0 * (target[2] - TZ)) + 0.5 * h_plan  # from the look-at point up to the thing's top
    # the top look has to hold the whole outline although the first aim can be 3 cm off (bowls): a wide thing is looked at from higher
    # (at 13 cm above the rim a 16 cm bowl is wider than the image, and a cut-off top view cannot give the outline)
    wide = float(max(coarse.size[0], coarse.size[1]))
    order = (arm, 1 - arm) if arm is not None else ((1, 0) if c[0] > 0 else (0, 1))
    if only_arm and arm is not None:  # inside ctx.parallel: this sub-script owns one arm and must not move the other
        order, park_other = (arm,), False
    hv = View(head, found.mask, None, dilate=1, name="head")
    views, est, info = [hv], None, {"looks": []}
    for kind in looks:
        plan = None
        for a in order:
            qn = ctx.q[a]
            if kind == "low":
                plan = ctx.rig.plan_look(a, target, qn, dists=(d_low, d_low - 0.04, d_low + 0.06), azims_deg=azims, obstacles=obst)
            elif kind == "top":
                aim, w = target, wide
                if est is not None and est.ok:  # an earlier look already gave a better centre and width than the first glance
                    aim, w = np.array([est.centre[0], est.centre[1], target[2]]), min(wide, float(max(est.size)) + 0.02)
                top_d = min(0.30, max(0.16, (0.5 * w + 0.03) * calib.WRIST_K[1] / 215.0))
                plan = ctx.rig.plan_top_look(a, aim, qn, heights=tuple(up_top + dh for dh in (top_d, top_d + 0.04, top_d - 0.03, top_d - 0.06, 0.13)), obstacles=obst)
            else:
                plan = ctx.rig.plan_look(a, target, qn, dists=(0.24, 0.3, 0.2), elevs_deg=(50.0, 60.0, 40.0), azims_deg=(60.0, 45.0, 90.0, -45.0, -60.0), obstacles=obst)
            if plan is not None:
                break
        if plan is None:
            info["looks"].append({"kind": kind, "plan": None})
            continue
        a = plan["arm"]
        ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], plan["q"], 1.0, via=ctx.shell.q_wide[a], v=v, tol=0.015, cap=45, what=f"look_{kind}", obstacles=obst)}
        o = 1 - a
        if park_other and float((ctx.q[o] - ctx.shell.q_wide[o]).abs().max()) > 0.05:  # the other arm out of the way, at the same time
            ms[o] = JointMove(ctx.shell.q_wide[o], float(ctx.tg[o]), v=v, tol=0.03, cap=60, what="park")
        yield from ctx.run(ms, f"look_{kind}")
        yield from ctx.steps(2)
        rgb = ctx.rgb(WR[a]).copy()
        cam = ctx.wrist_cam(a)
        region_pts = est.points if est is not None and est.ok else coarse.points
        view, vinfo = yield from ctx.call(_wrist_job, cam, rgb, list(prompts), region_pts, wrist_self_mask(ctx, a), kind)
        vinfo.update(kind=kind, arm=a, elev=plan["elev"], azim=plan["azim"], dist=plan["dist"])
        info["looks"].append(vinfo)
        if keep_images:
            info.setdefault("images", {})[kind] = rgb
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": view, "kind": kind, "arm": a})
        if view is None:
            continue
        views.append(view)
        prev = est
        est = yield from ctx.call(_hull_job, list(views), res, (1.25 * h_mono + 0.01) if h_mono else guess_height)
        if (drop_bad_top and kind == "top" and prev is not None and prev.ok and prev.height_seen >= 0.5
                and (not est.ok or est.height < DROP_TOP_SHARE * prev.height)):
            vinfo["dropped"] = {"height_with": round(float(est.height), 4) if est.ok else None, "height_without": round(float(prev.height), 4)}
            views.pop()
            est = prev
    if est is not None and est.ok and len(views) > 1:
        # the wrist masks are found by projecting the first glance; a wrong association gives a hull that has little to do with the
        # thing (held-out stack_blocks_by_language: 147 mm tall, 64 mm off, taken for a precise estimate). A hull far from the first
        # glance's place or far taller than what the looks were planned for is not trusted: the first glance is returned, marked.
        off = float(np.hypot(est.centre[0] - c[0], est.centre[1] - c[1]))
        if off > 0.05 + 0.25 * wide or est.height > h_plan + 0.07:
            info["suspect"] = {"off_mm": round(1000 * off, 1), "height": round(est.height, 4), "planned_for": round(h_plan, 4)}
            est = None
    if est is None or not est.ok:  # no wrist view: the coarse estimate at the monocular height (or the prior)
        est = O.from_head(head, found.mask, height=h_mono if h_mono else guess_height)
        est.source = "head+mono" if h_mono else "head+prior"
    est.views = list(views)  # the masks and cameras the estimate was built from (for planar footprints, re-use by the caller)
    info.update(source=est.source, n_views=len(views), height=round(est.height, 4), seen=round(est.height_seen, 2), h_mono=None if h_mono is None else round(h_mono, 4),
                rect=[round(est.centre[0], 4), round(est.centre[1], 4), round(est.size[0], 4), round(est.size[1], 4), round(math.degrees(est.yaw), 1)])
    est.info.update(info)
    ctx.note("inspect", {k: v for k, v in info.items() if k != "images"})
    if ctx.shell.hook:
        ctx.shell.hook("estimate", ctx, {"est": est, "found": found})
    return est


# ---------------------------------------------------------------------- manipulation skills


@dataclass
class Held:
    arm: int
    plan: G.PickPlan
    est: O.Estimate
    reading: float
    tries: int
    lost: bool = False  # set by transport when the gripper reading says the object left the hand on the way
    touch: tuple | None = None  # set by transport(touch_floor=): (why it stopped, the object's bottom height there)
    info_fit: dict | None = None  # set by handover.refit: how the thing was found to have turned in the hand
    lay: np.ndarray | None = None  # head-image pixels the thing covered where it was picked up (for 'what changed since' silhouettes)


SLIP_READ, HELD_READ, EMPTY_READ = 0.03, 0.06, 0.006  # a 3 mm bowl wall reads 0.012-0.023, an empty hand 0.000-0.003 (held-out stack_bowls)


def _close_mask_job(cam, rgb, prompts, region_pts, self_mask, generic=("object",)):
    """The object's mask in a wrist image taken from a few cm away, where it can fill most of the picture (so no upper limit on its
    size, unlike _wrist_job): of the SAM 3 candidates for the object's prompts (then generic ones), the one that covers most of
    the projection of the current 3D estimate while lying mostly inside it. -> (mask or None, info)."""
    seg = S.segmenter()
    texts = list(prompts) + [g for g in generic if g not in prompts]
    res = seg.many(rgb, texts, 0.1, 30)
    region = O.cone_region(cam, region_pts, rgb.shape)
    info = {"region_px": int(region.sum()), "n_cands": 0}
    if region.sum() < 200:
        return None, info
    best = None
    for text in texts:
        sc, ms = res[text]
        for s_, m in zip(sc, ms):
            m = m & ~self_mask if self_mask is not None else m
            if m.sum() < 200:
                continue
            info["n_cands"] += 1
            inter = float((m & region).sum())
            cover, inside = inter / float(region.sum()), inter / float(m.sum())
            if cover < 0.3 or inside < 0.5:
                continue
            val = cover * inside + (0.2 if text in prompts else 0.0)
            if best is None or val > best[0]:
                best = (val, m, float(s_), cover, inside)
        if best is not None and text in prompts and text == list(prompts)[-1]:
            break  # the object's own prompts found it: the generic ones are not needed
    if best is None:
        return None, info
    info.update(sam=round(best[2], 3), cover=round(best[3], 2), inside=round(best[4], 2))
    return best[1], info


def side_centre(ctx, arm, est, plan, prompts, max_shift=0.03):
    """At the pre-grasp of a SIDE grasp: how far the hand must shift sideways for the object to be midway between its fingers, from
    this hand's own wrist camera (an active wrist look). The object's mask in the wrist image is cut by the vertical plane through the
    planned grasp point square to the approach; the middle of what lies within 1.5 cm of the grasp height, measured along the closing
    axis, is where the object's axis is (for anything symmetric about its axis). -> shift (3,) in the env frame, or None when the look
    shows nothing usable (no mask, the object cut off by the image edge, or an implausible shift)."""
    yield from ctx.steps(2)
    rgb = ctx.rgb(WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    mask, info = yield from ctx.call(_close_mask_job, cam, rgb, list(prompts), est.points, wrist_self_mask(ctx, arm))
    if ctx.shell.hook:  # development: keep the image (and the mask, if any) of this look
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None if mask is None else View(cam, mask, None), "kind": "centre", "arm": arm})
    if mask is None:
        ctx.note("side centre: object not found in the wrist image", info)
        return None
    R = np.asarray(plan.R.cpu().numpy() if hasattr(plan.R, "cpu") else plan.R, dtype=np.float64)
    ah = np.array([R[0, 0], R[1, 0], 0.0])
    ah /= np.linalg.norm(ah)
    u = np.array([-ah[1], ah[0], 0.0])
    c = np.asarray(plan.pos, dtype=np.float64)
    vs, us = np.nonzero(mask)
    rays = cam.rays(us + 0.5, vs + 0.5)
    den = rays @ ah
    ok = den > 1e-3
    t = ((c - cam.pos) @ ah) / np.where(ok, den, 1.0)
    X = cam.pos + t[:, None] * rays
    band = ok & (t > 0.02) & (np.abs(X[:, 2] - c[2]) < 0.015)
    if band.sum() < 30:
        ctx.note("side centre: nothing at the grasp height", int(band.sum()))
        return None
    if us[band].min() <= 2 or us[band].max() >= rgb.shape[1] - 3:
        ctx.note("side centre: the object is cut off by the image edge")
        return None
    lat = (X[band] - c) @ u
    lo, hi = float(np.percentile(lat, 1)), float(np.percentile(lat, 99))
    delta = 0.5 * (lo + hi)
    ctx.note("side centre", {"shift_mm": round(1000 * delta, 1), "width_mm": round(1000 * (hi - lo), 1), "sam": info.get("sam")})
    if abs(delta) > max_shift:
        return None
    return u * delta


def _min_clear(arms, a, Q, obst):
    """Smallest distance (m) between the arm's body model (hand, wrist camera, links from the elbow on; radii subtracted) and obstacle
    points, over joint configurations Q (B, 6); the table counts as an obstacle too."""
    P, rad = arms.body(a, Q)
    d = (torch.cdist(P, obst[None].expand(P.shape[0], -1, -1)) - rad[None, :, None]).amin(-1)
    tz = P[..., 2] - rad - calib.TABLE_Z
    return float(torch.minimum(d, tz + 0.02).min())  # the table: 2 cm less margin than the obstacles (the hand works near it)


def _leg_clear(arms, a, q0, q1, obst, step=0.02):
    """Min clearance along the straight joint-space move q0 -> q1 (what JointMove follows), sampled every `step` rad."""
    q0, q1 = torch.as_tensor(q0, dtype=torch.float32), torch.as_tensor(q1, dtype=torch.float32)
    n = max(2, int(math.ceil(float((q1 - q0).abs().max()) / step)))
    f = torch.linspace(0.0, 1.0, n + 1)[1:, None]
    return _min_clear(arms, a, q0 + (q1 - q0) * f, obst)


BACK_D = 0.10  # [src:hand-set] the 'back' route comes in to the hover from this far behind it along the approach
LIFT_D = 0.10  # [src:hand-set] the 'lift' route first raises the hand this far from where it is


def _safe_route(arms, a, q_now, plan, q_wide, spec):
    """A way for the open hand from q_now to the pre-grasp of a SIDE grasp that keeps the arm's body clear of the obstacles (the thing
    to be grasped and its neighbours, as measured): to a hover straight above the pre-grasp (preferably above the thing's top, then
    nothing passes beside it on the way in), by a straight joint move, through the high 'wide' pose, or through a point straight above
    the hover; then straight down to the pre-grasp. Every leg is checked densely against the body model.
    -> {"joints": [q...], "hover": xyz, "min": clearance, "clear": bool, "info"} or None (no hover reachable)."""
    obst = torch.as_tensor(np.asarray(spec["obstacles"]), dtype=torch.float32)
    margin = float(spec.get("margin", 0.012))
    soft = spec.get("soft")
    soft = torch.as_tensor(np.asarray(soft), dtype=torch.float32) if soft is not None and len(soft) else None
    m_soft = float(spec.get("soft_margin", 0.0))

    def score(Q_or_legs, legs=False):
        """Clearance score of joint configurations (or of straight joint legs): the worst of (hard clearance - margin) and
        (soft clearance - soft margin); >= 0 is clear."""
        if legs:
            c, q0 = 1.0, q_now
            for q1 in Q_or_legs:
                c = min(c, _leg_clear(arms, a, q0, q1, obst) - margin)
                if soft is not None:
                    c = min(c, _leg_clear(arms, a, q0, q1, soft) - m_soft)
                q0 = q1
            return c
        c = _min_clear(arms, a, Q_or_legs, obst) - margin
        if soft is not None:
            c = min(c, _min_clear(arms, a, Q_or_legs, soft) - m_soft)
        return c

    c_in = 1.0
    if soft is not None:  # the straight way in from the pre-grasp to the grasp: only the other things count (the hand closes on the thing)
        inl = Line(arms, a, plan.q_pre, plan.pre, plan.pos, plan.R, 1.0, v=0.012, lim=0.08, cap=0)
        if inl.ok:
            c_in = _min_clear(arms, a, torch.stack(inl.traj), soft) - m_soft
    pre = np.asarray(plan.pre, dtype=np.float64)
    top = float(spec["top"])
    q_now = torch.as_tensor(q_now, dtype=torch.float32)
    heights = []
    for hz in (max(pre[2] + 0.10, top + float(spec.get("above", 0.045))), max(pre[2] + 0.10, top + 0.02), pre[2] + 0.10, pre[2] + 0.06,
               pre[2] + 0.03, None):  # None: no hover, straight to the pre-grasp
        if hz is None or all(h is not None and abs(hz - h) > 0.01 for h in heights):
            heights.append(hz)
    best = None
    # the hand straight up from where it is now (its rotation kept): out of the way before it turns towards the hover
    p_now, R_now = arms.fk(a, q_now)
    q_up, ok_up = arms.solve(a, tuple(p_now.numpy().astype(np.float64) + np.array([0.0, 0.0, LIFT_D])), R_now, q_now, seeds=8, iters=40)
    if not ok_up or float((q_up - q_now).abs().max()) > 1.0:
        q_up = None
    for hz in heights:
        if hz is None:
            hover, qh = None, torch.as_tensor(plan.q_pre, dtype=torch.float32)
            c_down = min(score(qh[None]), c_in)
        else:
            hover = np.array([pre[0], pre[1], hz])
            qh, ok = arms.solve(a, tuple(hover), plan.R, plan.q_pre, seeds=16, iters=50)
            if not ok or float((qh - plan.q_pre).abs().max()) > 1.2:
                continue
            down = Line(arms, a, qh, hover, pre, plan.R, 1.0, v=0.02, lim=0.08, cap=0)
            if not down.ok:
                continue
            c_down = min(score(torch.stack(down.traj)), c_in)
        routes = [("direct", [qh]), ("wide", [q_wide, qh])]
        if hz is None:
            hover = None
            routes = [("pre_direct", [qh]), ("pre_wide", [q_wide, qh])]
        up = (hover if hover is not None else pre) + np.array([0.0, 0.0, 0.10])
        qu, oku = arms.solve(a, tuple(up), plan.R, qh, seeds=8, iters=40)
        if oku and float((qu - qh).abs().max()) < 1.0:
            routes.append(("above", [qu, qh]))
        # in to the hover from further back along the approach (a short, nearly straight last leg on the hover's own side)
        ah = np.asarray(plan.R[:, 0].cpu().numpy() if hasattr(plan.R, "cpu") else plan.R[:, 0], dtype=np.float64)
        ah = np.array([ah[0], ah[1], 0.0]) / max(float(np.hypot(ah[0], ah[1])), 1e-9)
        qb, okb = arms.solve(a, tuple((hover if hover is not None else pre) - BACK_D * ah), plan.R, qh, seeds=8, iters=40)
        okb = okb and float((qb - qh).abs().max()) < 1.0
        if okb:
            routes += [("back", [qb, qh]), ("wide_back", [q_wide, qb, qh])]
        if q_up is not None:
            routes.append(("lift", [q_up, qh]))
            if okb:
                routes.append(("lift_back", [q_up, qb, qh]))
        for name, joints in routes:
            c = min(c_down, score(joints, legs=True))
            cand = {"joints": joints, "hover": hover, "min": c, "clear": c >= 0.0,
                    "info": {"route": name, "hover_z": None if hz is None else round(float(hz), 3), "score_mm": round(1000 * c, 1),
                             "down_mm": round(1000 * c_down, 1), "in_mm": round(1000 * c_in, 1), "soft": 0 if soft is None else int(len(soft))}}
            if cand["clear"]:
                return cand
            if best is None or c > best["min"]:
                best = cand
    return best


def pick(ctx, est: O.Estimate, arm=None, lift=0.15, retries=1, retry_by=None, cands=None, other_mask=None, obstacles=None, close=0.0,
         v_move=0.13, v_down=0.012, v_end=0.005, v_lift=0.010, lim_empty=0.08, lim_held=0.05, reach=None, pre_d=0.08, relook=None, regrasp=None,
         relook_on=("missed", "slipped"), only_arm=False, centre_width=None, flips=(0.0, math.pi), max_extra=None, centre_look=None,
         approach_clear=None):
    """Grasp the object of `est` and lift it by `lift` m. Grasps come from the perceived shape (grasp.candidates) unless `cands` is given;
    the hand goes to a pre-grasp along the approach, straight down, closes, squeezes and lifts straight up. The gripper reading (it
    follows the real finger position) falling to ~0 = missed or slipped: open, back up, another grasp (not like those tried).
    centre_width: for things that roll (eggs, cylinders, balls) - their width across the fingers (m): the hand first closes slowly to
    just wider than that, which pushes the thing to the middle between the fingers, then closes fully (closing straight to 0 saturates
    both finger drives and leaves it where the first finger touched it; from acct2-fill_egg_holder).
    max_extra: if the fingers stop more than this (m) wider than the grasp's planned width, something else is between them too (a
    neighbour standing 1 cm away): open and take another grasp (from acct2-stack_blocks; e.g. 0.014).
    centre_look: SAM 3 prompts for the object. For SIDE grasps only: at the pre-grasp the hand's own wrist camera looks at the object
    and the hand shifts sideways until the object is midway between the fingers, before it goes in (side_centre). For things only
    a few mm narrower than the open hand (a bottle 8.3 cm wide in an 8.9 cm hand: the hull's axis is 2-5 mm off, and a finger that
    touches such a thing on the way in pushes it over; held-out pour_liquid: 4 of 8 side grasps closed on nothing).
    approach_clear: for SIDE grasps, {"obstacles": points (N, 3), "top": z of the thing's top, "margin": m, "alts": n, "soft": points (M, 3)
    of other things (coarse shapes), "soft_margin": m} - the open hand
    goes to the pre-grasp along a route checked densely against the body model (_safe_route); when the planned grasp has no clear
    route, up to `alts` other grasps are planned and the one with the clearest route is taken (from o2_pour: the unchecked second leg
    of safe_joint_move's detour swept the fingertips or the wrist camera through a bottle).
    -> Held (the arm holds the object at the lift pose) or None."""
    arms = ctx.arms
    if cands is None:
        cands = yield from ctx.call(G.candidates, est, pool="cpu")
    used, tries = [], 0
    while True:
        order = (arm, 1 - arm) if arm is not None else ((1, 0) if est.centre[0] > 0 else (0, 1))
        if only_arm and arm is not None:
            order = (arm,)
        plan = yield from ctx.call(G.plan_pick, arms, cands, ctx.q.clone(), order, tuple(used), lift=lift, cam=ctx.head, other_mask=other_mask, obstacles=obstacles,
                                   reach=reach, pre_d=pre_d, flips=flips, pool="cpu")
        if plan is None:
            ctx.note("pick: no reachable grasp", len(cands), "candidates")
            return None
        route = None
        if approach_clear is not None and plan.g.side:
            route = yield from ctx.call(_safe_route, arms, plan.arm, ctx.q[plan.arm].clone(), plan, ctx.shell.q_wide[plan.arm], approach_clear, pool="cpu")
            more = list(used) + [(plan.g.pos, plan.g.ang)]
            for _ in range(int(approach_clear.get("alts", 3))):
                if route is not None and route["clear"]:
                    break
                p2 = yield from ctx.call(G.plan_pick, arms, cands, ctx.q.clone(), order, tuple(more), lift=lift, cam=ctx.head, other_mask=other_mask,
                                         obstacles=obstacles, reach=reach, pre_d=pre_d, flips=flips, pool="cpu")
                if p2 is None:
                    break
                more.append((p2.g.pos, p2.g.ang))
                r2 = yield from ctx.call(_safe_route, arms, p2.arm, ctx.q[p2.arm].clone(), p2, ctx.shell.q_wide[p2.arm], approach_clear, pool="cpu")
                if r2 is not None and (route is None or r2["min"] > route["min"]):
                    plan, route = p2, r2
        a, g = plan.arm, plan.g
        used.append((g.pos, g.ang))
        tries += 1
        ctx.note("pick plan", plan.info)
        oc = G.open_cmd(g.half)
        if route is not None:
            ctx.note("approach", route["info"])
            joints = route["joints"]
            name = "to_hover" if route["hover"] is not None else "to_pre"
            legs = [JointMove(qj, oc, v=v_move, tol=0.05 if k + 1 < len(joints) else 0.02, cap=70, what=name) for k, qj in enumerate(joints)]
            yield from ctx.run({a: Chain(legs, what=name) if len(legs) > 1 else legs[0]}, name)
            if route["hover"] is not None:
                yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], route["hover"], plan.pre, plan.R, oc, plan.q_pre, v=0.02, lim=lim_empty, cap=40,
                                                    what="hover_down")}, "hover_down")
        elif plan.q_hover is not None:
            yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], plan.q_hover, oc, via=ctx.shell.q_wide[a], v=v_move, tol=0.02, cap=70, what="to_hover", obstacles=obstacles, obstacle_margin=0.01)},
                               "to_hover")
            yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.hover, plan.pre, plan.R, oc, plan.q_pre, v=v_down, lim=lim_empty, cap=30, what="hover_down")}, "hover_down")
        else:
            yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], plan.q_pre, oc, via=ctx.shell.q_wide[a], v=v_move, tol=0.02, cap=70, what="to_pre", obstacles=obstacles, obstacle_margin=0.01)},
                               "to_pre")
        p_pre, p_pos, q_pos = plan.pre, plan.pos, plan.q
        if centre_look is not None and g.side:
            shift = yield from side_centre(ctx, a, est, plan, list(centre_look))
            if shift is not None and float(np.linalg.norm(shift)) > 5e-4:
                q2, ok2 = arms.follow(a, torch.tensor(plan.pos + shift, dtype=torch.float32), plan.R, plan.q, iters=40)
                if ok2:
                    yield from ctx.run({a: Line(arms, a, ctx.q[a], plan.pre, plan.pre + shift, plan.R, oc, 0.004, cap=6, what="centre_shift")}, "centre_shift")
                    p_pre, p_pos, q_pos = plan.pre + shift, plan.pos + shift, q2
        yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], p_pre, p_pos, plan.R, oc, q_pos, v=v_down, lim=lim_empty, v_end=v_end, end_len=0.02,
                                            settle_tol=0.01, cap=40, what="down")}, "down")
        if centre_width is not None:
            yield from ctx.run({a: Grip(None, min(1.0, max(0.0, calib.reading_for(centre_width + 0.004))), min_t=3, cap=14, ramp=0.08, what="centre")}, "centre")
        yield from ctx.run({a: Grip(None, close, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
        yield from ctx.run({a: Hold(None, close, n=3, what="squeeze")}, "squeeze")
        ref = float(ctx.grip[a])
        why = None
        thin = g.cw <= 0.012  # a wall or a sheet between the fingers reads 0.03-0.08; nothing at all reads < 0.01 (stack_bowls held-out)
        if ref < (EMPTY_READ if thin else SLIP_READ):
            why = "missed"
        elif max_extra is not None and calib.gap_of_reading(ref) > g.cw + max_extra:
            why = "extra"
        else:
            def slipped(ref=ref, a=a, thin=thin):
                r = float(ctx.grip[a])
                if thin:
                    return "slipped" if r < EMPTY_READ else None
                return "slipped" if ref > HELD_READ and r < SLIP_READ else None

            why = yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pos, plan.lift, plan.R, close, plan.q_lift, v=v_lift, lim=lim_held, cap=60, what="lift")},
                                     "lift", until=slipped)
        if not why:
            ctx.note("pick: holding", round(float(ctx.grip[a]), 3), "tries", tries)
            return Held(a, plan, est, float(ctx.grip[a]), tries)
        ctx.note("pick:", why, round(float(ctx.grip[a]), 3))
        # open, back up along world z, and try another grasp
        p, R = arms.fk(a, ctx.q[a])
        p = p.numpy().astype(np.float64)
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.012, cap=12, what="up")}, "up")
        if tries > retries or (retry_by is not None and ctx.t > retry_by):
            return None
        if relook is not None and why in relook_on:  # the failed try may have moved the object: look where it is now, plan the next grasp there
            est2, rinfo = yield from track_estimate(ctx, est, a, relook)
            if rinfo.get("moved_mm") is not None and (rinfo["moved_mm"] > 3.0 or abs(rinfo["turned_deg"]) > 4.0):
                est = est2
                cands = regrasp(est) if regrasp is not None else (yield from ctx.call(G.candidates, est, pool="cpu"))
                used = []


def _rz(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def tcp_for(held: Held, target_xy, bottom_z, ref_xy=None, dyaw=0.0):
    """TCP position that puts the held object's reference point (default: its footprint centre when grasped) over target_xy with its
    bottom at bottom_z, the object turned by dyaw about the vertical from how it stood when grasped (the hand turns with it; the object
    is assumed not to move in the fingers)."""
    ref = np.asarray(held.est.centre if ref_xy is None else ref_xy, dtype=np.float64)
    off = _rz(dyaw)[:2, :2] @ (held.plan.pos[:2] - ref)
    return np.array([target_xy[0] + off[0], target_xy[1] + off[1], bottom_z + (held.plan.pos[2] - held.est.table_z)])


def lower_until_contact(ctx, arm, R, floor_z, grip, v=0.003, lag=0.003, read_tol=0.04, what="lower_touch", use_reading=True):
    """Lower the hand straight down (slowly) until what it holds meets something, or the TCP reaches floor_z. Contact = the arm falls
    `lag` m further behind its command than it did in free motion at the start of the descent (joint encoders: a real arm has them),
    or the gripper reading changes by `read_tol` (the thing was pushed along the fingers; use_reading=False: not this - a thing
    that hangs askew in a pinch touches with its low side first and turns in the fingers while the hand goes on down, which is what
    seats it level; only the arm being held up ends that). -> (why: 'held up' | 'shifted' | None = reached the floor, the TCP height
    where it stopped).
    A thing held upright between the fingers often slides up in them when its end meets something, instead of holding the arm up
    (the grip force restarts from zero every control step): neither sign then fires, so floor_z must itself be a safe depth (from
    acct2-insert_key: the key at the bottom of the keyhole read 'free' all the way)."""
    arms = ctx.arms
    p, _ = arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    if p[2] <= floor_z + 1e-4:
        return None, float(p[2])
    m = Line(arms, arm, ctx.q[arm], p, np.array([p[0], p[1], floor_z]), R, grip, v=v, lim=0.03, cap=int((p[2] - floor_z) / v) + 12, what=what)
    free, reads, odd = [], [], [0]

    def touched():
        pc, _ = arms.fk(arm, ctx.tq[arm])
        pa, _ = arms.fk(arm, ctx.q[arm])
        d = float(pa[2] - pc[2])  # how far the hand is above where it was told to be
        r = float(ctx.grip[arm])
        if len(free) < 4:
            free.append(d)
            reads.append(r)
            return None
        if d > max(free) + lag:
            return "held up"
        # the reading wanders while the hand moves (0.07-0.17 on a thick bowl wall): only a change well beyond that, twice in a row
        r0 = float(np.median(reads))
        odd[0] = odd[0] + 1 if abs(r - r0) > max(read_tol, 0.6 * r0, 2.0 * float(np.ptp(reads))) else 0
        return "shifted" if use_reading and odd[0] >= 2 else None

    why = yield from ctx.run({arm: m}, what, until=touched)
    pa, _ = arms.fk(arm, ctx.q[arm])
    if why:  # stop pushing: hold where the hand is now
        ctx.tq[arm] = ctx.q[arm].clone()
    ctx.note(what, why, round(float(pa[2]), 4), "floor", round(float(floor_z), 4))
    return why, float(pa[2])


def transport(ctx, held: Held, target_xy, carry_bottom, release_bottom, ref_xy=None, release_cmd=1.0, settle=4, rise=0.055, v=0.009, v_down=0.008,
              lim=0.035, close=0.0, dyaw=0.0, touch_floor=None, open_after=True, touch_reading=True, let_go=True, turn=None):
    """Carry the held object to above target_xy at a bottom height of carry_bottom (straight up, straight across, slow and eased: a fast
    wrist flings what the hand holds), lower it until its bottom is at release_bottom, open the hand to release_cmd, wait, rise, open fully.
    dyaw: also turn the object by this angle about the vertical on the way (oriented placing: the pose it is put down in is its pose
    when grasped moved to target_xy and turned by dyaw). -> True if every leg could be followed by the IK.
    The gripper reading is watched on the way: if it falls to 'empty' the object has slipped out; the hand stops where it is, opens,
    held.lost is set and False is returned (the script should look for the object again).
    touch_floor: after the lowering to release_bottom, keep lowering slowly until the object meets what it is put on or into
    (lower_until_contact), at most until its bottom is at touch_floor: for places whose exact height is not known (a bowl inside a
    bowl). held.touch = (why, the object's bottom height when the hand stopped).
    let_go=False: stop after the lowering, still holding (to keep a thing in place while the other hand works on or into it).
    turn: a rotation (3x3, env frame) the hand makes about its TCP on the way, positions unchanged (to bring a thing that sags in
    the fingers level again before it is put down: turn = the opposite of the measured sag, handover.refit(about=...)).
    rise=None: rise until the fingertips are 2 cm above the object's top (from its measured height) before anything moves sideways.
    open_after=False: the hand keeps the release opening after rising (opening fully next to close neighbours knocks them over)."""
    a, R, arms = held.arm, held.plan.R, ctx.arms
    thin = held.plan.g.cw <= 0.012
    had = float(ctx.grip[a]) >= (EMPTY_READ if thin else SLIP_READ)  # only a hand that reads 'holding' now can report a slip

    def slipped():
        return "slipped" if had and float(ctx.grip[a]) < (EMPTY_READ if thin else 0.5 * SLIP_READ) else None

    R1 = None
    if abs(dyaw) > 1e-4:
        R1 = torch.tensor(_rz(dyaw) @ np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64), dtype=torch.float32)
    elif turn is not None:
        R1 = torch.tensor(np.asarray(turn, dtype=np.float64) @ np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64), dtype=torch.float32)
    Rt = R if R1 is None else R1
    p0, _ = arms.fk(a, ctx.q[a])
    p0 = p0.numpy().astype(np.float64)
    over = tcp_for(held, target_xy, carry_bottom, ref_xy, dyaw)
    up = np.array([p0[0], p0[1], max(p0[2], over[2])])
    over[2] = up[2]
    rel = tcp_for(held, target_xy, release_bottom, ref_xy, dyaw)
    ok = True
    for name, pa, pb, vv, Ra, Rb in (("carry_up", p0, up, v, R, None), ("carry", up, over, v, R, R1), ("lower", over, rel, v_down, Rt, None)):
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        # cap 0: when the path has been played out, at most 10 more steps for the arm to settle (a thing pressing on a container's
        # wall never settles: with cap=200 the lowering then waited 200 steps; acct2-classify_objects_by_language R8)
        m = Line(arms, a, ctx.q[a], pa, pb, Ra, close, v=vv, R1=Rb, lim=lim, eased=name == "carry", cap=0, what=name)
        if not m.ok:
            qf, okf = arms.solve(a, tuple(pb), Rt if name != "carry_up" else R, ctx.q[a], seeds=24, iters=60)
            ok &= bool(okf)
            m = JointMove(qf, close, v=lim, tol=0.02, cap=120, what=name + "_joint")
        why = yield from ctx.run({a: m}, name, until=slipped)
        if why:
            ctx.note("transport: slipped during", name, round(float(ctx.grip[a]), 3))
            held.lost = True
            yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
            return False
    if touch_floor is not None:
        floor_tcp = tcp_for(held, target_xy, touch_floor, ref_xy, dyaw)[2]
        why, z = yield from lower_until_contact(ctx, a, Rt, floor_tcp, close, use_reading=touch_reading)
        held.touch = (why, z - (held.plan.pos[2] - held.est.table_z))
    if not let_go:
        return ok
    yield from ctx.run({a: Grip(None, release_cmd, min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(settle)
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    if rise is None:  # the fingertips (TIP below the TCP) 2 cm above the object's top
        rise = max(0.03, float(held.est.height) - (held.plan.pos[2] - held.est.table_z) + calib.TIP + 0.02)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, rise]), Rt, release_cmd, 0.012, cap=int(rise / 0.012) + 14, what="rise")}, "rise")
    if open_after:
        yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
    return ok


def _in_hand_job(cam, rgb, prompts, region, self_mask):
    seg = S.segmenter()
    res = seg.many(rgb, list(prompts), 0.15, 40)
    best = 0.0
    for text in prompts:
        sc, ms = res[text]
        for s_, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            if m.sum() < 40:
                continue
            best = max(best, float((m & region).sum()) / max(1.0, float(region.sum())))
    return best


def in_hand(ctx, arm, prompts=("object",), min_share=0.25):
    """Is something between `arm`'s fingers? A look with the arm's own wrist camera (no motion, one SAM 3 call): the share of the image
    zone between and just beyond the fingertips that a mask for `prompts` covers. Complements the gripper reading (which says how
    wide the fingers stopped). -> (bool, share)."""
    import cv2

    cam = ctx.wrist_cam(arm)
    T = ctx.arms.fk_T(arm, ctx.q[arm])
    a, u, z = T[:3, 0], T[:3, 1], T[:3, 2]
    pts = np.array([T[:3, 3] + a * da + u * du + z * dz for da in (-0.015, 0.045) for du in (-0.02, 0.02) for dz in (-0.02, 0.02)])
    uu, vv, d = cam.project(pts)
    region = np.zeros((cam.H, cam.W), np.uint8)
    if (d > 0.01).all():
        cv2.fillConvexPoly(region, np.round(cv2.convexHull(np.stack((uu, vv), 1).astype(np.float32))).astype(np.int32), 1)
    region = region.astype(bool)
    if region.sum() < 50:
        return False, 0.0
    share = yield from ctx.call(_in_hand_job, cam, ctx.rgb(WR[arm]).copy(), list(prompts), region, finger_free_region(cam, arm, ctx.rig, ctx.q[arm], float(ctx.grip[arm])))
    ctx.note("in_hand", arm, round(share, 2))
    return share >= min_share, share


def retreat(ctx, arm, grip=1.0, v=0.13):
    """One arm back to the observation pose (out of the head camera's view and of the other arm's way)."""
    yield from ctx.run({arm: JointMove(ctx.shell.q_wide[arm], grip, v=v, tol=0.03, cap=60, what="retreat")}, "retreat")


def release(ctx, arm, opening=1.0, up=0.05):
    """Open the hand and rise."""
    yield from ctx.run({arm: Grip(None, opening, min_t=3, cap=10, ramp=0.25, what="open")}, "open")
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, up]), R, opening, 0.012, cap=20, what="rise")}, "rise")


def run_stroke(ctx, stroke):
    """Run a planned push stroke (push.plan_stroke): the other arm out of the way, above the start, down, push, up."""
    a = stroke.arm
    other = 1 - a
    ms = {a: JointMove(stroke.q_above, stroke.grip, v=0.18, tol=0.02, cap=50, what="push_above")}
    if float((ctx.q[other] - ctx.shell.q_wide[other]).abs().max()) > 0.05:
        ms[other] = JointMove(ctx.shell.q_wide[other], 1.0, v=0.13, tol=0.03, cap=60, what="retreat")
    yield from ctx.run(ms, "push_above")
    yield from ctx.run({a: Path(stroke.traj, stroke.grip, settle_tol=0.02, cap=4, what=stroke.kind)}, stroke.kind)


def lab_of(rgb, mask):
    """Median CIELAB colour of the masked pixels (OpenCV 8-bit Lab), or None."""
    import cv2

    if mask is None or mask.sum() < 20:
        return None
    return np.median(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)[mask].astype(np.float32), 0)


SAME_COLOUR = 30.0  # lab_dist under this: the same thing seen again (a red block and its grey target pad are ~60 apart)


def lab_dist(lab, lab_ref):
    """Distance between two median Lab colours: chroma in full, lightness at a third (shading and highlights change it most)."""
    return float(math.sqrt(((lab[0] - lab_ref[0]) / 3.0) ** 2 + (lab[1] - lab_ref[1]) ** 2 + (lab[2] - lab_ref[2]) ** 2))


def colour_dist(rgb, lab_ref):
    """Per-pixel distance to a reference colour: chroma (a, b) in full, lightness at a third (shading changes it most)."""
    import cv2

    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    d = lab - np.asarray(lab_ref, dtype=np.float32)
    return np.sqrt((d[..., 0] / 3.0) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def _plane_look_job(cam, rgb, prompts, self_mask, near_xy, height, centre, span, lab_ref=None, area_ref=None):
    """A close wrist view of something on the table -> its footprint raster (upright body of the given height; 0 = flat): SAM 3 masks
    for the prompts, the one whose table projection is nearest `near_xy` (and whose colour is nearest lab_ref: the object's colour
    when it was first measured). If that mask is much smaller or larger than area_ref (m^2 of footprint) - the object lies on
    something that looks like part of it, or SAM cut it - the pixels of the object's colour around it are used instead."""
    import cv2

    from . import planar as PL

    seg = S.segmenter()
    res = seg.many(rgb, list(prompts), 0.1, 60)
    best = None
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            m = m & ~self_mask if self_mask is not None else m
            if m.sum() < 60 or m.sum() > 150000:
                continue
            P = cam.mask_points_on_plane(m, TZ + 0.5 * height)
            c = np.nanmedian(P, 0)[:2]
            d = float(np.linalg.norm(c - near_xy))
            val = d - 0.03 * float(s)
            if lab_ref is not None:
                lab = lab_of(rgb, m)
                de = lab_dist(lab, lab_ref)
                if de > SAME_COLOUR:  # something else (e.g. the object's target, of the same shape) when the object is not in view
                    continue
                val += 0.002 * de
            if d < 0.08 and (best is None or val < best[0]):
                best = (val, m, float(s), text, c)
    info = {"found": best is not None}
    m = None
    if best is not None:
        _, m, s, text, c = best
        info.update(sam=round(s, 3), prompt=text)
    r = None if m is None else PL.footprint([(cam, m, self_mask)], height, centre if centre is not None else c, span=span)
    if lab_ref is not None and area_ref and (r is None or not (0.8 * area_ref < r.area < 1.25 * area_ref)):
        # the object's colour, near where it should be
        dist = colour_dist(rgb, lab_ref)
        u, v, dd = cam.project(np.array([[near_xy[0], near_xy[1], TZ + 0.5 * height]]))
        rad = 0.11 * cam.K[0] / max(float(dd[0]), 0.05)
        yy, xx = np.mgrid[0 : rgb.shape[0], 0 : rgb.shape[1]]
        win = (xx - u[0]) ** 2 + (yy - v[0]) ** 2 < rad ** 2
        cm = ((dist < 16.0) & win).astype(np.uint8)
        if self_mask is not None:
            cm &= ~self_mask.astype(np.uint8) & 1
        cm = cv2.morphologyEx(cm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nl, lab_img, st, _ = cv2.connectedComponentsWithStats(cm, 8)
        if nl > 1:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            cmask = lab_img == k
            c2 = np.nanmedian(cam.mask_points_on_plane(cmask, TZ + 0.5 * height), 0)[:2]
            r2 = PL.footprint([(cam, cmask, self_mask)], height, c2, span=span)
            if r is None or abs(r2.area - area_ref) < abs(r.area - area_ref):
                r, m = r2, cmask
                info.update(found=True, by="colour")
    if r is None:
        return None, info
    border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    info.update(area_cm2=round(r.area * 1e4, 1), border=border, mask=m)
    return r, info


def plane_look(ctx, arm, centre, yaw, prompts, height, span=0.24, look_height=0.14, v=0.18, lab_ref=None, area_ref=None):
    """Look closely at a thing on the table with `arm`'s wrist camera (hand pointing down at about `yaw`, the camera's axis near `centre`)
    and return its footprint raster in the table plane (planar.Raster) with the look's info. None if no pose or nothing found."""
    from . import push as PU

    got = PU.look_pose(ctx.arms, arm, ctx.q[arm], centre, yaw, height=look_height)
    if got is None:
        ctx.note("plane_look: no pose", np.round(centre, 3).tolist())
        return None, {"found": False, "pose": False}
    q, A = got
    yield from ctx.run({arm: JointMove(q, float(ctx.tg[arm]), v=v, tol=0.015, cap=45, what="plane_look")}, "plane_look")
    yield from ctx.steps(2)
    rgb = ctx.rgb(WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    r, info = yield from ctx.call(_plane_look_job, cam, rgb, list(prompts), wrist_self_mask(ctx, arm), np.asarray(centre[:2], dtype=np.float64), height, None, span,
                                  lab_ref, area_ref)
    info["yaw"] = round(float(A), 3)
    mask = info.pop("mask", None)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None if r is None else View(cam, mask, None), "kind": "plane", "arm": arm})
    return r, info


def track_estimate(ctx, est: O.Estimate, arm, prompts, min_iou=0.55, lab_ref=None):
    """Where a measured object is now, after something may have moved it on the table (a failed grasp, a push): one close wrist look,
    its footprint registered to the estimate's outline; the estimate's points are moved by that rigid motion. -> (Estimate, info);
    the estimate is returned unchanged when the look does not match (iou < min_iou: it may have toppled; the caller decides)."""
    from . import planar as PL

    # the old outline, by the estimate's own rule: what a top look saw if there was one, else the upright body. (The hull's whole shadow
    # is much fatter than the footprint for a hull carved from the side, and never matched what the wrist sees from above.)
    steep = [v for v in (est.views or [])[1:] if view_elevation(v.cam) >= 65.0 and not getattr(v, "truncated", False)]
    top = steep[0].cam if steep else None
    mode = "seen" if top is not None else "prism"
    cols = O.footprint(est.points, est.res, est.table_z, mode, cam=top)
    old = PL.raster_of_points(cols, est.res, centre=np.array(est.centre))
    _, Rh = ctx.arms.fk(arm, ctx.q[arm])
    yaw = math.atan2(float(Rh[1, 1]), float(Rh[0, 1]))  # the hand's present heading: the smallest move to the look pose
    seen, info = yield from plane_look(ctx, arm, np.array(est.centre), yaw, prompts, est.height, lab_ref=lab_ref, area_ref=old.area)
    if seen is None:
        return est, {"moved": None, **info}
    T = yield from ctx.call(PL.register, old, seen, 0.0, math.radians(180.0), pool="cpu")
    if T is None or T["iou"] < min_iou:
        # the outlines do not lie on each other. If the thing seen is about as big as the old outline it is taken to be the same thing,
        # only shifted (no turn can be read): the estimate moves with the outline's centre. Otherwise unchanged (it may have toppled).
        ratio = seen.area / max(old.area, 1e-9)
        info = {"moved": None, "iou": None if T is None else round(T["iou"], 3), "area_ratio": round(ratio, 2)}
        if not 0.6 <= ratio <= 1.6:
            return est, info
        T = {"theta": 0.0, "t": seen.centroid() - old.centroid(), "c": old.centroid(), "centre": seen.centroid(), "iou": info["iou"] or 0.0}
        info["fallback"] = "centre only"
    else:
        info = {}
    P = est.points.copy()
    P[:, :2] = PL.apply(T, P[:, :2])
    cam = None
    if top is not None:  # the camera that saw the outline, moved with the object (the 'seen' outline is computed from it)
        M = np.eye(4)
        M[:2, :2] = [[math.cos(T["theta"]), -math.sin(T["theta"])], [math.sin(T["theta"]), math.cos(T["theta"])]]
        M[:2, 3] = np.asarray(T["c"]) + np.asarray(T["t"]) - M[:2, :2] @ np.asarray(T["c"])
        cam = Cam(top.K, M @ top.E, (top.H, top.W), top.name)
    new = O.summarise(P, est.res, source=est.source + "+tracked", seen=est.height_seen, table_z=est.table_z, mode=mode, info=dict(est.info), cam=cam)
    new.views = []
    info.update(moved_mm=round(1000 * float(np.linalg.norm(T["centre"] - T["c"])), 1), turned_deg=round(math.degrees(T["theta"]), 1), iou=round(float(T["iou"]), 3))
    ctx.note("tracked", info)
    return new, info


# ---------------------------------------------------------------------- two arms


def wait_until(ctx, pred, max_steps=10 ** 6):
    """Hold still until pred() is true (or max_steps have passed). -> whether it became true."""
    for _ in range(max_steps):
        if pred():
            return True
        yield
    return bool(pred())


def claim(ctx, arm, station, max_steps=10 ** 6):
    """Wait until `arm` can take the station lock `station` (any name: "stack", "middle", ...), then hold it; the check and the take
    happen in the same control step, so two arms never both get it. Release with ctx.ws.release(arm[, station]). -> whether it got it."""
    for _ in range(max_steps):
        if ctx.ws.claim(arm, station):
            return True
        yield
    return ctx.ws.claim(arm, station)


def tcp_xy(ctx, arm):
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64)[:2]


def other_far(ctx, arm, xy, dist=0.22):
    """Whether the other arm's hand is at least `dist` (horizontal) from the table point xy: a cheap test before entering a shared place."""
    return float(np.linalg.norm(tcp_xy(ctx, 1 - arm) - np.asarray(xy[:2]))) >= dist


def go_home(ctx, arms=(0, 1), grip=1.0, v=0.13):
    """Arms back to where the episode started (many tasks score only with both hands home)."""
    ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], ctx.q_start[a], grip, via=ctx.shell.q_wide[a], v=v, tol=0.02, cap=80, what="home") for a in arms}
    yield from ctx.run(ms, "go_home")


def finish(ctx, repair=None, wait=6, rounds=1, arms=(0, 1)):
    """End of a script: both hands home, then look at the result once more and redo what is not right.
    repair(ctx) is a generator the script supplies: it should observe the scene again, fix what failed and return False when it found
    nothing to fix. It is only called while the episode is still being stepped `wait` steps after the hands are home (RoboDojo stops
    stepping an env that has succeeded), at most `rounds` times; after it the hands go home again. Then the script holds still."""
    for k in range(rounds + 1):
        yield from go_home(ctx, arms)
        if repair is None or k == rounds:
            break
        yield from ctx.steps(wait)
        ctx.note("still running after going home: check and repair", k + 1)
        did = yield from repair(ctx)
        if did is False:
            break
    yield from hold(ctx)


def hold(ctx, n=10 ** 6):
    yield from ctx.steps(n)


# ---------------------------------------------------------------------- the end of a script: work until the script's own check says done


def head_sees(ctx, pts, min_share=0.8):  # [src:hand-set] 0.8: most of the place has to be in view, a sliver behind a link is tolerated
    """Whether the head camera sees the places pts (N, 3) with the arms where they are now: the share of the points that project into
    the image and not onto the robot's own arms (robot model) is at least min_share. A check uses it to decide whether it can judge
    from where the hands are or has to take them out of the way first. -> (bool, share)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if not len(pts):
        return False, 0.0
    cam = ctx.head
    u, v, d = cam.project(pts)
    ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
    free = (d > 0.05) & (ui >= 0) & (ui < cam.W) & (vi >= 0) & (vi < cam.H)
    rm = robot_mask(cam, ctx.arms, ctx.q)
    free[free] = ~rm[vi[free], ui[free]]
    share = float(free.mean())
    return share >= min_share, share


def at_home(ctx, arms=(0, 1), tol=0.03, open_cmd=0.99):  # [src:calib] go_home's own arrival tolerance (0.02 rad) plus a margin
    """Whether the arms are where the episode started, with the fingers commanded open (what go_home leaves)."""
    return all(float(np.abs(np.asarray(ctx.q[a], dtype=np.float64) - np.asarray(ctx.q_start[a], dtype=np.float64)).max()) < tol
               and float(ctx.tg[a]) >= open_cmd for a in arms)


def _until_done_call(ctx, fn, *args):
    """Run a script's check / repair / home (a generator function or a plain function). An error inside it is printed and noted and
    must not end the loop. -> (ran without error, its return value)."""
    import inspect
    import traceback

    try:
        r = fn(ctx, *args)
        if inspect.isgenerator(r):
            r = yield from r
        return True, r
    except Exception as e:  # GeneratorExit (the episode's end) is not an Exception and passes through
        traceback.print_exc()
        ctx.note("until_done", "error in", getattr(fn, "__name__", "?"), repr(e))
        return False, None


# [src:hand-set] process parameters of the loop, in control steps; none is tied to a task or to an episode length:
#   pause 6     the hands rest this long at home before the first look back (the scene settles; the wait finish() used)
#   longest 200 the longest rest between two looks at a finished scene, and the longest back-off rest
#   rest 8      the first back-off rest (a little longer than the pause); every further one in a row is twice as long
#   patience 3  repairs in a row without a 'done' before a back-off rest
def work_until_done(ctx, check, repair, home=None, arms=(0, 1), pause=6, patience=3, rest=8, longest=200):
    """The end of a script (replaces finish): work until the script's own check says everything is where it belongs, then reset the
    arms, keep looking, and go back to work whenever the check stops saying so. It never returns: the loop goes on for as long as the
    policy is asked for actions. Nothing here reads whether, or for how long, the episode has been running.

    check(ctx) -> (done, what) | done. The script's own judgement, from its cameras and gripper readings: is everything in its place,
        and if not, what is wrong (`what` is handed to repair unchanged). It looks and never touches the scene. It should look from
        where the hands are when the camera sees what matters (head_sees) and move them out of the way only when it does not: after a
        'done' the hands are home and check is called again from there, so a check that always sends the hands out makes the robot
        leave home on every look.
    repair(ctx, what) -> False when it can do nothing about `what` (nothing reachable, no plan, the thing is lost); anything else when
        it tried. It need not judge its own result: check does that next.
    home(ctx): the reset after a 'done'; default go_home(ctx, arms) (both arms to where the episode started, fingers open). A script
        whose hands must leave the scene along a particular path passes its own. It is skipped when the hands are already home.

    The loop:
      check -> done:     reset; rest `pause` steps; check again (from home). While it keeps saying done nothing is touched and every
                         rest is twice the one before (up to `longest`): the looks thin out, they never stop.
            -> not done: repair(ctx, what); then check again.
    Backing off (the same bad action is not repeated at full rate, and the loop is never cut by a step count):
      - repair returned False, or check / repair raised an error: hold still for `rest` steps, then check again (things may have
        settled, a new look may see more). Every such rest in a row is twice the one before, up to `longest`.
      - repair tried but check still says not done: the next repair follows at once, since it starts from a fresh look; after every
        `patience` repairs in a row without a 'done' the same doubling rest comes first.
      A 'done' puts both rests back to their first values. ctx.mem['until_done'] holds the counts (checks, done, repairs, streak =
      repairs since the last 'done', rests): a repair that wants to change its approach after a failure reads streak there.
    """
    if home is None:
        def home(c):
            yield from go_home(c, arms)
    n = ctx.mem["until_done"] = ctx.result["until_done"] = dict(checks=0, done=0, repairs=0, streak=0, rests=0)
    look, nap = pause, rest
    while True:
        t0 = ctx.t
        judged, verdict = yield from _until_done_call(ctx, check)
        done, what = (bool(verdict[0]), verdict[1]) if isinstance(verdict, tuple) and len(verdict) == 2 else (bool(verdict), None)
        n["checks"] += 1
        ctx.note("until_done", "check", n["checks"], "done" if done else "not done" if judged else "no verdict", repr(what)[:160])
        if done:
            n["done"] += 1
            n["streak"], nap = 0, rest
            if not at_home(ctx, arms):
                yield from _until_done_call(ctx, home)
            yield from ctx.steps(look)
            look = min(2 * look, longest)
            continue
        look = pause
        tried = False
        if judged:
            n["repairs"] += 1
            n["streak"] += 1
            ran, did = yield from _until_done_call(ctx, repair, what)
            tried = ran and did is not False
        if not tried or n["streak"] % patience == 0:
            n["rests"] += 1
            ctx.note("until_done", "rest", nap, "repair tried" if tried else "nothing could be done", "streak", n["streak"])
            yield from ctx.steps(nap)
            nap = min(2 * nap, longest)
        elif ctx.t == t0:
            yield  # a check and a repair that took no control step: never spin inside one step
