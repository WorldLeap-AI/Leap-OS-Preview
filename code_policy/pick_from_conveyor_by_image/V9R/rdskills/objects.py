"""Per-object 3D estimates from masks and calibrated views (no meshes, no depth sensor).

The main path is multi-view (the user's ruling): the object's SAM 3 mask in the head image plus its masks in one or more wrist images taken
from known poses (FK x hand-eye) are intersected into a metric visual hull; footprint, height and yaw are read off the hull.
`from_head` is the coarse first look (one view: the footprint is exact near the camera, the height is a guess or a monocular-depth value);
`from_views` is the precise estimate. `associate` finds the object's mask in a wrist image from the head estimate (cone projection).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from . import calib
from .cameras import Cam
from .hull import Hull, View, carve, dil, pca_yaw, rect_of, tighten_top, view_elevation, visible_from

TABLE_Z = calib.TABLE_Z


@dataclass
class Estimate:
    """What the skills know about one object. `points` are in the env frame (hull voxel centres, `res` apart)."""

    points: np.ndarray
    res: float
    centre: tuple  # footprint centre (x, y)
    size: tuple  # footprint rectangle (long, short)
    yaw: float  # heading of the long side, (-pi/2, pi/2]
    height: float  # top above the table
    height_seen: float = 0.0  # 1: a second view bounded the top; 0: the height is a guess
    source: str = ""
    table_z: float = TABLE_Z
    info: dict = field(default_factory=dict)
    views: list = field(default_factory=list)  # the hull.View list it was built from (set by skills.inspect)

    @property
    def ok(self):
        return len(self.points) >= 8

    @property
    def top(self):
        return self.table_z + self.height

    @property
    def aspect(self):
        return self.size[0] / max(self.size[1], 1e-6)

    def local(self):
        """Points relative to (centre, table): the frame the grasp search works in."""
        return self.points - np.array([self.centre[0], self.centre[1], self.table_z])

    def slice(self, z_lo, z_hi):
        """Points with height above the table in [z_lo, z_hi]."""
        h = self.points[:, 2] - self.table_z
        return self.points[(h >= z_lo) & (h <= z_hi)]

    def xyz(self, at="centre"):
        z = {"centre": self.table_z + 0.5 * self.height, "top": self.top, "table": self.table_z}[at]
        return np.array([self.centre[0], self.centre[1], z])


def columns(points, res):
    """Voxel points -> (xy of each occupied column (M, 2), voxels per column (M,), lowest z, highest z per column)."""
    ij = np.floor((points[:, :2] - points[:, :2].min(0)) / res + 0.5).astype(np.int64)
    key = ij[:, 0] * 1000003 + ij[:, 1]
    order = np.argsort(key)
    key, P = key[order], points[order]
    start = np.concatenate(([0], np.nonzero(np.diff(key))[0] + 1))
    n = np.diff(np.concatenate((start, [len(key)])))
    xy = P[start, :2]
    zlo = np.minimum.reduceat(P[:, 2], start)
    zhi = np.maximum.reduceat(P[:, 2], start)
    return xy, n, zlo, zhi


def footprint(points, res, table_z=TABLE_Z, mode="prism", frac=0.6, cam=None):
    """The object's outline seen from above (column xy points) from hull voxels.
    'shadow': every occupied column (the hull's shadow on the table; too long away from the cameras for a tall object seen from one side);
    'prism': columns filled over at least `frac` of the hull's height (an upright body: what stays when the wedges a one-sided hull
    keeps in front of the near wall and behind the far wall are cut off; wrong for flared shapes such as bowls);
    'seen': columns with a voxel that the downward-looking camera `cam` (a top look) sees: the outline observed from above, without the
    skirt the hull keeps beneath a rim or a top edge (exact for bowls, boxes and cones alike; needs a top look);
    'base': columns that reach the table; 'top': columns that reach the top layer."""
    if mode == "seen":
        vis = visible_from(points, cam, res) if cam is not None else np.ones(len(points), bool)
        return columns(points[vis], res)[0] if vis.sum() >= 8 else columns(points, res)[0]
    xy, n, zlo, zhi = columns(points, res)
    if mode == "shadow" or len(xy) < 4:
        return xy
    top = float(points[:, 2].max())
    layers = max(1.0, (top - table_z) / res)
    if mode == "prism":
        keep = n >= frac * layers
    elif mode == "base":
        keep = zlo <= table_z + 1.5 * res
    elif mode == "top":
        keep = zhi >= top - 1.5 * res
    else:
        raise ValueError(mode)
    return xy[keep] if keep.sum() >= 4 else xy


def summarise(points, res, source="", seen=0.0, table_z=TABLE_Z, mode="prism", info=None, cam=None):
    """Hull voxels -> Estimate."""
    info = dict(info or {})
    if len(points) < 8:
        return Estimate(points, res, (float("nan"),) * 2, (0.0, 0.0), 0.0, 0.0, 0.0, source, table_z, info)
    height = float(points[:, 2].max()) + 0.5 * res - table_z
    xy = footprint(points, res, table_z, mode, cam=cam)
    info["footprint"] = mode
    (cx, cy), (lo, sh), yaw = rect_of(xy, pad=0.5 * res)
    if lo / max(sh, 1e-6) < 1.6 and len(xy) > 10:  # near-square outline: the rectangle's angle is noise-driven; keep it but say so
        info["yaw_weak"] = True
    return Estimate(points, res, (cx, cy), (lo, sh), yaw, height, seen, source, table_z, info)


def head_view(cam: Cam, mask, unknown=None, dilate=2):
    return View(cam, mask, unknown, dilate=dilate, name=cam.name or "head")


def from_head(cam: Cam, mask, height=0.05, res=0.004, zmax=0.25, table_z=TABLE_Z, mode="prism"):
    """Coarse estimate from one (head) mask: its viewing cone cut at `height` (a prior, or a monocular-depth value)."""
    h = carve([View(cam, mask, None, dilate=1, name="head")], zmax=zmax, res=res, table_z=table_z)
    pts = h.points[h.points[:, 2] <= table_z + height] if h.ok else h.points
    return summarise(pts, res, source=f"head+h{height:.3f}", seen=0.0, table_z=table_z, mode=mode)


def from_views(views, res=0.0025, zmax=0.25, table_z=TABLE_Z, guess_height=0.05, mode="auto", bounds=None, tighten=True):
    """Precise estimate: the visual hull of views[0] (the head mask) and the other views, its top cut to the lowest height that still
    explains every silhouette (hull.tighten_top; needs a low view). height_seen = 1 when the top was measured that way; if no view
    bounds the top at all, the hull is cut at guess_height (height_seen = 0).
    mode 'auto': the outline is what a top look saw ('seen') when one of the views looks down steeply (>= 65 deg), else 'prism'.
    Known limit of 'seen' (reported with held-out numbers by the bottle-pouring port, 2026-11-11): on a tall thing that is narrower at
    the top (a bottle) the shoulder hides the body from above, the body's columns count as unseen and are cut away (section radius
    1.7-3.0 cm for a true 4.05 cm). For the body of such a thing pass mode='prism' (vessels.bottle_body does)."""
    top_cam = None
    if mode == "auto":
        steep = [v for v in views[1:] if view_elevation(v.cam) >= 65.0 and not v.truncated]
        mode = "seen" if steep else "prism"
        top_cam = max(steep, key=lambda v: view_elevation(v.cam)).cam if steep else None
    h = carve(views, bounds=bounds, zmax=zmax, res=res, table_z=table_z)
    pts, info = h.points, dict(h.info)
    seen = 0.0
    if h.ok and tighten:
        pts, H, tinfo = tighten_top(pts, views, res, table_z=table_z)
        if H is not None:
            seen = 1.0
            info["tighten"] = tinfo
    if h.ok and seen == 0.0:
        side = any(view_elevation(v.cam) <= 60.0 and v.bounds_top for v in views[1:])
        if len(views) == 1 or h.seen_top < 0.3 or not side:
            # no view from the side shows the top (only steep looks, or the side look cut the thing off): the hull runs up the viewing
            # cones; cut it at the guessed height (the monocular one when the caller has it)
            pts = pts[pts[:, 2] <= table_z + guess_height]
            info["height_guess"] = guess_height
        else:
            seen = 0.5  # bounded by a later view's frustum, not by a low silhouette: an upper bound only
    if top_cam is not None and len(pts) >= 8:
        # nothing of the object lies outside the outline a camera saw from above: drop the hull's columns outside it (the skirt the
        # hull keeps under a rim or a top edge, and what the side views left in front of and behind the object)
        vis = visible_from(pts, top_cam, res)
        if vis.sum() >= 8:
            key_all = np.floor((pts[:, :2] - pts[:, :2].min(0)) / res + 0.5).astype(np.int64)
            key_all = key_all[:, 0] * 100003 + key_all[:, 1]
            keep = np.isin(key_all, np.unique(key_all[vis]))
            info["trimmed"] = int((~keep).sum())
            pts = pts[keep]
    return summarise(pts, res, source=f"hull{len(views)}", seen=seen, table_z=table_z, mode=mode, info=info, cam=top_cam)


def from_depth(cam: Cam, mask, depth, res=0.004, zmax=0.25, table_z=TABLE_Z, pct=97.0, mode="prism"):
    """Estimate from one mask and a metric depth map (monocular model output rescaled to the table, or true depth in development):
    the top is the high percentile of the mask's back-projected points; the shape is the mask's cone cut at that height."""
    vs, us = np.nonzero(mask)
    if len(vs) < 8:
        return summarise(np.zeros((0, 3)), res, "depth")
    P = cam.backproject(depth[vs, us], us + 0.5, vs + 0.5)
    z = P[:, 2][np.isfinite(P[:, 2])]
    top = float(np.percentile(z, pct)) if len(z) else table_z
    height = float(np.clip(top - table_z, 0.004, zmax))
    e = from_head(cam, mask, height=height, res=res, zmax=zmax, table_z=table_z, mode=mode)
    e.source = "head+depth"
    e.info["depth_top"] = top
    return e


def cone_region(cam_w: Cam, coarse_points, shape, dilate=4):
    """Where the coarse estimate's points fall in another camera's image (H, W) bool."""
    u, v, d = cam_w.project(coarse_points)
    ok = (d > 0.02) & (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    R = np.zeros(shape[:2], bool)
    R[v[ok].astype(int), u[ok].astype(int)] = True
    if R.any():
        R = cv2.morphologyEx(R.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    return dil(R, dilate)


def associate(cands, region, min_inside=0.7, min_cover=0.0):
    """The object's mask among a wrist image's candidates [(score, mask, ...)]: mostly inside `region` (the projection of the coarse head
    estimate), best inside-share x (0.5 + score). -> (index, inside) or (None, 0)."""
    best, bi = None, 0.0
    for k, c in enumerate(cands):
        s, m = c[0], c[1]
        a = int(m.sum())
        if a == 0:
            continue
        inter = float((m & region).sum())
        inside = inter / a
        cover = inter / max(1, int(region.sum()))
        if inside < min_inside or cover < min_cover:
            continue
        val = inside * (0.5 + s)
        if best is None or val > best[0]:
            best, bi = (val, k), inside
    return (best[1], bi) if best is not None else (None, 0.0)


def whole_of(cands, region, k, min_inside=0.7, contain=0.9, grow=1.5):
    """associate() settles on the mask of a PART of the thing when one of the prompts names a part of it, because a part lies wholly
    inside `region` (the noun "corkscrew" on a card-shaped corkscrew tool: 1300 px of the tool's 5500; the hull cut from that top view
    was a 15 mm sliver, the pinch closed on the thin part and the tool fell: held-out general_pickup, picked up 0 of 4 times against
    5 of 5 with the whole mask). If the chosen mask cands[k] lies (>= `contain` of its area) within another candidate that is itself
    mostly inside region (>= min_inside) and at least `grow` times as large, the thing is that one: of such candidates the one
    associate() would rank best (inside-share x (0.5 + score)). -> (index, inside-share); (k, its own share) when there is none."""
    m0 = cands[k][1]
    a0 = int(m0.sum())
    best, out = None, None
    for j, c in enumerate(cands):
        if j == k or a0 == 0:
            continue
        s, m = c[0], c[1]
        a = int(m.sum())
        if a < grow * a0 or float((m & m0).sum()) < contain * a0:
            continue
        inside = float((m & region).sum()) / a
        if inside < min_inside:
            continue
        val = inside * (0.5 + s)
        if best is None or val > best:
            best, out = val, (j, inside)
    if out is not None:
        return out
    return k, (float((m0 & region).sum()) / a0 if a0 else 0.0)


def near_dist(cam: Cam, mask, table_z=TABLE_Z, pct=3.0):
    """Horizontal distance from the camera to the nearest point where the mask's rays meet the table: for something standing on the
    table this is the distance of its near edge (rays through its lowest pixels touch the table where it stands)."""
    vs, us = np.nonzero(mask)
    if len(vs) == 0:
        return float("inf")
    if len(vs) > 4000:
        sel = np.random.default_rng(0).choice(len(vs), 4000, replace=False)
        vs, us = vs[sel], us[sel]
    P = cam.to_plane(us + 0.5, vs + 0.5, table_z)
    d = np.hypot(P[:, 0] - cam.pos[0], P[:, 1] - cam.pos[1])
    d = d[np.isfinite(d)]
    return float(np.percentile(d, pct)) if len(d) else float("inf")


def occluders(cam: Cam, cands, own, self_mask=None, min_own=0.5, max_area=90000, margin=0.01, table_z=TABLE_Z):
    """Pixels where something may hide the object in this view ('unknown' for carving): other candidates [(score, mask, ...)] that stand
    nearer to the camera than the object does (their near edge on the table is closer than the object's), plus the robot's own hand.
    Things behind the object cannot hide it, so they are not unknown (otherwise the cone above the object is never carved).
    A camera looking nearly straight down has no such order: only the hand counts."""
    unk = np.zeros_like(own)
    steep = -cam.view_dir[2] > math.cos(math.radians(25))
    if not steep:
        d_own = near_dist(cam, own, table_z)
        for c in cands:
            m = c[1]
            a = int(m.sum())
            if a == 0 or a > max_area or (m & own).sum() >= min_own * a:
                continue
            if near_dist(cam, m, table_z) < d_own + margin:
                unk |= m
    if self_mask is not None:
        unk |= self_mask
    return unk & ~own


def unknown_from(cands, own, min_own=0.5):
    """Pixels of all other candidates (the conservative version of `occluders`: no near/far reasoning)."""
    unk = np.zeros_like(own)
    for c in cands:
        m = c[1]
        if (m & own).sum() < min_own * m.sum():
            unk |= m
    return unk & ~own


def rim_circle(est: Estimate, band=0.008):
    """The rim of an open round container: centre (x, y) and radius of the hull's top band (the hull fills the hollow, so the band is
    the rim disc). With only views from the robot's side the band reaches up to 0.58 x band towards the head camera; a top look removes that."""
    P = est.slice(est.height - band, est.height + 0.01)
    if len(P) < 12:
        return np.array(est.centre), 0.5 * est.size[1]
    xy = columns(P, est.res)[0]
    c = 0.5 * (xy.min(0) + xy.max(0))
    r = np.linalg.norm(xy - c, axis=1)
    ring = xy[r > np.percentile(r, 75)]
    if len(ring) >= 8:
        from .hull import circle_fit

        cx, cy, _ = circle_fit(ring)
        if np.hypot(cx - c[0], cy - c[1]) < 0.03:
            c = np.array([cx, cy])
    r = float(np.percentile(np.linalg.norm(xy - c, axis=1), 95))
    return c, r


def wall_flare(est: Estimate, centre=None, depth=0.022, band=0.004, max_deg=28.0):
    """How much an open container's outer wall leans outwards near the rim (rad; 0 = vertical wall), from the hull: its half width
    across the lowest side view's line of sight (where that view's silhouette edges carved the true outer profile) at the rim and
    `depth` below it. 0 when the estimate has no side view. A pinch on the rim holds only with the pads flat on the wall: with the
    closing axis level on a wall that leans 10-20 deg the pads touch on a line and the bowl swings down (held-out stack_bowls)."""
    from .hull import view_elevation

    side = [v for v in getattr(est, "views", [])[1:] if view_elevation(v.cam) <= 50.0]
    if not side or not est.ok:
        return 0.0
    v = min(side, key=lambda w: view_elevation(w.cam))
    d = np.asarray(v.cam.view_dir, dtype=np.float64)[:2]
    if np.linalg.norm(d) < 1e-6:
        return 0.0
    d /= np.linalg.norm(d)
    across = np.array([-d[1], d[0]])
    c = np.asarray(est.centre if centre is None else centre, dtype=np.float64)
    x = (est.points[:, :2] - c) @ across
    h = est.points[:, 2] - est.table_z

    def half_width(z):
        m = np.abs(h - z) <= band
        return 0.5 * float(np.percentile(x[m], 99) - np.percentile(x[m], 1)) if m.sum() >= 12 else None

    top = est.height - band - 0.5 * est.res
    w1, w0 = half_width(top), half_width(max(top - depth, 2 * band))
    if w1 is None or w0 is None:
        return 0.0
    dz = top - max(top - depth, 2 * band)
    return float(np.clip(math.atan2(w1 - w0, dz), 0.0, math.radians(max_deg))) if dz > 0.006 else 0.0


def top_centre(est: Estimate, band=0.006):
    """Centre of the object's top face (mean of the top layer's voxels)."""
    P = est.points[est.points[:, 2] >= est.points[:, 2].max() - band]
    return P.mean(0)


def principal_yaw(est: Estimate, mode="prism"):
    """PCA heading of the footprint and its axis ratio (better than the rectangle for irregular outlines)."""
    xy = footprint(est.points, est.res, est.table_z, mode)
    return pca_yaw(xy)


def yaw_error(a, b, period=math.pi):
    d = (a - b + period / 2) % period - period / 2
    return abs(d)
