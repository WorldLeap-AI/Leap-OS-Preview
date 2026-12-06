"""Round vessels seen by the policy's own cameras: where a cup's mouth really is, where a bottle's body is, and side grasps on it.

Everything here works on the policy's own estimates (visual hulls from the head and wrist cameras) with category priors only: a cup's
mouth is the round part of its outline seen from above (a handle is a thin appendage on one side); a bottle is round and is held level
from the side about a third of the way up, where its body is.

  mouth_of(est)                 the mouth of a cup: largest inscribed circle of the top layer of the hull (holes filled first), refined by
                                a circle fit to the outline points near it. A handle does not pull it (objects.rim_circle is ~1.3 cm off
                                towards the handle on a mug).
  body_circle(est) / bottle_body(est)
                                the body of a bottle: largest inscribed circle of the section at 20-45 % of its height, on a hull built
                                WITHOUT the seen-from-above crop (objects.from_views(views, mode="prism")), radius less one voxel. The crop
                                is wrong on tall bottles: from above the shoulder hides the body, the columns of the body count as unseen
                                and are cut (held-out: section radius 1.7-3.0 cm for a true 4.05 cm).
  side_grasps_at(est, c, r)     level side grasps on a measured circle; order_side_grasps(cands, heading) prefers the hand pointing
                                across the line from the bottle to the cup and away from the robot (pour_heading), so that pouring
                                needs no turn of the hand first.
  cylinder_points(c, r, h)      the measured cylinder as obstacle points for skills.pick(obstacles=): a hand coming down to the
                                pre-grasp from a look straight above sweeps a 20 cm bottle over.

Merged 2026-11-11 from acct2-pour_liquid_into_cup (_pour_liquid_into_cup_geom.py, the whole file; identical to its frozen V1R).
Held-out with the frozen V1R: standard 18/20, random 17/24; official 82.7 / 86.7. The mouth was checked against the centroid of the
liquid that landed in the cup: mug 0.7-1.5 mm, goblet 0.2 mm. Bottle body centre: median error 1.5 mm over 30 bottles (max 8 mm).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import calib, grasp as G, objects as O

TZ = calib.TABLE_Z


def _disc(xy, res):
    """Largest circle inside the outline of a set of column points (holes filled): (centre, radius, occupancy grid info) or None."""
    if len(xy) < 6:
        return None
    lo = xy.min(0) - 4 * res
    ij = np.round((xy - lo) / res).astype(int)
    H, W = ij[:, 1].max() + 5, ij[:, 0].max() + 5
    occ = np.zeros((H, W), np.uint8)
    occ[ij[:, 1], ij[:, 0]] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # fill holes: everything not reachable from the border is inside
    flood = occ.copy()
    mask = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 2)
    occ = (flood != 2).astype(np.uint8)
    dt = cv2.distanceTransform(occ, cv2.DIST_L2, 5)
    k = np.unravel_index(int(np.argmax(dt)), dt.shape)
    r_in = float(dt[k]) * res
    c0 = lo + np.array([k[1], k[0]]) * res
    cnts, _ = cv2.findContours(occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge = np.concatenate([c.reshape(-1, 2) for c in cnts], 0).astype(np.float64) * res + lo if cnts else np.zeros((0, 2))
    return c0, r_in, edge


def _refine(c0, r_in, edge, near=0.006, max_shift=0.008):
    """Circle fit to the outline points near the inscribed circle (the body's edge, not a handle's)."""
    if len(edge) < 12:
        return c0, r_in, "inscribed", 0
    d = np.linalg.norm(edge - c0, axis=1)
    ring = edge[d < r_in + near]
    if len(ring) >= 12:
        from .hull import circle_fit

        cx, cy, rf = circle_fit(ring)
        if np.hypot(cx - c0[0], cy - c0[1]) < max_shift and abs(rf - r_in) < 0.012:
            return np.array([cx, cy]), float(rf), "fit", int(len(ring))
    return c0, r_in, "inscribed", int(len(ring))


def mouth_of(est, band=0.012):
    """The mouth of an open round container (a cup, a mug, a goblet) from its hull: centre (x, y), outer radius and info. The hull's
    top band is the rim disc plus, for a mug, possibly the top of its handle. The centre is the centre of the largest circle that fits
    inside the band's outline (a handle is too thin to hold it), refined by a circle fit to the outline points near that circle.
    -> (centre xy, radius, info) or None."""
    res = float(est.res)
    P = est.slice(est.height - band, est.height + 0.01)
    if len(P) < 12:
        return None
    xy = O.columns(P, res)[0]
    d = _disc(xy, res)
    if d is None:
        return None
    c0, r_in, edge = d
    c, r, how, n_ring = _refine(c0, r_in, edge)
    rc, rr = O.rim_circle(est)
    return np.asarray(c, dtype=np.float64), float(r), {"how": how, "r_in": round(r_in, 4), "c_in": np.round(c0, 4).tolist(),
                                                        "rim_circle": np.round(rc, 4).tolist(), "rim_circle_r": round(float(rr), 4),
                                                        "n_ring": n_ring, "extent": np.round(xy.max(0) - xy.min(0), 3).tolist()}


def body_circle(est, lo=0.2, hi=0.45):
    """An upright round body's cross-section between `lo` and `hi` of its height (a bottle's body, below its shoulder): centre and
    radius of the largest circle inside the hull's columns there (the hull of a round thing seen from a few sides is a polygon around
    the circle, so the inscribed circle is the body itself). -> (centre, radius, n columns) or None."""
    P = est.slice(lo * est.height, hi * est.height)
    if len(P) < 12:
        return None
    xy = O.columns(P, est.res)[0]
    d = _disc(xy, est.res)
    if d is None:
        return None
    c0, r_in, edge = d
    c, r, how, _ = _refine(c0, r_in, edge, near=0.004, max_shift=0.005)
    # the hull of a round thing seen from a few sides is a polygon around it, one voxel wide at its edge: about one voxel too wide
    return np.asarray(c, dtype=np.float64), max(float(r) - est.res, 0.5 * float(r)), len(xy)


def bottle_body(est):
    """The bottle's body circle, checked against a hull that is not trimmed to what the top look saw. A tall thing seen from above
    hides its far shoulder behind its own (over-wide) upper hull, and trimming the hull to the columns the top camera sees can then
    cut the body short (held-out: a 8.3 cm bottle measured 6.0-6.7 cm wide and 1.9 cm off). The untrimmed hull ('prism' outline:
    the views' cones only) is never narrower than the body; when the trimmed one is clearly narrower, the untrimmed one is used.
    -> (centre, radius, info)."""
    a = body_circle(est)
    info = {}
    b = None
    if getattr(est, "views", None):
        try:
            e2 = O.from_views(est.views, res=est.res, mode="prism")
            if e2.ok:
                b = body_circle(e2)
        except Exception as ex:  # keep the trimmed one
            info["prism_error"] = repr(ex)
    if a is not None:
        info["trimmed"] = [round(float(a[0][0]), 4), round(float(a[0][1]), 4), round(a[1], 4)]
    if b is not None:
        info["untrimmed"] = [round(float(b[0][0]), 4), round(float(b[0][1]), 4), round(b[1], 4)]
    if a is None and b is None:
        return np.asarray(est.centre, dtype=np.float64), 0.5 * float(est.size[1]), dict(info, used="footprint")
    if a is None or (b is not None and a[1] < b[1] - 0.004):
        return b[0], b[1], dict(info, used="untrimmed")
    return a[0], a[1], dict(info, used="trimmed")


def side_grasps_at(est, c, r, n=16, frac=0.35, clear=0.001):
    """pouring.side_grasps around a given body circle (centre c, radius r): the TCP on the axis `frac` of the height up (where a filled
    bottle's centre of mass is), fingers level either side, n headings. [] if too wide for the open hand."""
    h = float(min(max(frac * est.height, 0.03), max(est.height - 0.02, 0.03)))
    if 2.0 * r > calib.OPEN_GAP - 2.0 * clear:
        return []
    half = min(0.5 * calib.OPEN_GAP, r + 0.012)
    return [G.Grasp(np.array([c[0], c[1], TZ + h]), 2.0 * math.pi * k / n, half, 2.0 * r, 0.0, h, True, "side", info={"clutter": 0.0}) for k in range(n)]


def pour_heading(src_xy, dst_xy):
    """The heading (rad) the hand should point along to tip a bottle at src towards dst by rolling about its own pointing direction:
    level, square to the line from the bottle to the cup, and away from the robot (+y) so the forearm stays behind the hand."""
    p = np.asarray(dst_xy, dtype=np.float64) - np.asarray(src_xy, dtype=np.float64)
    p = p / max(np.linalg.norm(p), 1e-9)
    a = np.array([-p[1], p[0]])  # UP x p
    if a[1] < 0:
        a = -a
    return math.atan2(a[1], a[0])


def ang_diff(a, b):
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def order_side_grasps(cands, heading, w_away=0.004, w_pour=0.003):
    """Side grasps ordered by how natural the reach is and how little the hand must turn before pouring: the cost grows with the
    approach heading's distance from 'straight away from the robot' (the arm reaches in front of itself; a hand that must wrap round a
    bottle near the robot sweeps it over on the way) and, less, from the pouring heading (no turn of the held bottle before pouring)."""
    for g in cands:
        g.cost = w_away * abs(ang_diff(g.ang, math.pi / 2)) + w_pour * abs(ang_diff(g.ang, heading))
    return sorted(cands, key=lambda g: g.cost)


def reachable_xy(xy, reach=0.62):
    """On the table within an arm's reach (from either arm's shoulder; robot model)."""
    return any(math.hypot(xy[0] - b[0], xy[1] - b[1]) < reach for b in calib.ARM_BASE_POS)


def cylinder_points(c, r, height, dz=0.012, n=24):
    """Points on an upright cylinder (centre c, radius r, from the table up to `height`): an obstacle model of a measured round body."""
    zs = np.arange(TZ + 0.005, TZ + height + 1e-6, dz)
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ring = np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)
    return np.concatenate([np.c_[ring, np.full(n, z)] for z in zs], 0)
