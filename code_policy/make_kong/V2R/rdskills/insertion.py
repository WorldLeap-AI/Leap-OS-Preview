"""Long round things and the round holes they go into (tubes into a rack, pens into a holder, bottles upright), mesh-free.

Merged 2026-11-10 from acct2-insert_tubes's `_insert_tubes_look.py` and `_insert_tubes_act.py`, unchanged, after its validation:
offline on held-out views (21 tubes: axis within 1.7 mm, heading within 4 deg, capped end 21/21; rack holes: centres 0.2-0.4 mm, top
plate height +-1 mm) and in held-out simulation (insert_tubes s101 19/19, s102 17/18, s110 8/8, s111 10/10; tube tip to hole 0.4-1.2 mm).

Seeing:
- `lying_rod` (-> Rod; `assign_caps`): a long round thing lying on the table from ONE calibrated view and its mask: the axis line, the
  radius, both ends and which end carries the cap. A horizontal cylinder's silhouette projected onto the horizontal plane through its
  axis is a band centred on the axis, 2r/sin(e) wide (e = the view ray's elevation across the axis): axis and radius both come from it.
- a holder's top plate with round holes (`plate_with_holes`, `plate_mask`, `holes` -> [Hole], `plate_height`, `plate_axes`,
  `choose_holes`): the plate is the region of the holder's own colour (measured on the spot), the holes are the round regions it
  surrounds, fitted with circles in the plate's plane; the plate's height comes from a plane sweep between two calibrated views.
Doing:
- `plan_grasp` (-> Taken), `grasp_rotation`, `level_rotation`, `line_traj`, `lag_z`, `finger_boxes`, `rod_obstacle_points`,
  `box_points`: take the thing from above across its axis, turn the hand level so that it hangs straight down, lower it into a hole.
  Where it sits in the hand comes from the grasp itself (the fingers centre it; the finger opening measures its radius).
  The skill generators that run this (`_take`, `_insert`, `_stopped_below`) are still in scripts/insert_tubes.py.

Inputs: RGB images, SAM 3 masks, the camera models, the robot model, the calibrated table, the gripper reading. Nothing from assets,
meshes or layouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

import cv2
import numpy as np
import torch

from . import calib
from .hull import circle_fit
from .kin import frame_from_axes, side_rot
from .motion import Grip, Hold, JointMove, Line, safe_joint_move

TZ = calib.TABLE_Z
TIP = calib.TIP
FT = calib.FINGER_THICK


# ============================================================================================================== seeing
def lab_image(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)


def colour_dist(lab, ref):
    """Distance to a reference colour (OpenCV Lab): chroma in full, lightness at a third (shading changes it most)."""
    d = lab - np.asarray(ref, dtype=np.float32)
    return np.sqrt((d[..., 0] / 3.0) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def _rays(cam, us, vs):
    return cam.rays(np.asarray(us, dtype=np.float64) + 0.5, np.asarray(vs, dtype=np.float64) + 0.5)


def _on_plane(cam, D, z):
    t = (z - cam.pos[2]) / np.where(np.abs(D[:, 2]) > 1e-9, D[:, 2], np.nan)
    return cam.pos[:2] + D[:, :2] * t[:, None]


# ---------------------------------------------------------------------------------------------------------- lying round things


@dataclass
class Rod:
    """A long round thing lying on the table."""

    centre: np.ndarray  # middle of the axis (x, y)
    d: np.ndarray  # unit (x, y) from the plain end to the capped end
    tip: np.ndarray  # plain end (x, y)
    end: np.ndarray  # capped end (x, y)
    length: float
    r: float  # radius of the body
    z: float  # height of the axis (table + r)
    by: str  # how the capped end was told: "cap", "width", "colour"
    score: float
    mask: np.ndarray
    info: dict = field(default_factory=dict)

    def at(self, s):
        """Axis point (x, y) at distance s from the plain end."""
        return self.tip + s * self.d


def _band(P, e, n, c, s_lo, s_hi, bin_len=0.006):
    """Median width / centre offset of the band of plane points P across direction n, over axis positions [s_lo, s_hi]."""
    s = (P - c) @ e
    w = (P - c) @ n
    widths, mids = [], []
    for a in np.arange(s_lo, s_hi, bin_len):
        k = (s >= a) & (s < a + bin_len)
        if k.sum() < 4:
            continue
        lo, hi = np.percentile(w[k], [2, 98])
        widths.append(hi - lo)
        mids.append(0.5 * (lo + hi))
    if not widths:
        return None, None
    return float(np.median(widths)), float(np.median(mids))


def lying_rod(cam, mask, cap_mask=None, rgb=None, score=1.0, r0=0.015, iters=3):
    """-> Rod or None. cap_mask: pixels of a cap on this thing (from a 'cap' prompt), may be None."""
    vs, us = np.nonzero(mask)
    if len(us) < 40:
        return None
    D = _rays(cam, us, vs)
    body = np.ones(len(us), bool)
    if cap_mask is not None and cap_mask.any():
        capd = cv2.dilate(cap_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        body = ~capd[vs, us]
        if body.sum() < 30:
            body = np.ones(len(us), bool)
    # pixel footprint on the plane (for the half pixel the edge percentiles lose on each side)
    r = r0
    info = {}
    for _ in range(iters):
        z = TZ + r
        P = _on_plane(cam, D, z)
        Pb = P[body]
        c = np.nanmean(Pb, 0)
        C = np.cov((Pb - c).T)
        w_, v_ = np.linalg.eigh(C)
        e = v_[:, 1] / np.linalg.norm(v_[:, 1])
        n = np.array([-e[1], e[0]])
        s = (Pb - c) @ e
        s_lo, s_hi = np.percentile(s, [3, 97])
        L = s_hi - s_lo
        W, off = _band(Pb, e, n, c, s_lo + 0.2 * L, s_hi - 0.2 * L)
        if W is None:
            return None
        c = c + off * n
        # the view ray's elevation across the axis, at the band centre
        ray = np.r_[c, z] - cam.pos
        ray /= np.linalg.norm(ray)
        E3 = np.r_[e, 0.0]
        rp = ray - (ray @ E3) * E3
        elev = math.asin(min(1.0, max(1e-3, -rp[2] / max(np.linalg.norm(rp), 1e-9))))
        dist = float(np.linalg.norm(np.r_[c, z] - cam.pos))
        px = dist / cam.K[0] / math.sin(elev)  # one pixel across the band, on the plane
        r = max(0.004, 0.5 * (W + 0.96 * px) * math.sin(elev))
        info = {"W_mm": round(1000 * W, 1), "elev_deg": round(math.degrees(elev), 1), "px_mm": round(1000 * px, 2)}
    z = TZ + r
    P = _on_plane(cam, D, z)
    s_all = (P - c) @ e
    a_lo, a_hi = np.percentile(s_all, [0.5, 99.5])
    # the ends' silhouettes come from the top of the round body (2r high) and its bottom: on the axis plane they reach out by about
    # r / tan(elevation of the view along the axis) beyond the true end
    ray = np.r_[c, z] - cam.pos
    ray /= np.linalg.norm(ray)
    h = ray[:2] / max(np.linalg.norm(ray[:2]), 1e-9)
    elev_v = math.asin(min(1.0, max(1e-3, -ray[2])))
    bias = r / math.tan(elev_v) * abs(float(h @ e))
    by, which = None, None
    if cap_mask is not None and cap_mask.sum() >= 8:
        cv_, cu_ = np.nonzero(cap_mask)
        Pc = _on_plane(cam, _rays(cam, cu_, cv_), z)
        sc = float(np.nanmedian((Pc - c) @ e))
        which, by = (1 if sc > 0 else 0), "cap"
    if which is None:  # the wider end (a cap is wider than the body)
        widths = []
        for lo_, hi_ in ((a_lo, a_lo + 0.25 * (a_hi - a_lo)), (a_hi - 0.25 * (a_hi - a_lo), a_hi)):
            Wk, _ = _band(P, e, n, c, lo_, hi_)
            widths.append(Wk or 0.0)
        which, by = (1 if widths[1] > widths[0] else 0), "width"
        info["end_widths_mm"] = [round(1000 * w, 1) for w in widths]
    # only the capped end is a flat disc whose rim stands out like that; the plain end comes to a point on the axis
    if which == 1:
        a_hi -= 1.2 * bias
    else:
        a_lo += 1.2 * bias
    ends = [c + a_lo * e, c + a_hi * e]
    tip, end = (ends[0], ends[1]) if which == 1 else (ends[1], ends[0])
    d = (end - tip) / max(np.linalg.norm(end - tip), 1e-9)
    info.update(bias_mm=round(1000 * bias, 1))
    return Rod(centre=0.5 * (tip + end), d=d, tip=tip, end=end, length=float(np.linalg.norm(end - tip)), r=float(r), z=float(z), by=by,
               score=float(score), mask=mask, info=info)


def assign_caps(rod_masks, cap_masks, min_share=0.5):
    """For each rod mask, the union of the cap masks that lie mostly inside it (or touch its end)."""
    out = []
    for m in rod_masks:
        md = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        acc = np.zeros_like(m)
        for cm in cap_masks:
            if cm.sum() and (cm & md).sum() >= min_share * cm.sum():
                acc |= cm
        out.append(acc if acc.any() else None)
    return out


# ---------------------------------------------------------------------------------------------------------- a plate with holes


def plate_colour(rgb, mask):
    """Median Lab of a mask (a first guess of the holder's colour)."""
    lab = lab_image(rgb)
    return np.median(lab[mask], 0)


def colour_clusters(rgb, mask, k=3, seed=0):
    """The main colours of a mask: k-means centres in Lab (lightness at a third), biggest first."""
    lab = lab_image(rgb)[mask]
    if len(lab) < 50:
        return []
    X = lab * np.array([1 / 3.0, 1.0, 1.0], np.float32)
    if len(X) > 20000:
        X = X[np.random.default_rng(seed).choice(len(X), 20000, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lab_k, C = cv2.kmeans(X.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    n = np.bincount(lab_k.ravel(), minlength=k)
    order = np.argsort(-n)
    return [(C[i] * np.array([3.0, 1.0, 1.0], np.float32), int(n[i])) for i in order]


def plate_with_holes(cam, rgb, region, z, mask=None, k=3, thr=16.0):
    """The holder's top plate in a view from above: of the holder's main colours, the one whose region surrounds the most round holes
    (ties: the bigger region). -> (plate mask, colour, holes)."""
    best = None
    for ref, n in colour_clusters(rgb, mask if mask is not None else region, k):
        pm = plate_mask(rgb, ref, region, thr=thr)
        if pm.sum() < 300:
            continue
        hs = holes(cam, pm, z)
        key = (len(hs), int(pm.sum()))
        if best is None or key > best[0]:
            best = (key, pm, ref, hs)
    if best is None:
        return None, None, []
    return best[1], best[2], best[3]


def plate_mask(rgb, ref, region, thr=16.0, close=3):
    """Pixels of the plate colour inside `region` (a dilated mask of the holder): the largest connected part."""
    d = colour_dist(lab_image(rgb), ref)
    m = ((d < thr) & region).astype(np.uint8)
    if close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    nl, lab_img, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if nl <= 1:
        return np.zeros(m.shape, bool)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return lab_img == k


@dataclass
class Hole:
    xy: np.ndarray
    radius: float
    px: int
    resid: float  # rms of the circle fit (m)
    contour: np.ndarray  # image contour (K, 2)


def holes(cam, plate, z, min_px=40, min_round=0.6, rgb=None):
    """Round regions the plate surrounds (not touching the image border), as circles in the plane z. -> [Hole]."""
    m = plate.astype(np.uint8)
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    if hier is None:
        return out
    H, W = plate.shape
    for k, c in enumerate(cs):
        if hier[0][k][3] < 0:  # an outer boundary
            continue
        area = cv2.contourArea(c)
        per = cv2.arcLength(c, True)
        if area < min_px or per <= 0:
            continue
        if 4 * math.pi * area / per ** 2 < min_round:
            continue
        pts = c[:, 0, :].astype(np.float64)
        if pts[:, 0].min() <= 1 or pts[:, 1].min() <= 1 or pts[:, 0].max() >= W - 2 or pts[:, 1].max() >= H - 2:
            continue
        # the contour runs on the hole's own pixels next to the plate: half a pixel inside the plate's edge
        P = cam.to_plane(pts[:, 0] + 0.5, pts[:, 1] + 0.5, z)[:, :2]
        cx, cy, R = circle_fit(P)
        res = float(np.sqrt(np.mean((np.hypot(P[:, 0] - cx, P[:, 1] - cy) - R) ** 2)))
        dist = float(np.linalg.norm(np.r_[cx, cy, z] - cam.pos))
        out.append(Hole(np.array([cx, cy]), R + 0.5 * dist / cam.K[0], int(area), res, pts))
    return out


def plate_height(views, z_lo=TZ + 0.005, z_hi=TZ + 0.18, res=0.002, pad=0.03):
    """Plane sweep: the height at which the plate masks of several calibrated views [(cam, mask)] agree best (mean IoU of their
    back-projections on a horizontal plane). The first view sets the area (its mask projected at mid height + pad). -> (z, iou, curve)."""
    cam0, m0 = views[0]
    vs, us = np.nonzero(m0)
    if len(us) < 50:
        return None, 0.0, []
    P0 = cam0.to_plane(us + 0.5, vs + 0.5, 0.5 * (z_lo + z_hi))[:, :2]
    lo, hi = np.nanmin(P0, 0) - pad, np.nanmax(P0, 0) + pad
    xs = np.arange(lo[0], hi[0], res)
    ys = np.arange(lo[1], hi[1], res)
    G = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)

    def occ(cam, m, z):
        P = np.c_[G, np.full(len(G), z)]
        u, v, d = cam.project(P)
        ok = (d > 0.02) & (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
        o = np.zeros(len(G), bool)
        o[ok] = m[v[ok].astype(int), u[ok].astype(int)]
        return o, ok

    def score(z):
        occs = [occ(c, m, z) for c, m in views]
        ious = []
        for (a, oka), (b, okb) in itertools.combinations(occs, 2):
            both = oka & okb
            inter = (a & b & both).sum()
            uni = ((a | b) & both).sum()
            ious.append(inter / max(uni, 1))
        return float(np.mean(ious))

    curve = [(z, score(z)) for z in np.arange(z_lo, z_hi, 0.003)]
    zb = max(curve, key=lambda t: t[1])[0]
    fine = [(z, score(z)) for z in np.arange(zb - 0.003, zb + 0.0031, 0.0005)]
    zb, sb = max(fine, key=lambda t: t[1])
    return float(zb), float(sb), curve


def plate_axes(cam, plate, z):
    """Centre (x, y), long-axis heading (rad, in (-pi/2, pi/2]) and the long / short extents of the plate in the plane z."""
    vs, us = np.nonzero(plate)
    P = cam.to_plane(us + 0.5, vs + 0.5, z)[:, :2]
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    e = v[:, 1]
    yaw = math.atan2(e[1], e[0])
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    e = np.array([math.cos(yaw), math.sin(yaw)])
    n = np.array([-e[1], e[0]])
    a, b = (P - c) @ e, (P - c) @ n
    c = c + 0.5 * (a.max() + a.min()) * e + 0.5 * (b.max() + b.min()) * n
    return c, yaw, float(a.max() - a.min()), float(b.max() - b.min())


def choose_holes(hs, n, r_rod, away, spacing=0.065, tol=0.0008):
    """n holes a rod of radius r_rod fits through, at least `spacing` apart if possible: preferring a set in one line across the
    direction `away` (unit xy; the hand comes in along it, so no inserted rod stands behind another), then the set farther along `away`.
    -> list of Hole (may be shorter than n)."""
    fit = [h for h in hs if h.radius >= r_rod - tol]
    if len(fit) <= n:
        return list(fit)
    away = np.asarray(away, dtype=np.float64)
    best = None
    for combo in itertools.combinations(fit, n):
        P = np.array([h.xy for h in combo])
        dmin = min(np.linalg.norm(a - b) for a, b in itertools.combinations(P, 2))
        depth = P @ away
        key = (min(dmin, spacing) >= spacing - 1e-6, -round(float(depth.max() - depth.min()), 2), round(min(dmin, 0.09), 2), float(depth.mean()))
        if best is None or key > best[0]:
            best = (key, combo)
    return list(best[1])


# ============================================================================================================== doing
@dataclass
class Taken:
    """A rod in the hand. In the hand frame (approach a, closing u, third axis w = a x u) the rod's axis passes through
    TCP + delta * a and runs along w (its plain end at -s from the TCP)."""

    arm: int
    rod: object
    s: float  # distance from the plain end to where the fingers hold it
    delta: float  # the rod's axis lies this far along the hand's approach from the TCP
    r: float  # radius from the finger opening
    reading: float
    R_grasp: torch.Tensor
    info: dict = field(default_factory=dict)

    def tcp_for_tip(self, tip_xyz, R):
        """TCP that puts the plain end at tip_xyz with the hand at rotation R (whose w axis is vertical, up)."""
        R = np.asarray(R, dtype=np.float64)
        return np.asarray(tip_xyz, dtype=np.float64) - self.delta * R[:, 0] + self.s * R[:, 2]

    def tip_of(self, p, R):
        R = np.asarray(R, dtype=np.float64)
        return np.asarray(p, dtype=np.float64) + self.delta * R[:, 0] - self.s * R[:, 2]


def grasp_rotation(d):
    """Hand straight down, closing axis across the rod (horizontal), and its third axis w along the rod towards the capped end: after a
    quarter turn about the closing axis the hand is level, pointing along the rod, the wrist camera on top and the plain end down."""
    d3 = np.array([d[0], d[1], 0.0])
    d3 /= np.linalg.norm(d3)
    a = np.array([0.0, 0.0, -1.0])
    u = np.cross(d3, a)  # a x u = d  <=>  u = d x a
    return frame_from_axes(a, u)


def level_rotation(psi):
    """Hand level, pointing at heading psi, closing axis horizontal, third axis (wrist camera side) up."""
    return side_rot(psi, 0.0, flip=False)


def finger_boxes(p, R, half, depth=0.03):
    """Sample points of the two open fingers of a downward hand at TCP p (the lowest `depth` of them)."""
    R = np.asarray(R, dtype=np.float64)
    a, u, w = R[:, 0], R[:, 1], R[:, 2]
    out = []
    for s in (-1.0, 1.0):
        for du in (0.0, 0.5 * FT, FT):
            for dw in np.linspace(-0.011, 0.011, 4):
                for da in np.linspace(TIP - depth, TIP, 4):
                    out.append(p + a * da + s * (half + du) * u + dw * w)
    return np.array(out)


def plan_grasp(arms, arm, rod, q_now, obstacles, fracs=(0.64, 0.6, 0.68, 0.56, 0.72, 0.52, 0.48, 0.44, 0.4, 0.36), above=0.004, clear=0.005,
               hover=0.08):
    """Where to take the rod: TCP on its axis at a fraction of its length from the plain end (above the middle first: it then hangs
    straight; nearer the plain end only when the fingers would touch something there), the fingers' lowest part clear of the obstacle
    points by `clear`; the IK for the hover pose and the grasp pose. -> dict or None."""
    R = grasp_rotation(rod.d)
    Rn = R.numpy().astype(np.float64)
    obs = None if obstacles is None or len(obstacles) == 0 else np.asarray(obstacles, dtype=np.float64)
    best = None
    for f in fracs:
        s = f * rod.length
        xy = rod.at(s)
        p = np.array([xy[0], xy[1], rod.z + above])
        for half in (rod.r + 0.016, rod.r + 0.010, rod.r + 0.007):
            if obs is not None:
                F = finger_boxes(p, Rn, half)
                dmin = float(np.min(np.linalg.norm(F[:, None, :] - obs[None], axis=-1)))
                if dmin < clear:
                    continue
            q_h, ok_h = arms.solve(arm, tuple(p + [0, 0, hover]), R, q_now, seeds=24, iters=60)
            if not ok_h:
                continue
            q_g, ok_g = arms.follow(arm, p, R, q_h, iters=40)
            if not ok_g:
                q_g, ok_g = arms.solve(arm, tuple(p), R, q_h, seeds=16, iters=60)
            if not ok_g:
                continue
            best = {"p": p, "R": R, "s": s, "half": half, "q_hover": q_h, "q": q_g, "frac": f}
            break
        if best is not None:
            break
    return best


def lag_z(arms, arm, q_cmd, q_meas):
    """How far the hand trails its command upwards (m): > 0 when something below stops it."""
    pc, _ = arms.fk(arm, q_cmd)
    pm, _ = arms.fk(arm, q_meas)
    return float(pm[2] - pc[2])


def rod_obstacle_points(rods, skip=None, step=0.01):
    """Points along the axes of lying rods (and around them at their radius): obstacles for the fingers."""
    out = []
    for k, rd in enumerate(rods):
        if k == skip or rd is None:
            continue
        n = np.array([-rd.d[1], rd.d[0]])
        for s in np.arange(-0.005, rd.length + 0.006, step):
            c = rd.at(s)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                off = rd.r * (math.cos(ang) * np.r_[n, 0.0] + math.sin(ang) * np.array([0, 0, 1.0]))
                out.append(np.r_[c, rd.z] + off)
    return np.array(out) if out else np.zeros((0, 3))


def box_points(centre, yaw, long, short, z_lo, z_hi, step=0.01):
    """Sample points on the outside of an upright box (x, y centre, heading of the long side)."""
    e = np.array([math.cos(yaw), math.sin(yaw)])
    n = np.array([-e[1], e[0]])
    out = []
    for z in np.arange(z_lo, z_hi + 1e-6, step):
        for a in np.arange(-0.5 * long, 0.5 * long + 1e-6, step):
            for b in (-0.5 * short, 0.5 * short):
                out.append(np.r_[centre + a * e + b * n, z])
        for b in np.arange(-0.5 * short, 0.5 * short + 1e-6, step):
            for a in (-0.5 * long, 0.5 * long):
                out.append(np.r_[centre + a * e + b * n, z])
    for a in np.arange(-0.5 * long, 0.5 * long + 1e-6, step):
        for b in np.arange(-0.5 * short, 0.5 * short + 1e-6, step):
            out.append(np.r_[centre + a * e + b * n, z_hi])
    return np.array(out)


def line_traj(arms, arm, q0, p0, p1, R0, R1=None, v=0.012, v_end=None, end_len=0.015, lim=0.08, eased=False, iters=12):
    """Joint waypoints of a straight Cartesian line (rotation slerped to R1 if given), like motion.Line but cheaper (warm-started IK
    with few iterations) and meant to run in a worker thread (ctx.call(..., pool="cpu")). -> (traj [q], ok)."""
    from ..motion import densify, ease, slerp_R

    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    R0 = np.asarray(R0.cpu().numpy() if hasattr(R0, "cpu") else R0, dtype=np.float64)
    R1 = None if R1 is None else np.asarray(R1.cpu().numpy() if hasattr(R1, "cpu") else R1, dtype=np.float64)
    length = float(np.linalg.norm(p1 - p0))
    rot_len = 0.0
    if R1 is not None:
        D = R0.T @ R1
        rot_len = math.acos(max(-1.0, min(1.0, (np.trace(D) - 1) / 2))) * 0.08
    total = max(length, rot_len)
    v_end = v_end or v
    s, stops = 0.0, []
    while s < total:
        s += v_end if total - s <= end_len else v
        stops.append(min(s, total))
    if eased and len(stops) > 2:
        stops = list(total * ease(len(stops)))
    q, ok, traj = torch.as_tensor(q0, dtype=torch.float32), True, []
    for st in stops or [0.0]:
        f = st / max(total, 1e-9)
        p = p0 + (p1 - p0) * f
        R = R0 if R1 is None else slerp_R(R0, R1, f)
        q, good = arms.follow(arm, p, torch.tensor(R, dtype=torch.float32), q, iters=iters)
        if not good:
            q, good = arms.follow(arm, p, torch.tensor(R, dtype=torch.float32), q, iters=40)
        ok &= good
        traj.append(q)
    if lim:
        traj = densify(q0, traj, lim)
    return traj, bool(ok)
