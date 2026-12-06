"""Planar (table-plane) geometry from images, for things that are moved on the table: metric rasters of masks on horizontal planes,
the footprint of an upright body from one oblique view, SE(2) registration of outlines (track a shape seen before; find the transform
that lays one outline on another, e.g. a block on its target pad), outline polygons and convex-hull edges (where to push).

World frame = env frame. A Raster covers a square around `centre`; row r, column c is the point
(centre.x - span/2 + (c + 0.5) res, centre.y - span/2 + (r + 0.5) res): rows grow with y, columns with x (no flip).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from . import calib
from .cameras import Cam, topview

TZ = calib.TABLE_Z


@dataclass
class Raster:
    img: np.ndarray  # (n, n) bool
    centre: np.ndarray  # (2,) world
    span: float
    res: float
    valid: np.ndarray | None = None  # (n, n) bool: where the views could see (None: everywhere)

    @property
    def n(self):
        return self.img.shape[0]

    def to_world(self, cols, rows):
        return np.stack((self.centre[0] - self.span / 2 + (np.asarray(cols, dtype=np.float64) + 0.5) * self.res,
                         self.centre[1] - self.span / 2 + (np.asarray(rows, dtype=np.float64) + 0.5) * self.res), -1)

    def to_px(self, xy):
        xy = np.asarray(xy, dtype=np.float64)
        return (xy - (self.centre - self.span / 2)) / self.res - 0.5  # (col, row)

    def points(self):
        r, c = np.nonzero(self.img)
        return self.to_world(c, r)

    def centroid(self):
        P = self.points()
        return P.mean(0) if len(P) else np.array(self.centre, dtype=np.float64)

    @property
    def area(self):
        return float(self.img.sum()) * self.res ** 2

    def resample(self, centre, span, res):
        """This raster on another grid (nearest)."""
        n = int(round(span / res))
        cs, rs = np.meshgrid(np.arange(n), np.arange(n))
        xy = np.stack((centre[0] - span / 2 + (cs + 0.5) * res, centre[1] - span / 2 + (rs + 0.5) * res), -1)
        px = self.to_px(xy)
        ci, ri = np.round(px[..., 0]).astype(int), np.round(px[..., 1]).astype(int)
        ok = (ci >= 0) & (ci < self.n) & (ri >= 0) & (ri < self.n)
        img = np.zeros((n, n), bool)
        img[ok] = self.img[ri[ok], ci[ok]]
        val = None
        if self.valid is not None:
            val = np.zeros((n, n), bool)
            val[ok] = self.valid[ri[ok], ci[ok]]
        return Raster(img, np.asarray(centre, dtype=np.float64), span, res, val)


def raster_of_points(xy, point_res, centre=None, span=0.24, res=0.0005):
    """Raster of a set of table points (e.g. the columns of a hull, `point_res` apart)."""
    xy = np.asarray(xy, dtype=np.float64)
    centre = xy.mean(0) if centre is None else np.asarray(centre, dtype=np.float64)
    n = int(round(span / res))
    img = np.zeros((n, n), np.uint8)
    px = np.round((xy - (centre - span / 2)) / res - 0.5).astype(int)
    ok = (px[:, 0] >= 0) & (px[:, 0] < n) & (px[:, 1] >= 0) & (px[:, 1] < n)
    img[px[ok, 1], px[ok, 0]] = 1
    k = int(math.ceil(point_res / res)) + 1
    img = cv2.dilate(img, np.ones((k, k), np.uint8))
    img = cv2.erode(img, np.ones((max(1, k // 2), max(1, k // 2)), np.uint8))
    return Raster(img.astype(bool), centre, span, res)


def plane_raster(cam: Cam, mask, z, centre, span, res=0.0005, exclude=None):
    """The mask warped onto the horizontal plane z. valid = inside the image and not on `exclude` (the robot's own hand)."""
    img, valid = topview(mask.astype(np.uint8) * 255, cam, centre, 0.0, z, (span, span), res)
    if exclude is not None:
        ex, _ = topview(exclude.astype(np.uint8) * 255, cam, centre, 0.0, z, (span, span), res)
        valid = valid & (ex < 128)
    return Raster(img > 127, np.asarray(centre, dtype=np.float64), span, res, valid)


def footprint(views, height, centre, span=0.24, res=0.0005, table_z=TZ):
    """Footprint of an upright body (vertical walls) of the given height from oblique views [(cam, mask, exclude or None)]: a table point
    belongs to it iff, in every view that sees it, both the point on the table and the point `height` above it fall inside the mask
    (the visible side wall, which makes the plain projection too long on the camera's side, is cut off). height 0 = something flat."""
    n = int(round(span / res))
    F = np.ones((n, n), bool)
    V = np.zeros((n, n), bool)
    for cam, mask, exclude in views:
        A = plane_raster(cam, mask, table_z + 0.0003, centre, span, res, exclude)
        ok = A.img | ~A.valid
        val = A.valid
        if height > 0.002:
            B = plane_raster(cam, mask, table_z + height, centre, span, res, exclude)
            ok &= B.img | ~B.valid
            val = val & B.valid
        F &= ok
        V |= val
    F &= V
    F = cv2.morphologyEx(F.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nl, lab, st, _ = cv2.connectedComponentsWithStats(F, 8)
    if nl > 2:
        F = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return Raster(F.astype(bool), np.asarray(centre, dtype=np.float64), span, res, V)


def _warp(img, theta, c, shift, out_n):
    """img rotated by theta (world sense) about pixel c (col, row), then shifted by `shift` px."""
    cs, sn = math.cos(theta), math.sin(theta)
    M = np.array([[cs, -sn, c[0] - cs * c[0] + sn * c[1] + shift[0]], [sn, cs, c[1] - sn * c[0] - cs * c[1] + shift[1]]], dtype=np.float64)
    return cv2.warpAffine(img, M, (out_n, out_n), flags=cv2.INTER_NEAREST)


def register(src: Raster, dst: Raster, yaw0=0.0, yaw_span=math.pi, coarse_deg=3.0, res=0.001, fine_shift=0.006, min_iou=0.0):
    """The rigid motion in the plane that lays `src` on `dst`, by the best overlap (IoU over dst's valid pixels):
        x' = R(theta) (x - c) + c + t,   c = src's centroid.
    Searches theta in yaw0 +- yaw_span (coarse steps, centroids aligned), then refines theta (0.25 deg) and t (1 mm, then 0.5 mm).
    -> dict(theta, t (2,), c (2,), iou, centre (2,) = where src's centroid lands)."""
    if src.img.sum() < 10 or dst.img.sum() < 10:
        return None
    span = max(src.span, dst.span)
    c_s, c_d = src.centroid(), dst.centroid()
    S = src.resample(c_s, span, res)  # each shape on a grid centred on its own centroid
    D = dst.resample(c_d, span, res)
    n = D.n
    valid = D.valid if D.valid is not None else np.ones_like(D.img)
    s_img = S.img.astype(np.uint8)
    mid = np.array([(n - 1) / 2.0, (n - 1) / 2.0])

    def score(theta, shift):
        w = _warp(s_img, theta, mid, shift, n).astype(bool)
        inter = float((w & D.img & valid).sum())
        union = float(((w | D.img) & valid).sum())
        return inter / max(union, 1.0)

    base = np.zeros(2)
    best = (-1.0, yaw0, base)
    k = int(round(math.degrees(yaw_span) / coarse_deg))
    for i in range(-k, k + 1):
        th = yaw0 + math.radians(i * coarse_deg)
        s = score(th, base)
        if s > best[0]:
            best = (s, th, base)
    # refine: theta and translation together, three passes
    for step_th, step_px, rng in ((math.radians(1.0), 2.0, 3), (math.radians(0.25), 1.0, 3), (math.radians(0.25), 0.5, 2)):
        s0, th0, sh0 = best
        for i in range(-3, 4):
            th = th0 + i * step_th
            for dx in range(-rng, rng + 1):
                for dy in range(-rng, rng + 1):
                    sh = sh0 + np.array([dx, dy]) * step_px
                    s = score(th, sh)
                    if s > best[0]:
                        best = (s, th, sh)
    iou, theta, shift = best
    if iou < min_iou:
        return None
    t = (c_d - c_s) + shift * res
    theta = (theta + math.pi) % (2 * math.pi) - math.pi
    return {"theta": float(theta), "t": t, "c": c_s, "iou": float(iou), "centre": c_s + t}


def apply(T, xy):
    """Points moved by a registration result."""
    cs, sn = math.cos(T["theta"]), math.sin(T["theta"])
    R = np.array([[cs, -sn], [sn, cs]])
    return (np.asarray(xy, dtype=np.float64) - T["c"]) @ R.T + T["c"] + T["t"]


def move_raster(src: Raster, T, centre=None, span=None):
    """`src` after the motion T, on a grid around `centre`."""
    centre = np.asarray(T["centre"] if centre is None else centre, dtype=np.float64)
    span = span or src.span
    P = apply(T, src.points())
    n = int(round(span / src.res))
    img = np.zeros((n, n), np.uint8)
    px = np.round((P - (centre - span / 2)) / src.res - 0.5).astype(int)
    ok = (px[:, 0] >= 0) & (px[:, 0] < n) & (px[:, 1] >= 0) & (px[:, 1] < n)
    img[px[ok, 1], px[ok, 0]] = 1
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return Raster(img.astype(bool), centre, span, src.res)


def outline(r: Raster, eps=0.001):
    """The outline polygon (K, 2) in the world (largest contour, simplified to eps metres), counter-clockwise."""
    cs, _ = cv2.findContours(r.img.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2))
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, eps / r.res, True)[:, 0, :].astype(np.float64)
    P = r.to_world(c[:, 0], c[:, 1])
    area2 = float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    return P if area2 > 0 else P[::-1]


@dataclass
class HullEdge:
    a: np.ndarray  # end points (counter-clockwise order)
    b: np.ndarray
    n_in: np.ndarray  # unit normal pointing into the shape: the direction a push on this edge moves it
    length: float
    s_c: float  # where the centroid projects on the edge, 0 (at a) .. 1 (at b)
    solid: float  # share of the edge that lies on the shape's own boundary (1: a flat side; ~0: it spans a concavity)


def hull_edges(r: Raster, min_len=0.012):
    """Edges of the shape's convex hull: the places where a straight pusher can rest against it. A push along n_in on an edge with
    0 < s_c < 1 (the centroid between the two contact points) translates the shape without turning it; a push near one end turns it."""
    P = r.points()
    if len(P) < 10:
        return [], np.zeros(2)
    c = P.mean(0)
    H = cv2.convexHull(P.astype(np.float32))[:, 0, :].astype(np.float64)
    area2 = float(np.sum(H[:, 0] * np.roll(H[:, 1], -1) - np.roll(H[:, 0], -1) * H[:, 1]))
    if area2 < 0:
        H = H[::-1]
    H = cv2.approxPolyDP(H.astype(np.float32)[:, None, :], 0.0015, True)[:, 0, :].astype(np.float64)
    out = []
    for a, b in zip(H, np.roll(H, -1, 0)):
        L = float(np.linalg.norm(b - a))
        if L < min_len:
            continue
        t = (b - a) / L
        n_in = np.array([-t[1], t[0]])  # counter-clockwise polygon: the inside is to the left
        s_c = float((c - a) @ t) / L
        # solid: sample just inside the edge
        ss = np.linspace(0.08, 0.92, 15)
        pts = a + np.outer(ss, b - a) + n_in * 0.0015
        px = np.round(r.to_px(pts)).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < r.n) & (px[:, 1] >= 0) & (px[:, 1] < r.n)
        solid = float(r.img[px[ok, 1], px[ok, 0]].mean()) if ok.any() else 0.0
        out.append(HullEdge(a, b, n_in, L, s_c, solid))
    return out, c


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
