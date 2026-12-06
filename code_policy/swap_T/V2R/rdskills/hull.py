"""Shape from silhouettes: a voxel visual hull from two or more calibrated views (head + wrist looks), and simple primitives on it.

A voxel stays if, in every view whose image it falls in, it projects onto the object's mask (dilated a little) or onto a pixel marked
`unknown` (something else in front: another object, the robot). The head camera (60 deg down) fixes the footprint; a low wrist view
(20-40 deg down) bounds the height, which one view cannot give. Concavities are filled (a cup is solid), which is fine for grasping
across the outside. Harvested from ablation/meshfree/mfskills/hull.py. No mesh, no depth sensor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from scipy import ndimage
import torch

from .calib import TABLE_Z
from .cameras import Cam

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class View:
    cam: Cam
    mask: np.ndarray  # (H, W) bool, the object's silhouette
    unknown: np.ndarray | None = None  # (H, W) bool, pixels that may hide the object
    dilate: int = 2
    name: str = ""
    unknown_near: float = 0.0  # 'unknown' hides only what is farther than this from the camera (the hand's own fingers are ~8 cm away)
    truncated: bool = False  # the mask is cut by the image border: the thing goes on outside this view (it bounds nothing there)
    top_cut: bool | None = None  # the cut is on the side the world's up points to in this image (None: unknown, take `truncated`)

    @property
    def bounds_top(self):
        """Whether this view's silhouette shows where the thing ends upwards (a mask cut only at the sides or below still does)."""
        return not (self.truncated if self.top_cut is None else self.top_cut)


def up_cut(cam, mask, centre, px=2, dz=0.05):
    """Is `mask` cut by the image border on the side towards which the world's up points in `cam`'s image at the point `centre`?
    (A top-down view has no such side: any cut counts.)"""
    sides = {"top": bool(mask[:px].any()), "bottom": bool(mask[-px:].any()), "left": bool(mask[:, :px].any()), "right": bool(mask[:, -px:].any())}
    if not any(sides.values()):
        return False
    c = np.asarray(centre, dtype=np.float64)
    u, v, d = cam.project(np.array([c, c + np.array([0.0, 0.0, dz])]))
    du, dv = float(u[1] - u[0]), float(v[1] - v[0])
    n = math.hypot(du, dv)
    if n < 0.15 * cam.K[0] * dz / max(float(d[0]), 0.05):  # looking almost straight down
        return True
    cut = False
    if abs(dv) > 0.4 * n:
        cut |= sides["top"] if dv < 0 else sides["bottom"]
    if abs(du) > 0.4 * n:
        cut |= sides["left"] if du < 0 else sides["right"]
    return cut


def dil(m, px):
    if px <= 0:
        return m.astype(bool)
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)).astype(bool)


def cone_bounds(view: View, zmax=0.25, pad=0.015, table_z=TABLE_Z):
    """xy box of the view's mask cone between the table and table + zmax."""
    vs, us = np.nonzero(view.mask)
    pts = [view.cam.to_plane(us + 0.5, vs + 0.5, table_z), view.cam.to_plane(us + 0.5, vs + 0.5, table_z + zmax)]
    P = np.concatenate(pts)
    P = P[np.isfinite(P).all(1)]
    lo, hi = P[:, :2].min(0) - pad, P[:, :2].max(0) + pad
    return lo, hi


@dataclass
class Hull:
    points: np.ndarray  # (N, 3) voxel centres in env
    res: float
    seen_top: float = 0.0  # share of the top layer's voxels that some view other than the first saw (1: the height is measured)
    info: dict = field(default_factory=dict)

    @property
    def ok(self):
        return len(self.points) >= 8

    @property
    def top(self):
        return float(self.points[:, 2].max())

    @property
    def height(self):
        return self.top - TABLE_Z

    @property
    def centroid(self):
        return self.points.mean(0)

    def footprint_mask(self, res=0.001):
        xy = self.points[:, :2]
        lo = xy.min(0) - 2 * self.res
        n = np.ceil((xy.max(0) + 2 * self.res - lo) / res).astype(int) + 1
        img = np.zeros((n[1], n[0]), np.uint8)
        k = int(round(self.res / res / 2))
        ij = np.round((xy - lo) / res).astype(int)
        img[ij[:, 1], ij[:, 0]] = 1
        img = cv2.dilate(img, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        return img, lo[0], lo[1], res

    def rect(self, z_lo=None, z_hi=None):
        """Minimum-area rectangle of the footprint (or of a height band): centre (x, y), size (long, short), yaw of the long side."""
        P = self.points
        if z_lo is not None:
            P = P[P[:, 2] >= z_lo]
        if z_hi is not None:
            P = P[P[:, 2] <= z_hi]
        return rect_of(P[:, :2], pad=0.5 * self.res)

    def local(self, x, y):
        """Points relative to (x, y, table): what the grasp generator works on."""
        return self.points - np.array([x, y, TABLE_Z])

    def cut(self, zmax):
        self.points = self.points[self.points[:, 2] <= zmax]
        return self


def rect_of(xy, pad=0.0):
    """cv2.minAreaRect in metres -> (cx, cy), (long, short), yaw of the long side (rad, in (-pi/2, pi/2])."""
    xy = np.asarray(xy, dtype=np.float32)
    if len(xy) < 3:
        c = xy.mean(0) if len(xy) else np.zeros(2)
        return (float(c[0]), float(c[1])), (2 * pad, 2 * pad), 0.0
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy * 1000.0)
    a = math.radians(ang)
    if w < h:
        w, h = h, w
        a += math.pi / 2
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return (cx / 1000.0, cy / 1000.0), (w / 1000.0 + 2 * pad, h / 1000.0 + 2 * pad), a


def pca_yaw(xy):
    """Yaw of the principal axis and the axis ratio (>= 1)."""
    c = np.cov((np.asarray(xy) - np.mean(xy, 0)).T)
    w, v = np.linalg.eigh(c)
    a = math.atan2(v[1, 1], v[0, 1])
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return a, float(math.sqrt(max(w[1], 1e-12) / max(w[0], 1e-12)))


def circle_fit(xy):
    """Algebraic least-squares circle -> (cx, cy, r)."""
    xy = np.asarray(xy, dtype=np.float64)
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy**2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(s[0]), float(s[1]), float(math.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 0.0)))


def carve(views, bounds=None, res=0.0025, zmax=0.25, table_z=TABLE_Z, keep_largest=True, device=DEV, first_bounds_all=True, drop_unseen_above=True):
    """Visual hull of views[0]'s mask cone carved by every view. -> Hull.

    A voxel that falls outside a later view's image is not constrained by it. With drop_unseen_above, voxels that no later view saw and
    that lie above the highest voxel some later view did see (and accepted) are dropped: the looks are aimed at the object, so what
    rises out of their frustums along the first view's cone is not the object. The component kept is the largest one that touches the
    table (objects rest on it)."""
    if bounds is None:
        bounds = cone_bounds(views[0], zmax=zmax, table_z=table_z)
    lo, hi = bounds
    xs = torch.arange(lo[0] + res / 2, hi[0], res, device=device, dtype=torch.float32)
    ys = torch.arange(lo[1] + res / 2, hi[1], res, device=device, dtype=torch.float32)
    zs = torch.arange(table_z + res / 2, table_z + zmax, res, device=device, dtype=torch.float32)
    if len(xs) == 0 or len(ys) == 0:
        return Hull(np.zeros((0, 3)), res, 0.0, {"grid": [0, 0, 0], "n": 0})
    G = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), -1)
    shape = G.shape[:3]
    P = G.reshape(-1, 3)
    keep = torch.ones(len(P), dtype=torch.bool, device=device)
    seen_other = torch.zeros(len(P), dtype=torch.bool, device=device)
    for k, v in enumerate(views):
        m = dil(v.mask, v.dilate)
        mt = torch.as_tensor(m, device=device)
        u, w, d = v.cam.project_t(P)
        ui, vi = torch.floor(u).long(), torch.floor(w).long()
        inside = (d > 0.02) & (ui >= 0) & (ui < m.shape[1]) & (vi >= 0) & (vi < m.shape[0])
        ok = torch.zeros_like(keep)
        ok[inside] = mt[vi[inside], ui[inside]]
        if v.unknown is not None and (k > 0 or not first_bounds_all):
            ut = torch.as_tensor(dil(v.unknown, 1), device=device)
            hid = torch.zeros_like(keep)
            hid[inside] = ut[vi[inside], ui[inside]]
            ok |= hid & (d > v.unknown_near)
        if k == 0 and first_bounds_all:
            # the first view (head) sees the whole table: outside its image or its mask = not the object. Its 'unknown' is not used:
            # it would add the cones of whatever stands in front (pass a mask already completed across an occluder instead)
            keep &= inside & ok
        else:
            keep &= (~inside) | ok
            if v.bounds_top:  # a view whose silhouette is cut off upwards says nothing about how far the thing goes on
                seen_other |= inside
            # the camera body itself is in free space: nothing of the object within 3 cm of the optical centre or behind it
            cpos = torch.as_tensor(v.cam.pos, device=device, dtype=torch.float32)
            keep &= (P - cpos).norm(dim=-1) > 0.03
    info = {"grid": list(shape)}
    if drop_unseen_above and len(views) > 1:
        ks = keep & seen_other
        if ks.any():
            top_seen = float(P[ks, 2].max())
            keep &= seen_other | (P[:, 2] <= top_seen + 0.5 * res)
            info["top_seen"] = top_seen
    occ = keep.view(shape).cpu().numpy()
    if keep_largest and occ.any():
        lab, n = ndimage.label(occ)
        if n > 1:
            sizes = np.asarray(ndimage.sum(occ, lab, range(1, n + 1)))
            base = np.unique(lab[:, :, :2])
            base = base[base > 0]
            pick = base[np.argmax(sizes[base - 1])] if len(base) else 1 + int(np.argmax(sizes))
            occ = lab == pick
    idx = np.nonzero(occ.reshape(-1))[0]
    pts = P[torch.as_tensor(idx, device=device)].cpu().numpy().astype(np.float64)
    seen = seen_other.cpu().numpy()[idx]
    info["n"] = int(len(pts))
    st = 0.0
    if len(pts):
        top = pts[:, 2] > pts[:, 2].max() - 2.5 * res
        st = float(seen[top].mean()) if top.any() else 0.0
    return Hull(pts, res, st, info)


def view_elevation(cam: Cam):
    """Angle of the camera's view direction below the horizontal (deg): 90 = straight down."""
    return math.degrees(math.asin(max(-1.0, min(1.0, -float(cam.view_dir[2])))))


COVER = float(__import__("os").environ.get("RDSK_COVER", 0.997))  # 0.985 left the top 6 mm low on held-out objects, 0.997 3 mm


def visible_from(points, cam: Cam, res, slack=1.5):
    """(N,) bool: hull voxels that `cam` would see (the first hull voxel along its ray, within `slack` voxels). For a camera looking
    down this separates the outline seen from above from the 'skirt' the hull keeps beneath it (hidden behind the rim or the top edge)."""
    if len(points) == 0:
        return np.zeros(0, bool)
    u, v, d = cam.project(points)
    ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
    inside = (d > 0.02) & (ui >= 0) & (ui < cam.W) & (vi >= 0) & (vi < cam.H)
    dimg = np.full((cam.H, cam.W), 1e6, np.float32)
    np.minimum.at(dimg, (vi[inside], ui[inside]), d[inside].astype(np.float32))
    k = int(math.ceil(res * cam.K[0] / max(float(np.median(d[inside])) if inside.any() else 1.0, 0.05))) + 1
    dimg = cv2.erode(dimg, np.ones((k, k), np.uint8))
    vis = np.ones(len(points), bool)  # outside the image: not known to be hidden
    vis[inside] = d[inside] <= dimg[vi[inside], ui[inside]] + slack * res
    return vis


def tighten_top(points, views, res, table_z=TABLE_Z, cover=None, max_elev=42.0, device=DEV):
    """The silhouette-tight top of a visual hull: the lowest height H such that the hull below H still covers every view's mask.

    A visual hull of an object seen only from above its top has a wedge over every flat top face (as tall as the face is deep): those
    voxels are consistent with the silhouettes but not needed by them. Each mask pixel needs some hull voxel on its ray; the lowest
    voxel on each pixel's ray gives a height image, and the hull is cut at the `cover` quantile of it over the mask, taken as the
    maximum over the views. With a low view (elevation <= max_elev deg) beside the head view this is the true top of a box-like or
    rimmed object (the far top edge in the low view can only be covered at the true height); without a low view the cut would collapse
    towards the table, so nothing is done. -> (points below the cut, H or None, per-view info)."""
    if len(points) < 8 or len(views) < 2 or not any(view_elevation(v.cam) <= max_elev and v.bounds_top for v in views[1:]):
        return points, None, {}
    cover = COVER if cover is None else cover
    P = torch.as_tensor(points, dtype=torch.float32, device=device)
    z = P[:, 2]
    H, info = table_z + res, {}
    for v in views:
        if not v.bounds_top:
            continue
        u, w, d = v.cam.project_t(P)
        ui, vi = torch.floor(u).long(), torch.floor(w).long()
        hh, ww = v.mask.shape
        inside = (d > 0.02) & (ui >= 0) & (ui < ww) & (vi >= 0) & (vi < hh)
        if int(inside.sum()) < 10:
            continue
        zimg = torch.full((hh * ww,), 1e6, dtype=torch.float32, device=device)
        zimg = zimg.scatter_reduce(0, (vi * ww + ui)[inside], z[inside], reduce="amin").view(hh, ww).cpu().numpy()
        k = int(math.ceil(res * v.cam.K[0] / max(float(d[inside].median()), 0.05))) + 1  # pixels one voxel covers
        zimg = cv2.erode(zimg, np.ones((k, k), np.uint8))
        m = v.mask if v.unknown is None else (v.mask & ~v.unknown)
        vals = zimg[m]
        if vals.size < 20:
            continue
        fin = vals < 1e5
        if fin.mean() < 0.9:  # the hull does not explain this mask (wrong association or a cut-off object): no constraint from it
            info[v.name] = {"covered": round(float(fin.mean()), 2)}
            continue
        q = float(np.quantile(vals[fin], min(1.0, cover / max(float(fin.mean()), 1e-6))))
        info[v.name] = {"covered": round(float(fin.mean()), 3), "need": round(q - table_z, 4)}
        H = max(H, q)
    keep = points[:, 2] <= H + 0.5 * res
    return points[keep], H, info


def height_from_two_views(head: View, wrist: View, table_z=TABLE_Z, zmax=0.3, res=0.002):
    """Object top height from the head cone and a wrist silhouette: the highest voxel that both views accept (a cheap carve, 2 mm)."""
    h = carve([head, wrist], zmax=zmax, res=res, table_z=table_z)
    return (h.height, h.seen_top) if h.ok else (None, 0.0)
