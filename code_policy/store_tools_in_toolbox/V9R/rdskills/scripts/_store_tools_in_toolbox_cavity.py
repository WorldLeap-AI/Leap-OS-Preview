"""Helpers for scripts/store_tools_in_toolbox.py (only that script uses them): the inside of an open case from calibrated views, and
where each measured thing fits into it.

- survey poses: both wrist cameras above the case, looking down at its middle from the left and from the right (known poses: FK x
  hand-eye), so that the two views have a wide baseline.
- height map of the case's inside (`height_map`): a multi-view plane sweep (each view warped onto horizontal planes z; a cell's height
  is the plane on which the views agree best, by normalised cross-correlation of small windows) and the monocular depth model on the
  same images, rescaled to the calibrated table (dense, but only a coarse estimate). Concavities (cut-outs, pockets) are what a
  visual hull cannot see; this sees them from parallax and from the image.
- fit (`fit_all`): every measured footprint (the outline of a thing seen from above) is slid and turned over the map; a pose is good
  when the footprint lies over low ground (it will sink in), the ground right around it is high (the pocket is shaped like it: that is
  what "its matching place" means) and it stays inside the case. All things are placed together, without overlaps, best total first.
Nothing here knows which things are in the case or where its pockets are: everything comes from the images.
"""

from __future__ import annotations

import itertools
import math

import cv2
import numpy as np

from .. import calib
from ..cameras import topview

TZ = calib.TABLE_Z


# ---------------------------------------------------------------------------------------------------------------- survey poses


SURVEY_SPOTS = {  # camera offsets from the case middle (x on the arm's own side, y), tried in order; 30 cm above the rim
    "front": ((0.07, -0.10), (0.05, -0.12), (0.09, -0.07), (0.04, -0.06)),
    "back": ((0.07, 0.04), (0.05, 0.06), (0.09, 0.02), (0.04, 0.0)),
}


def plan_survey(rig, arm, centre, top_z, q_near, spot="front", obstacles=None):
    """Wrist-camera pose above the case for `arm`, on the arm's own side of the case middle, in front of it or behind it (several
    views from well apart: a deep narrow pocket's floor is hidden by its walls from some of them), looking at the middle.
    -> (q, E) or None."""
    side = -1.0 if arm == 0 else 1.0
    target = np.array([centre[0], centre[1], top_z - 0.02])
    for up in (0.30, 0.26, 0.34):
        for dx, dy in SURVEY_SPOTS[spot]:
            pos = np.array([centre[0] + side * dx, centre[1] + dy, top_z + up])
            got = rig.solve_view(arm, pos, target, q_near, rolls=(0.0, 0.5, -0.5, 1.0, -1.0, 1.57, -1.57, 3.14), obstacles=obstacles)
            if got is not None:
                return got
    return None


# ---------------------------------------------------------------------------------------------------------------- height map


def _gray(rgb, feat="gray"):
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    if feat == "grad":  # gradient magnitude: smooth shading drops out, outlines stay
        g = cv2.GaussianBlur(g, (0, 0), 1.0)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        g = np.sqrt(gx * gx + gy * gy)
    elif feat == "log":  # band-pass (difference of Gaussians): local structure, no absolute brightness
        g = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 4.0)
    return g


def grid_xy(centre, span, res):
    n = int(round(span / res))
    cs, rs = np.meshgrid(np.arange(n), np.arange(n))
    X = centre[0] - span / 2 + (cs + 0.5) * res
    Y = centre[1] - span / 2 + (rs + 0.5) * res
    return X, Y


def plane_sweep(views, centre, span, res, z_lo, z_hi, dz=0.002, win=7, min_tex=0.012, best_pair=True, feat="gray", sat=0.97, sgm=None):
    """Height of each grid cell from photo-consistency on horizontal planes. views: [(Cam, rgb, bad mask or None)] (bad: pixels to
    ignore, e.g. the robot). Grid: rows = y, cols = x around `centre` (planar.Raster convention).
    best_pair: a cell's cost on a plane is that of the pair of views that agree best there (walls hide the floor of a deep pocket
    from some views; the pair that both see it decides), else the texture-weighted mean over all pairs.
    -> (height (n, n) env z, confidence (n, n) >= 0, cost volume (L, n, n), zs)."""
    zs = np.arange(z_lo, z_hi + 1e-9, dz)
    n = int(round(span / res))
    G = []
    for cam, rgb, bad in views:  # saturated pixels (specular highlights move with the viewpoint) are not matched
        hl = cv2.dilate((rgb.max(-1) >= int(255 * sat)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        G.append((_gray(rgb, feat), cam, hl if bad is None else (bad | hl)))
    pairs = list(itertools.combinations(range(len(G)), 2))
    cost = np.full((len(zs), n, n), 1.0, np.float32)
    wsum = np.zeros((len(zs), n, n), np.float32)
    k = (win, win)
    for li, z in enumerate(zs):
        W = []
        for g, cam, bad in G:
            img, val = topview(g, cam, centre, 0.0, z, (span, span), res)
            if bad is not None:
                b, _ = topview(bad.astype(np.float32), cam, centre, 0.0, z, (span, span), res)
                val = val & (b < 0.5)
            val = cv2.erode(val.astype(np.uint8), np.ones(k, np.uint8)).astype(bool)
            m = cv2.boxFilter(img, -1, k)
            v = np.maximum(cv2.boxFilter(img * img, -1, k) - m * m, 0.0)
            W.append((img, m, v, val))
        num = np.zeros((n, n), np.float32)
        den = np.zeros((n, n), np.float32)
        low = np.full((n, n), 2.0, np.float32)
        for i, j in pairs:
            a, ma, va, oka = W[i]
            b, mb, vb, okb = W[j]
            cab = cv2.boxFilter(a * b, -1, k) - ma * mb
            zncc = cab / np.sqrt(np.maximum(va * vb, 1e-10))
            tex = np.sqrt(np.minimum(va, vb))
            good = oka & okb & (tex > min_tex)
            w = np.where(good, tex, 0.0).astype(np.float32)
            num += w * (1.0 - zncc)
            den += w
            low = np.where(good, np.minimum(low, 1.0 - zncc), low)
        if best_pair:
            cost[li] = np.where(low < 2.0, low, 1.0)
        else:
            cost[li] = np.where(den > 0, num / np.maximum(den, 1e-9), 1.0)
        wsum[li] = den
    if sgm:
        cost = sgm_aggregate(cost, p1=sgm[0], p2=sgm[1])
    best = np.argmin(cost, 0)
    h = zs[best]
    c0 = np.take_along_axis(cost, best[None], 0)[0]
    # confidence: how much worse the planes more than 6 mm away are than the best one
    far = cost.copy()
    L = len(zs)
    idx = np.arange(L)[:, None, None]
    far[np.abs(idx - best[None]) <= max(1, int(round(0.006 / dz)))] = 2.0
    conf = np.clip(far.min(0) - c0, 0.0, None) * (np.take_along_axis(wsum, best[None], 0)[0] > 0)
    return h.astype(np.float32), conf.astype(np.float32), cost, zs


def sgm_aggregate(cost, p1=0.05, p2=0.4, dirs=((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1))):
    """Semi-global aggregation of a cost volume (L, n, n) along 8 directions (Hirschmueller's SGM): flat, texture-less cells take the
    height their neighbours support; a change of one level costs p1, a jump p2. -> aggregated volume (sum over directions)."""
    L, n, m = cost.shape
    C_ = np.moveaxis(cost, 0, -1).astype(np.float32)  # (n, m, L)
    total = np.zeros_like(C_)
    for dr, dc in dirs:
        A = np.zeros_like(C_)
        if dr != 0 and dc == 0:
            rows = range(n) if dr > 0 else range(n - 1, -1, -1)
            prev = None
            for r in rows:
                cur = C_[r]
                if prev is None:
                    A[r] = cur
                else:
                    mn = prev.min(-1, keepdims=True)
                    up = np.concatenate((prev[:, 1:], np.full((m, 1), np.inf, np.float32)), -1)
                    dn = np.concatenate((np.full((m, 1), np.inf, np.float32), prev[:, :-1]), -1)
                    A[r] = cur + np.minimum(np.minimum(prev, np.minimum(up, dn) + p1), mn + p2) - mn
                prev = A[r]
        elif dc != 0 and dr == 0:
            cols = range(m) if dc > 0 else range(m - 1, -1, -1)
            prev = None
            for c in cols:
                cur = C_[:, c]
                if prev is None:
                    A[:, c] = cur
                else:
                    mn = prev.min(-1, keepdims=True)
                    up = np.concatenate((prev[:, 1:], np.full((n, 1), np.inf, np.float32)), -1)
                    dn = np.concatenate((np.full((n, 1), np.inf, np.float32), prev[:, :-1]), -1)
                    A[:, c] = cur + np.minimum(np.minimum(prev, np.minimum(up, dn) + p1), mn + p2) - mn
                prev = A[:, c]
        else:  # diagonals: sweep rows, the previous cell is one column over
            rows = range(n) if dr > 0 else range(n - 1, -1, -1)
            prev = None
            for r in rows:
                cur = C_[r]
                if prev is None:
                    A[r] = cur
                else:
                    sh = np.full_like(prev, 0.0)
                    if dc > 0:
                        sh[1:] = prev[:-1]
                        sh[0] = prev[0]
                    else:
                        sh[:-1] = prev[1:]
                        sh[-1] = prev[-1]
                    mn = sh.min(-1, keepdims=True)
                    up = np.concatenate((sh[:, 1:], np.full((m, 1), np.inf, np.float32)), -1)
                    dn = np.concatenate((np.full((m, 1), np.inf, np.float32), sh[:, :-1]), -1)
                    A[r] = cur + np.minimum(np.minimum(sh, np.minimum(up, dn) + p1), mn + p2) - mn
                prev = A[r]
        total += A
    return np.moveaxis(total, -1, 0) / len(dirs)


# ---------------------------------------------------------------------------------------------------------------- optional: multi-view model
# A generic pretrained multi-view geometry model (VGGT-1B) through the skills library's optional wrapper rdskills.mv_vggt (requests R4:
# available() -> bool, depths(rgbs, size) -> (depth (S, H, W) in one shared scale, conf (S, H, W), ...) or None). Not installed: the
# caller uses the plane sweep. Held-out (s101 10-19, 4 survey views, against the true case map): height error median 8 mm / p90 16 mm,
# low-ground IoU 0.85 (plane sweep: 4 / 37 mm, 0.53); true outlines fitted into it land in their own slot 24/40 (sweep: almost none).


def vggt_available():
    try:
        from .. import mv_vggt as MV
    except ImportError:
        return False
    try:
        return bool(MV.available())
    except Exception:
        return False


def vggt_depths(rgbs, size=518):
    """Depth (one shared arbitrary scale, along each camera's axis) and confidence for several views of one scene, at image size."""
    from .. import mv_vggt as MV

    out = MV.depths(list(rgbs), size=size)
    if out is None:
        raise RuntimeError(f"multi-view depth unavailable: {MV.why()}")
    return np.asarray(out[0], np.float32), np.asarray(out[1], np.float32)


def _plane_rows(depth, cam, mask, z_target, n_max=15000):
    vs, us = np.nonzero(mask & np.isfinite(depth))
    if len(vs) > n_max:
        sel = np.random.default_rng(0).choice(len(vs), n_max, replace=False)
        vs, us = vs[sel], us[sel]
    rays = cam.rays(us + 0.5, vs + 0.5)
    k = rays[:, 2] / np.maximum(rays @ cam.view_dir, 1e-6)
    return depth[vs, us].astype(np.float64) * k, k, np.full(len(vs), z_target - cam.pos[2])


def vggt_heights(views, case_points, rim_points, centre, span, res, conf_pct=30.0):
    """Height map of the grid from VGGT depth of the survey views: one scale + offset for all views (VGGT's depths share a scale),
    fitted on the bare table around the case (known height) and on the case's rim (its measured top): two known heights fix the
    scale. Confident pixels inside the case go on the grid; per-cell median over views. -> (height (n, n), info)."""
    from .. import depth as D

    d, c = vggt_depths([rgb for _, rgb, _ in views])
    rows, tms = [], []
    for k, (cam, rgb, bad) in enumerate(views):
        tm = D.bare_table_mask(cam, [cam.silhouette(case_points, dilate=8)], bad, margin_px=6)
        tms.append(tm)
        rows.append(_plane_rows(d[k], cam, tm, TZ))
        if rim_points is not None and len(rim_points):
            rm = cam.silhouette(rim_points, dilate=1)
            if bad is not None:
                rm &= ~bad
            rows.append(_plane_rows(d[k], cam, rm, float(rim_points[:, 2].mean())))
    dk = np.concatenate([r[0] for r in rows])
    kk = np.concatenate([r[1] for r in rows])
    y = np.concatenate([r[2] for r in rows])
    good = np.isfinite(dk)
    a, b = 1.0, 0.0
    for _ in range(3):
        a, b = np.linalg.lstsq(np.stack((dk[good], kk[good]), 1), y[good], rcond=None)[0]
        r = np.abs(a * dk + b * kk - y)
        good = good & (r < max(0.004, float(np.percentile(r[good], 70))))
    per = []
    for k, (cam, rgb, bad) in enumerate(views):
        ok = c[k] >= np.percentile(c[k], conf_pct)
        inside = cam.silhouette(case_points, dilate=2) & ok
        if bad is not None:
            inside &= ~bad
        per.append(mono_heights(rgb, cam, a * d[k] + b, centre, span, res, tms[k], inside))
    with np.errstate(all="ignore"):
        h = np.nanmedian(np.stack(per), 0)
    return fill_nan(h.astype(np.float32), iters=60), {"a": round(float(a), 4), "b": round(float(b), 4), "inliers": int(good.sum())}


def rim_points(centre, size, yaw, z, inset=0.004, n=60):
    """Points along the case's rim (its outline shrunk by `inset`) at height z."""
    cs, sn = math.cos(yaw), math.sin(yaw)
    out = []
    for f in np.linspace(-0.5, 0.5, n):
        for lx, ly in ((f * size[0], 0.5 * size[1] - inset), (f * size[0], -0.5 * size[1] + inset), (0.5 * size[0] - inset, f * size[1]), (-0.5 * size[0] + inset, f * size[1])):
            out.append((centre[0] + lx * cs - ly * sn, centre[1] + lx * sn + ly * cs, z))
    return np.array(out)


def low_map_levels(h, inside, lo_pct=5.0, hi_pct=97.0):
    """Low-ground map with the floor and top read off the map itself (a map whose relief is squashed, as VGGT's is, keeps its
    shape: half way between its own floor and top still separates pockets from ridges)."""
    ins = inside > 0.5
    fl = float(np.nanpercentile(h[ins], lo_pct))
    tp = float(np.nanpercentile(h[ins], hi_pct))
    return low_map(h, tp, fl), fl, tp


def orthophoto(views, h, centre, span, res):
    """Grey top-down image of the grid: each cell sampled in every view at the cell's own height (from a height map h), averaged
    (pixels the views cannot use are left out). The edges of raised parts line up across views only at their true height, so this
    image's edges sit where the map's edges should be."""
    n = h.shape[0]
    X, Y = grid_xy(centre, span, res)
    P = np.stack((X, Y, h), -1).reshape(-1, 3)
    acc = np.zeros(n * n, np.float32)
    cnt = np.zeros(n * n, np.float32)
    for cam, rgb, bad in views:
        g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        u, v, d = cam.project(P)
        ok = (d > 0.02) & (u >= 0) & (u < g.shape[1] - 1) & (v >= 0) & (v < g.shape[0] - 1) & np.isfinite(P[:, 2])
        ui, vi = u[ok].astype(int), v[ok].astype(int)
        if bad is not None:
            keep = ~bad[vi, ui]
            idx = np.nonzero(ok)[0][keep]
            ui, vi = ui[keep], vi[keep]
        else:
            idx = np.nonzero(ok)[0]
        acc[idx] += g[vi, ui]
        cnt[idx] += 1
    out = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).reshape(n, n)
    return fill_nan(out.astype(np.float32), iters=20)


def guided(p, I, r=4, eps=1e-3):
    """Guided filter (He et al.): p smoothed so that its edges follow the guide image I. r: box radius in cells."""
    k = (2 * r + 1, 2 * r + 1)
    I = np.nan_to_num(I.astype(np.float32), nan=float(np.nanmean(I)))
    p = np.nan_to_num(p.astype(np.float32), nan=float(np.nanmedian(p)))
    mI, mp = cv2.boxFilter(I, -1, k), cv2.boxFilter(p, -1, k)
    cIp = cv2.boxFilter(I * p, -1, k) - mI * mp
    vI = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cIp / (vI + eps)
    b = mp - a * mI
    return (cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)).astype(np.float32)


def case_outline(views, masks, top_z, centre, span, res=0.001):
    """The case's outline seen from above: its mask in every survey view put on the plane of its rim and intersected (each view's
    mask is too large on its own: the outer wall below the rim shows on the side facing the camera). -> ((cx, cy), (long, short),
    yaw, footprint raster) or None."""
    n = int(round(span / res))
    acc = None
    for (cam, rgb, bad), m in zip(views, masks):
        if m is None:
            continue
        R = topview(m.astype(np.float32), cam, centre, 0.0, top_z, (span, span), res)[0] > 0.5
        acc = R if acc is None else (acc & R)
    if acc is None or acc.sum() < 100:
        return None
    acc = cv2.morphologyEx(acc.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    nl, lab, st, _ = cv2.connectedComponentsWithStats(acc, 8)
    if nl < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    rr, cc = np.nonzero(lab == k)
    xy = np.stack((centre[0] - span / 2 + (cc + 0.5) * res, centre[1] - span / 2 + (rr + 0.5) * res), 1).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy * 1000.0)
    a = math.radians(ang)
    if w < h:
        w, h = h, w
        a += math.pi / 2
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return (cx / 1000.0, cy / 1000.0), (w / 1000.0, h / 1000.0), a, lab == k


ISLAND_PROMPTS = ("block", "compartment", "slot", "rectangle", "tool slot")  # generic shape words only (no material words)


def grad_image(rgb):
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def region_heights(views, masks, centre, span, res, zs, case_px=None, min_px=250, max_share=0.3, min_contrast=1.25):
    """Height of each segmented region (e.g. SAM 3 masks of the raised parts inside a case) from the other views: the region's outline,
    put on the plane z, must lie on image edges in another view; the z where it does best is the region's height (a region's outline is
    long, so this works where small windows find no texture). views: [(Cam, rgb, bad)]; masks: per view [(score, mask)].
    -> [dict(view, height, region (n, n) bool on the grid, contrast, score)]."""
    n = int(round(span / res))
    W = []  # per view, per level: the gradient image on the plane
    for cam, rgb, bad in views:
        g = grad_image(rgb)
        if bad is not None:
            g = np.where(cv2.dilate(bad.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0, 0.0, g).astype(np.float32)
        W.append([topview(g, cam, centre, 0.0, z, (span, span), res)[0] for z in zs])
    out = []
    k3 = np.ones((3, 3), np.uint8)
    for a, (cam, rgb, bad) in enumerate(views):
        for sc, m in masks[a]:
            area = int(m.sum())
            if area < min_px or (case_px is not None and area > max_share * case_px):
                continue
            if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
                continue
            if case_px is not None and bad is not None and (m & bad).sum() > 0.05 * area:
                continue
            curve, regs = [], []
            for li, z in enumerate(zs):
                R = topview(m.astype(np.float32), cam, centre, 0.0, z, (span, span), res)[0] > 0.5
                B = (cv2.dilate(R.astype(np.uint8), k3) - cv2.erode(R.astype(np.uint8), k3)).astype(bool)
                if B.sum() < 20:
                    curve.append(0.0)
                    regs.append(R)
                    continue
                best = 0.0
                for b in range(len(views)):
                    if b == a:
                        continue
                    best = max(best, float(W[b][li][B].mean()))
                curve.append(best)
                regs.append(R)
            curve = np.array(curve)
            if curve.max() <= 0:
                continue
            k = int(np.argmax(curve))
            contrast = float(curve[k] / max(np.median(curve), 1e-6))
            if contrast < min_contrast:
                continue
            out.append({"view": a, "height": float(zs[k]), "region": regs[k], "contrast": contrast, "score": float(sc), "area_px": area})
    return out


def island_low_map(regions, inside, top, floor, sweep_L=None, rim_band=0.008, res=0.0015):
    """Low-ground map from measured regions: cells of regions standing above half way between the floor and the rim are high (0),
    cells of regions measured low are low (1); a band along the case's inner border is high (its wall); elsewhere the plane sweep's
    opinion (or low when there is none). -> L (n, n) float."""
    mid = floor + 0.5 * (top - floor)
    hi = np.zeros(inside.shape, np.float32)
    lo = np.zeros(inside.shape, np.float32)
    for r in regions:
        if r["height"] > mid:
            hi[r["region"]] += r["contrast"]
        else:
            lo[r["region"]] += r["contrast"]
    L = np.ones(inside.shape, np.float32) if sweep_L is None else sweep_L.copy()
    L[lo > hi] = 1.0
    L[hi > lo] = 0.0
    ins = inside > 0.5
    band = ins & ~cv2.erode(ins.astype(np.uint8), np.ones((2 * int(round(rim_band / res)) + 1,) * 2, np.uint8)).astype(bool)
    L[band] = 0.0
    return L


# ---------------------------------------------------------------------------------------------------------------- crisp raised blocks
# The VGGT map has the case's layout right but its edges are soft (channels between raised parts fill up, a place is found 5-15 mm
# off). SAM 3 cuts the raised parts and the pockets out crisply in every view; what is missing is where each mask sits in space.
# A mask put on the horizontal plane z agrees with the masks of the same part in the other views only near the part's height (for a
# raised block, whose mask is its silhouette, at about half its height; there the cells that ALL views cover are its footprint).
# Held-out (s101 10-18, true outlines, against the true slots): right slot 22/36 -> 29/36, within 4 mm 3/36 -> 17/36.

PATCH_PROMPTS = ("block", "compartment", "slot", "hole")  # generic shape words only (no material or colour words)


def _iou(a, b):
    u = float((a | b).sum())
    return float((a & b).sum()) / u if u > 0 else 0.0


def flat_patches(views, masks, centre, span, res, top, case_points, dz=0.003, coarse=2, min_px=250, max_share=0.22, min_q=0.45):
    """Parts of the case's inside seen as one mask in two or more views. views: [(Cam, rgb, bad)]; masks: per view [(score, mask)].
    -> [dict(region (n, n) bool: cells most of its views cover, core: cells all of them cover, z: the plane on which they agree best,
    q: how well, views: how many)]."""
    n = int(round(span / res))
    rc = res * coarse
    zs = np.arange(TZ + 0.002, top + 0.012, dz)
    cand = []
    for v, (cam, rgb, bad) in enumerate(views):
        sil = cam.silhouette(case_points, dilate=3)
        case_px = float(sil.sum())
        kept = []
        for sc, m in sorted(masks[v], key=lambda t: -t[0]):
            a = float(m.sum())
            if a < min_px or a > max_share * case_px:
                continue
            if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
                continue
            if (m & sil).sum() < 0.95 * a or (bad is not None and (m & bad).sum() > 0.03 * a):
                continue
            if any(_iou(m, k) > 0.8 for k in kept):
                continue
            kept.append(m)
        cand += [(v, m) for m in kept]
    if len(cand) < 2:
        return []
    P = np.zeros((len(cand), len(zs), int(round(span / rc)), int(round(span / rc))), bool)
    for k, (v, m) in enumerate(cand):
        mf = m.astype(np.float32)
        for li, z in enumerate(zs):
            P[k, li] = topview(mf, views[v][0], centre, 0.0, z, (span, span), rc)[0] > 0.5
    flat = P.reshape(len(cand), len(zs), -1)
    area = flat.sum(-1).astype(np.float64)
    nv = len(views)
    best_z, best_q, mates = [], [], []
    for k, (v, _) in enumerate(cand):
        sc = np.zeros(len(zs))
        who = [None] * len(zs)
        others = [k2 for k2, (v2, _) in enumerate(cand) if v2 != v]
        for li in range(len(zs)):
            if area[k, li] < 12 or not others:
                continue
            inter = (flat[others, li] & flat[k, li]).sum(-1).astype(np.float64)
            val = inter / np.maximum(area[k, li] + area[others, li] - inter, 1.0)
            per = {}
            for j, k2 in enumerate(others):
                v2 = cand[k2][0]
                if val[j] > per.get(v2, (0.0, None))[0]:
                    per[v2] = (float(val[j]), k2)
            vals = sorted((x[0] for x in per.values()), reverse=True)
            use = vals[:2] if nv > 2 else vals[:1]
            sc[li] = float(np.mean(use)) if use else 0.0
            who[li] = [x[1] for x in per.values() if x[0] > 0.5]
        li = int(np.argmax(sc))
        best_z.append(li)
        best_q.append(float(sc[li]))
        mates.append(who[li] or [])
    taken = np.zeros(len(cand), bool)
    out = []
    for k in np.argsort(-np.array(best_q)):
        if taken[k] or best_q[k] < min_q:
            continue
        grp = [int(k)] + [m for m in mates[k] if not taken[m]]
        zz = float(np.median([zs[best_z[m]] for m in grp]))
        li2 = int(np.argmin(np.abs(zs - zz)))
        per_view = {}
        for m in grp:
            val = _iou(P[m, li2], P[k, li2])
            if cand[m][0] not in per_view or val > per_view[cand[m][0]][0]:
                per_view[cand[m][0]] = (val, m)
        mem = [x[1] for x in per_view.values()]
        taken[grp] = True
        fine = [topview(cand[m][1].astype(np.float32), views[cand[m][0]][0], centre, 0.0, zz, (span, span), res)[0] > 0.5 for m in mem]
        votes = np.sum(fine, 0)
        region = votes >= max(1, int(math.ceil(0.5 * len(mem))))
        if region.sum() < 40 or any(_iou(region, r["region"]) > 0.5 for r in out):
            continue
        out.append({"region": region, "core": votes >= len(mem), "z": zz, "q": best_q[k], "views": len(mem)})
    return out


def raised_blocks(pats, h, inside, top, res, block_frac=0.3, isl_cm2=(3.0, 45.0)):
    """Which patches are raised blocks (well above the low level both by their own plane and by the height map: a pocket next to the
    case's wall looks high in the soft map, a floor patch between blocks may get a plane too high; a block passes both), and which of
    those are islands (compact, a few to a few tens of cm2: the map's edges around them are replaced by theirs).
    -> (blocks, islands) bool maps."""
    good = [p for p in pats if p["views"] >= 2]
    blocks = np.zeros(h.shape, bool)
    isl = np.zeros(h.shape, bool)
    if not good:
        return blocks, isl
    zs_ = np.array([p["z"] for p in good])
    ar = np.array([float(p["region"].sum()) for p in good])
    o = np.argsort(zs_)
    cw = np.cumsum(ar[o]) / ar.sum()
    z_lo = float(zs_[o][min(len(o) - 1, int(np.searchsorted(cw, 0.25)))])
    thr = z_lo + block_frac * (top - z_lo)
    for p in good:
        if min(p["z"], float(np.median(h[p["region"]]))) >= thr:
            blocks |= p["core"]
            a = float(p["core"].sum()) * res * res * 1e4
            if isl_cm2[0] <= a <= isl_cm2[1]:
                isl |= p["core"]
    return blocks, isl


def sharpen_low(L, blocks, isl, inside, res, ring=0.008, band=0.008):
    """The low-ground map with the islands' own edges: an island is high, the ground right around it low (unless another block or the
    case's wall is there)."""
    ins = inside > 0.5
    k = np.ones((2 * int(round(ring / res)) + 1,) * 2, np.uint8)
    around = cv2.dilate(isl.astype(np.uint8), k).astype(bool) & ~isl & ~blocks
    wall = ins & ~cv2.erode(ins.astype(np.uint8), np.ones((2 * int(round(band / res)) + 1,) * 2, np.uint8)).astype(bool)
    Lh = L.copy()
    Lh[around & ~wall] = 1.0
    Lh[isl] = 0.0
    return Lh


def refine_pose(F, row, col, theta, obst, soft, inside, res, win=0.014, dth_deg=2.0, span_deg=12.0, cap=0.008, w_ov=6.0, w_soft=1.0, w_move=4.0):
    """A fitted pose moved a little to where the footprint clears the raised blocks and lies in the middle of the free ground between
    them (mean distance to the nearest block under the footprint, capped), staying near where it was. -> (row, col, theta)."""
    n = obst.shape[0]
    D = np.minimum(cv2.distanceTransform((~obst).astype(np.uint8), cv2.DIST_L2, 5) * res, cap) / cap
    O = obst.astype(np.float32)
    w = int(round(win / res))
    best = None
    lo_r, hi_r, lo_c, hi_c = max(0, row - w), min(n, row + w + 1), max(0, col - w), min(n, col + w + 1)
    rr, cc = np.mgrid[lo_r:hi_r, lo_c:hi_c]
    far = w_move * np.hypot(rr - row, cc - col) * res
    for dth in np.radians(np.arange(-span_deg, span_deg + 1e-6, dth_deg)):
        th = theta + dth
        Ft = rotate_mask(F, th)
        a = float(Ft.sum())
        if a < 10:
            continue
        S = _corr(D, Ft) / a - w_ov * _corr(O, Ft) / a - w_soft * _corr(soft, Ft) / a - 4.0 * (1.0 - _corr(inside, Ft) / a)
        sub = S[lo_r:hi_r, lo_c:hi_c] - far - 0.05 * abs(dth)
        k = int(np.argmax(sub))
        val = float(sub.reshape(-1)[k])
        if best is None or val > best[0]:
            best = (val, lo_r + k // sub.shape[1], lo_c + k % sub.shape[1], th)
    return (row, col, theta) if best is None else best[1:]


def pocket_of(F, row, col, theta, pats, h, top, res, area_ratio=(0.9, 2.0), min_cover=0.55, block_frac=0.3):
    """The low patch (a pocket's floor seen as one mask in several views) that a compact footprint placed at (row, col, theta) mostly
    lies on and that is about its size. -> region (n, n) bool or None."""
    n = h.shape[0]
    rr, cc = _placed(F, row, col, theta, n)
    if len(rr) < 10:
        return None
    good = [p for p in pats if p["views"] >= 2]
    if not good:
        return None
    zs_ = np.array([p["z"] for p in good])
    ar = np.array([float(p["region"].sum()) for p in good])
    o = np.argsort(zs_)
    z_lo = float(zs_[o][min(len(o) - 1, int(np.searchsorted(np.cumsum(ar[o]) / ar.sum(), 0.25)))])
    thr = z_lo + block_frac * (top - z_lo)
    best = None
    for p in good:
        if p["z"] >= thr:
            continue
        a = float(p["region"].sum())
        if not (area_ratio[0] * len(rr) <= a <= area_ratio[1] * len(rr)):
            continue
        cover = float(p["region"][rr, cc].mean())
        if cover >= min_cover and (best is None or cover > best[0]):
            best = (cover, p["region"])
    return None if best is None else best[1]


def wall_inside(h, centre, size, yaw, grid_centre, span, res, reach=0.05, seg=None, pct=25.0, t_min=0.004, t_max=0.04):
    """The case's inside without its walls. Going in from the outline, the wall ends where the height map has fallen half way from
    the rim to the ground next to it, both taken right there (the soft map squashes a pocket next to the wall: its floor looks high,
    and a threshold between the map's overall floor and top lets a fitted thing creep up the wall's flank; held-out: the round-ish
    thing lay 4-12 mm into the wall in 9 of 9 layouts).
    seg None: one thickness per side, from a low percentile of the height along the side (pockets at the wall count, blocks standing
    at it do not): robust, for the fit. seg = a length: read stretch by stretch along each side (a wall of changing thickness, blocks
    at it included): finer, for moving a fitted pose off the wall.
    -> (inside (n, n) float 0/1, [thickness of the +x, -x, +y, -y side (the median over its stretches)])."""
    X, Y = grid_xy(grid_centre, span, res)
    c, s_ = math.cos(yaw), math.sin(yaw)
    lx = (X - centre[0]) * c + (Y - centre[1]) * s_
    ly = -(X - centre[0]) * s_ + (Y - centre[1]) * c
    hx, hy = size[0] / 2, size[1] / 2
    wall = (np.abs(lx) > hx - t_min) | (np.abs(ly) > hy - t_min)
    edges = np.arange(0.0, reach + 1e-9, res)
    k10 = max(1, int(round(0.01 / res)))

    def thickness(strip, d, q):
        if strip.sum() < 30:
            return None
        di = np.clip((d[strip] / res).astype(int), 0, len(edges) - 2)
        hs = h[strip]
        prof = np.array([float(np.percentile(hs[di == k], q)) if (di == k).sum() >= 3 else np.nan for k in range(len(edges) - 1)])
        if not np.isfinite(prof[:k10]).any() or not np.isfinite(prof[k10:]).any():
            return None
        hi, lo = float(np.nanmax(prof[:k10])), float(np.nanmin(prof[k10:]))
        if hi - lo < 0.008:
            return None
        below = np.nonzero(prof < lo + 0.5 * (hi - lo))[0]
        return float(np.clip(edges[below[0]] if len(below) else t_max, t_min, t_max))

    meds = []
    for d, along, half_along in ((hx - lx, ly, hy), (hx + lx, ly, hy), (hy - ly, lx, hx), (hy + ly, lx, hx)):
        near = (d >= 0) & (d < reach) & np.isfinite(h)
        if seg is None:
            t = thickness(near & (np.abs(along) < 0.7 * half_along), d, pct)
            meds.append(t_min if t is None else t)
            wall |= (d < meds[-1]) & (np.abs(along) <= half_along)
            continue
        ts = []
        for a0 in np.arange(-half_along, half_along, seg):
            strip = near & (along >= a0) & (along < a0 + seg)
            t = thickness(strip, d, 50.0)
            if t is not None:
                ts.append(t)
                wall |= strip & (d < t)
        meds.append(float(np.median(ts)) if ts else t_min)
    inside = (np.abs(lx) <= hx) & (np.abs(ly) <= hy) & ~wall
    return inside.astype(np.float32), meds


def mono_heights(rgb, cam, depth, centre, span, res, table_mask, valid_mask=None):
    """Monocular depth (metres along the optical axis, already rescaled to the table) of one view -> per-cell median height on the grid
    (NaN where the view has no pixel)."""
    H, W = depth.shape
    vs, us = np.mgrid[0:H, 0:W]
    ok = np.isfinite(depth) & (depth > 0.05)
    if valid_mask is not None:
        ok &= valid_mask
    P = cam.backproject(depth[ok], us[ok] + 0.5, vs[ok] + 0.5)
    n = int(round(span / res))
    c = np.floor((P[:, 0] - (centre[0] - span / 2)) / res).astype(int)
    r = np.floor((P[:, 1] - (centre[1] - span / 2)) / res).astype(int)
    keep = (c >= 0) & (c < n) & (r >= 0) & (r < n)
    out = np.full((n, n), np.nan, np.float32)
    if keep.sum() == 0:
        return out
    key = r[keep] * n + c[keep]
    z = P[keep, 2]
    order = np.argsort(key, kind="stable")
    key, z = key[order], z[order]
    starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    ends = np.r_[starts[1:], len(key)]
    med = np.array([np.median(z[a:b]) for a, b in zip(starts, ends)], np.float32)
    out.reshape(-1)[key[starts]] = med
    return out


def fill_nan(img, iters=40):
    """NaN cells filled from their neighbours (repeated 3x3 means)."""
    out = img.copy()
    for _ in range(iters):
        bad = ~np.isfinite(out)
        if not bad.any():
            break
        z = np.where(bad, 0.0, out).astype(np.float32)
        w = (~bad).astype(np.float32)
        s = cv2.boxFilter(z, -1, (3, 3), normalize=False)
        c = cv2.boxFilter(w, -1, (3, 3), normalize=False)
        out = np.where(bad & (c > 0), s / np.maximum(c, 1e-6), out)
    return out


def fuse(sweep_h, sweep_conf, mono_h, conf_min=0.08):
    """One height map: the monocular map (dense, smooth errors), corrected towards the plane-sweep heights where the sweep is
    confident (a smooth offset field, so that the mono shape is kept and its bias removed)."""
    m = fill_nan(mono_h) if mono_h is not None else None
    if m is None:  # sweep only: unknown cells (occluded, no texture) take their neighbours' heights
        h = np.where(sweep_conf >= conf_min, sweep_h, np.nan).astype(np.float32)
        h = fill_nan(h, iters=200)
        return cv2.medianBlur(np.nan_to_num(h, nan=float(np.nanmedian(sweep_h))).astype(np.float32), 5)
    good = (sweep_conf >= conf_min) & np.isfinite(m)
    if good.sum() < 50:
        return m
    d = np.where(good, sweep_h - m, 0.0).astype(np.float32)
    w = good.astype(np.float32)
    k = (31, 31)
    off = cv2.GaussianBlur(d, k, 0) / np.maximum(cv2.GaussianBlur(w, k, 0), 1e-3)
    off = np.clip(off, -0.02, 0.02)
    return (m + np.where(cv2.GaussianBlur(w, k, 0) > 0.02, off, 0.0)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------- fit


def rotate_mask(m, theta):
    """Bool raster (odd n x n, centre = rotation centre) turned by theta (world sense: rows = +y, cols = +x)."""
    n = m.shape[0]
    c = (n - 1) / 2.0
    cs, sn = math.cos(theta), math.sin(theta)
    M = np.array([[cs, -sn, c - cs * c + sn * c], [sn, cs, c - sn * c - cs * c]], np.float64)
    return cv2.warpAffine(m.astype(np.uint8), M, (n, n), flags=cv2.INTER_NEAREST).astype(bool)


def footprint_kernel(xy, res, pad=0.0):
    """Footprint points (N, 2) (cells of an outline seen from above) -> (odd square bool raster centred on their centroid, centroid)."""
    xy = np.asarray(xy, np.float64)
    c = xy.mean(0)
    R = float(np.max(np.linalg.norm(xy - c, axis=1))) + 3 * res + pad
    n = 2 * int(math.ceil(R / res)) + 1
    img = np.zeros((n, n), np.uint8)
    px = np.round((xy - c) / res + (n - 1) / 2.0).astype(int)
    ok = (px >= 0).all(1) & (px < n).all(1)
    img[px[ok, 1], px[ok, 0]] = 1
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return img.astype(bool), c


def _corr(img, ker):
    """Correlation with the kernel centred: out[r, c] = sum_k img[r + i - a, c + j - a] ker[i, j]; outside = 0."""
    return cv2.filter2D(img.astype(np.float32), -1, ker.astype(np.float32), borderType=cv2.BORDER_CONSTANT)


def low_map(h, rim_z, floor_z=None, graded=0.0):
    """How good a cell is to lie on: ~1 on low ground a thing would sink into (below half way between the floor and the rim), 0 above.
    graded > 0: on low ground, deeper is better (a cut-out made for a thing is usually deeper than the floor around it): the value
    rises linearly from 1 - graded at half way to 1 at the floor."""
    floor_z = TZ if floor_z is None else floor_z
    mid = floor_z + 0.5 * (rim_z - floor_z)
    band = max(0.004, 0.2 * (rim_z - floor_z))
    L = np.clip((mid - h) / band + 0.5, 0.0, 1.0)
    if graded > 0:
        depth = np.clip((mid - h) / max(mid - floor_z, 1e-3), 0.0, 1.0)
        L = L * (1.0 - graded + graded * depth)
    return L.astype(np.float32)


def fit_one(F, L, inside, res, dth_deg=5.0, gap=0.002, band=0.006, k=10, w_high=2.0, w_snug=0.4, w_out=4.0):
    """Poses of footprint F (odd square raster centred on its centroid) over the low-ground map L (n, n) and the case mask `inside`.
    Score per pose = share of F on low ground - w_high x share on high ground + w_snug x share of the band around F that is high
    - w_out x share of F outside the case. -> [(score, row, col, theta, parts)] best first, one per local peak."""
    area = float(F.sum())
    g = max(1, int(round(gap / res)))
    b = max(1, int(round(band / res)))
    Lh = 1.0 - L
    out = []
    for th in np.radians(np.arange(0.0, 360.0, dth_deg)):
        Ft = rotate_mask(F, th)
        a = float(Ft.sum())
        if a < 0.5 * area:
            continue
        ring = cv2.dilate(Ft.astype(np.uint8), np.ones((2 * (g + b) + 1,) * 2, np.uint8)) & ~cv2.dilate(Ft.astype(np.uint8), np.ones((2 * g + 1,) * 2, np.uint8))
        ra = float(ring.sum())
        s_low = _corr(L, Ft) / a
        s_high = _corr(Lh, Ft) / a
        s_snug = _corr(Lh, ring) / max(ra, 1.0)
        s_in = _corr(inside, Ft) / a
        S = s_low - w_high * s_high + w_snug * s_snug - w_out * (1.0 - s_in)
        # peaks of this angle
        dil = cv2.dilate(S, np.ones((9, 9), np.uint8))
        rr, cc = np.nonzero((S >= dil - 1e-6) & (S > -0.5))
        if len(rr) == 0:
            continue
        top = np.argsort(-S[rr, cc])[:k]
        for t in top:
            r, c = int(rr[t]), int(cc[t])
            out.append((float(S[r, c]), r, c, float(th), {"low": float(s_low[r, c]), "high": float(s_high[r, c]), "snug": float(s_snug[r, c]), "in": float(s_in[r, c])}))
    out.sort(key=lambda o: -o[0])
    # non-maximum suppression over (position, angle)
    kept = []
    for o in out:
        if any(abs(o[1] - p[1]) * res < 0.012 and abs(o[2] - p[2]) * res < 0.012 and abs((o[3] - p[3] + math.pi) % (2 * math.pi) - math.pi) < math.radians(12) for p in kept):
            continue
        kept.append(o)
        if len(kept) >= k:
            break
    return kept


def _placed(F, r, c, th, n):
    """Cells (rows, cols) that footprint F covers when its centre is at (r, c), turned by th."""
    Ft = rotate_mask(F, th)
    m = Ft.shape[0] // 2
    rr, cc = np.nonzero(Ft)
    rr, cc = rr + r - m, cc + c - m
    ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
    return rr[ok], cc[ok]


def axis_of(F):
    """Long-axis heading (rad) and elongation (sqrt of the principal variances' ratio, >= 1) of a footprint raster."""
    r, c = np.nonzero(F)
    if len(r) < 5:
        return 0.0, 1.0
    cov = np.cov(np.stack((c, r)).astype(np.float64))
    w, v = np.linalg.eigh(cov)
    return math.atan2(v[1, 1], v[0, 1]), float(math.sqrt(max(w[1], 1e-9) / max(w[0], 1e-9)))


def fit_all(kernels, L, inside, res, k=8, w_overlap=3.0, turn_cost=0.02, w_parallel=0.0, **kw):
    """Joint placement of several footprints (no overlaps): the best combination of each one's top-k poses.
    kernels: [F] (each as measured = theta 0); a small cost per radian of turning breaks ties between equally good poses (e.g. a
    symmetric thing). w_parallel > 0: elongated things that end up side by side not parallel cost this much per pair (x sin^2 of the
    angle between their long axes, x how elongated both are): long things in a case are stored side by side.
    -> list (same order) of dict(score, row, col, theta, parts) or None, and the joint score."""
    n = L.shape[0]
    axes = [axis_of(F) for F in kernels]
    cands = []
    for i_, F in enumerate(kernels):
        tc = turn_cost[i_] if isinstance(turn_cost, (list, tuple)) else turn_cost
        cs = fit_one(F, L, inside, res, k=k, **kw)
        cs = [(s - tc * abs((th + math.pi) % (2 * math.pi) - math.pi), r, c, th, p) for s, r, c, th, p in cs]
        cs.sort(key=lambda o: -o[0])
        cands.append(cs[:k])
    cells = [[set(zip(*_placed(F, r, c, th, n))) for _, r, c, th, _ in cs] for F, cs in zip(kernels, cands)]
    areas = [max(1.0, float(F.sum())) for F in kernels]
    best = (-1e9, None)
    order = sorted(range(len(kernels)), key=lambda i: -areas[i])  # big things first: they constrain most

    def dfs(depth, chosen, score):
        nonlocal best
        if depth == len(order):
            if score > best[0]:
                best = (score, dict(chosen))
            return
        i = order[depth]
        # bound: the best each remaining one could add
        rest = sum(max((o[0] for o in cands[j]), default=0.0) for j in order[depth:])
        if score + rest <= best[0]:
            return
        opts = list(range(len(cands[i]))) + [None]
        for kk in opts:
            if kk is None:
                dfs(depth + 1, chosen, score - 1.0)  # leaving one out costs as much as a terrible fit
                continue
            s = cands[i][kk][0]
            pen = 0.0
            for j, kj in chosen.items():
                if kj is None:
                    continue
                ov = len(cells[i][kk] & cells[j][kj])
                pen += w_overlap * ov / min(areas[i], areas[j])
                if w_parallel > 0:
                    ai = axes[i][0] + cands[i][kk][3]
                    aj = axes[j][0] + cands[j][kj][3]
                    el = min(1.0, axes[i][1] - 1.0) * min(1.0, axes[j][1] - 1.0)
                    pen += w_parallel * el * math.sin(ai - aj) ** 2
            chosen[i] = kk
            dfs(depth + 1, chosen, score + s - pen)
            del chosen[i]

    dfs(0, {}, 0.0)
    out = []
    for i in range(len(kernels)):
        kk = best[1].get(i) if best[1] is not None else None
        if kk is None:
            out.append(None)
            continue
        s, r, c, th, p = cands[i][kk]
        out.append({"score": s, "row": r, "col": c, "theta": th, "parts": p, "alts": len(cands[i])})
    return out, best[0]


def cells_to_xy(r, c, centre, span, res):
    return np.array([centre[0] - span / 2 + (c + 0.5) * res, centre[1] - span / 2 + (r + 0.5) * res])


def max_under(h, F, r, c, th, pct=90.0):
    """Height percentile of the map under footprint F placed at (r, c, th)."""
    rr, cc = _placed(F, r, c, th, h.shape[0])
    if len(rr) == 0:
        return float("nan")
    return float(np.nanpercentile(h[rr, cc], pct))


def box_mask(centre, size, yaw, grid_centre, span, res, inset=0.004):
    """The case's footprint rectangle (from its estimate) on the grid, shrunk by `inset`."""
    X, Y = grid_xy(grid_centre, span, res)
    c, s = math.cos(yaw), math.sin(yaw)
    lx = (X - centre[0]) * c + (Y - centre[1]) * s
    ly = -(X - centre[0]) * s + (Y - centre[1]) * c
    return ((np.abs(lx) <= size[0] / 2 - inset) & (np.abs(ly) <= size[1] / 2 - inset)).astype(np.float32)


def finger_cells(grasp_xy_rel, ang, half, res, n, centre_rc, th, finger=(0.012, 0.022)):
    """Grid cells under the two open fingers (each finger: thickness x width) for a grasp at grasp_xy_rel (from the thing's centroid,
    as measured) with closing axis heading `ang`, after the thing is turned by th and its centroid put at cell centre_rc."""
    cs, sn = math.cos(th), math.sin(th)
    Rm = np.array([[cs, -sn], [sn, cs]])
    g = Rm @ np.asarray(grasp_xy_rel, np.float64)
    a = ang + th
    u = np.array([math.cos(a), math.sin(a)])
    w = np.array([-math.sin(a), math.cos(a)])
    pts = []
    for sgn in (-1.0, 1.0):
        for du in np.linspace(0.0, finger[0], 4):
            for dw in np.linspace(-finger[1] / 2, finger[1] / 2, 6):
                pts.append(g + u * sgn * (half + du) + w * dw)
    P = np.array(pts)
    rr = np.round(centre_rc[0] + P[:, 1] / res).astype(int)
    cc = np.round(centre_rc[1] + P[:, 0] / res).astype(int)
    ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
    return rr[ok], cc[ok]
