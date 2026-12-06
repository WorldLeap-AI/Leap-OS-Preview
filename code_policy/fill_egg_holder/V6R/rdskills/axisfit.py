"""Sub-millimetre fits of two common shapes from wrist-camera silhouettes: the axis of something standing upright and symmetric about
its vertical axis (a rod, a bolt, a bottle), and a regular prism lying on a face (a hex nut). Plus the pairing of standing and lying
parts by height and colour. Inputs: RGB images, calibrated cameras (head; wrist = FK x hand-eye), SAM 3 masks, the calibrated table.
Every size, height, position and colour is measured in the episode. Generic priors only, each written where it is used:
- a nut is a regular hexagonal prism lying on a face (it looks the same every 60 deg); a screw / bolt stands upright and is
  symmetric about its vertical axis (a round shank on a hex head);
- a standing screw is taller than it is wide, a nut lying flat is wider than it is tall (which is which);
- "the same colour" = the closest colours (one-to-one).

  axis_line(cam, mask, xy0, z_lo, z_hi, unknown=None)   one oblique view's line through a vertical axis, on the table plane. In every view
                     the silhouette of something symmetric about a vertical axis is symmetric about that axis's image; the plane through
                     the camera and that image line contains the axis, so its trace on a horizontal plane is a line through the axis point.
  axis_line_best     the same on the chosen mask alone, or merged with its same-coloured overlapping candidates when it covers too few rows
  axis_xy(lines)     the axis point from two or more view lines more than 25 deg apart (least squares)
  nut_fit(cam, mask, unknown, h, xy0, fold=6)   a near top-down view: the regular prism (centre, flat heading, width across flats) whose
                     projected silhouette best matches the mask (IoU; the fingers' pixels left out)
  hex_vertices, fill_holes   corners of a regular fold-gon; a mask with its holes filled
  split_parts, lab_dist, pair_by_colour, wrist_mask   measured pieces -> (rods, nuts); colour distance; one-to-one pairing; the SAM 3 mask
                     of the thing near a point in a wrist image

Limits the port wrote down (not changed here): only pixels given as `unknown` make a row skip its midpoint, so something that cuts one
side of the silhouette shifts the line unless the caller passes its mask as unknown; axis_xy gives the axis point at mid height, so a
part leaning by t is off by (H / 2) tan t at its top (52 mm tall, 1 deg: 0.45 mm); fold is the caller's (6 in the port), not checked
against the outline.

Merged 2026-11-11 from acct2-fasten_screws's `_fasten_screws_see.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: with the frozen V1R on new layouts (s101 10-19, s102 0-9) 56 nuts were put on their
bolts and ended 0.23-0.37 mm off the bolt's axis after turning. Offline on held-out views against development truth: one low view's
axis line 0.13 mm (median of 50 views) from the true axis, all within 0.5 mm with axis_line_best; nut_fit centre 0.05-0.45 mm and
heading about 1 deg from near top-down looks (IoU 0.985-0.993), 0.1-1.1 mm from low looks.
"""

from __future__ import annotations

import itertools
import math

import cv2
import numpy as np

from . import calib, objects as O, seg as SG

TZ = calib.TABLE_Z


# ---------------------------------------------------------------------- which is which, which goes with which


def split_parts(pieces, min_h=0.006, max_size=0.12, gap=1.6, ratio=0.7, half_gap=1.25):
    """Measured pieces -> (rods, nuts). A screw stands (tall for its width), a nut lies flat (wide for its height): the pieces' heights
    fall into two groups; where the largest jump between sorted heights is a clear one (factor `gap`), the taller group are the screws.
    Otherwise each piece by itself: taller than `ratio` x its footprint's long side = a screw. Pieces not measured by a low look,
    and pieces too big for either (the robot's stand, the table edge), are left out."""
    ps = [p for p in pieces if getattr(p, "src", "low") == "low" and min_h <= p.h <= 0.2 and p.long <= max_size]
    ps.sort(key=lambda p: p.h)
    if len(ps) >= 2 and len(ps) % 2 == 0:
        # "each screw into the nut": as many screws as nuts. The taller half, if it stands clearly taller than the other half
        k = len(ps) // 2
        if ps[k].h >= half_gap * ps[k - 1].h:
            return ps[k:], ps[:k]
    if len(ps) >= 2:
        jumps = [ps[i + 1].h / max(ps[i].h, 1e-3) for i in range(len(ps) - 1)]
        k = int(np.argmax(jumps))
        if jumps[k] >= gap:
            return ps[k + 1:], ps[: k + 1]
    rods = [p for p in ps if p.h > ratio * max(p.long, 1e-3)]
    nuts = [p for p in ps if p.h <= ratio * max(p.long, 1e-3)]
    return rods, nuts


def lab_dist(l1, l2):
    """Colour distance (OpenCV Lab, lightness at a third: shading changes it most)."""
    if l1 is None or l2 is None:
        return 1e3
    return float(np.sqrt(((l1[0] - l2[0]) / 3.0) ** 2 + (l1[1] - l2[1]) ** 2 + (l1[2] - l2[2]) ** 2))


def pair_by_colour(rods, nuts, max_dist=50.0):
    """One-to-one rod <-> nut by colour (the assignment with the least total colour distance; all permutations, there are few).
    -> [(rod, nut, distance)] for min(len) pairs."""
    if not rods or not nuts:
        return []
    small, big, flip = (rods, nuts, False) if len(rods) <= len(nuts) else (nuts, rods, True)
    best = None
    for perm in itertools.permutations(range(len(big)), len(small)):
        c = sum(lab_dist(small[i].lab, big[j].lab) for i, j in enumerate(perm))
        if best is None or c < best[0]:
            best = (c, perm)
    out = []
    for i, j in enumerate(best[1]):
        a, b = small[i], big[j]
        r, n = (b, a) if flip else (a, b)
        d = lab_dist(r.lab, n.lab)
        if d <= max_dist:  # not "the same colour" at all: better none than a wrong one
            out.append((r, n, d))
    return out


# ---------------------------------------------------------------------- masks in a wrist image


def wrist_mask(cam, rgb, prompts, near_xyz, radius, self_mask=None, lab_ref=None, threshold=0.1, max_colour=60.0, merge_colour=14.0):
    """The SAM 3 mask of the thing near the env point near_xyz (within `radius` m of it, projected) in a wrist image: candidates for
    the prompts, most of their pixels inside the projected ball, colour close to lab_ref (if given); the whole of a thing is preferred
    over a piece of it (area weighs in: a screw's head alone is also a "hex nut"), and candidates of the same colour that overlap the
    chosen one are merged into it (a screw's head and its shank found by different prompts). -> (mask or None, info)."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), threshold, 30)
    u0, v0, d0 = cam.project(np.asarray(near_xyz, dtype=np.float64))
    r_px = calib.WRIST_K[0] * radius / max(float(d0), 0.05)
    H, W = rgb.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    ball = (xx + 0.5 - u0) ** 2 + (yy + 0.5 - v0) ** 2 <= r_px ** 2
    lab_img = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)
    cands, info = [], {"r_px": round(float(r_px), 1)}
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            a = int(m.sum())
            if a < 30:
                continue
            inside = int((m & ball).sum()) / a
            if inside < 0.7:
                continue
            lab = np.median(lab_img[m].astype(np.float64), axis=0)
            dc = lab_dist(lab, lab_ref) if lab_ref is not None else 0.0
            if dc > max_colour:
                continue
            cands.append((max(float(s), 0.25) * inside * math.exp(-dc / 40.0) * a ** 0.75, m, text, float(s), inside, dc, a, lab))
    if not cands:
        return None, info
    cands.sort(key=lambda c: -c[0])
    _, m, text, s, inside, dc, a, lab = cands[0]
    grown = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    merged = 0
    for c in cands[1:]:
        if lab_dist(c[7], lab) < merge_colour and (c[1] & grown).sum() > 0.2 * min(c[6], a):
            m = m | c[1]
            merged += 1
    info["single"] = cands[0][1]  # the chosen candidate alone (symmetry lines use it: a merged neighbour would make it lopsided)
    info.update(prompt=text, sam=round(s, 3), inside=round(inside, 2), colour=round(dc, 1), area=int(m.sum()), merged=merged,
                border=bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any()))
    return m, info


# ---------------------------------------------------------------------- nut: hexagonal prism fit in a top view


def hex_vertices(cx, cy, yaw, af, z, fold=6):
    """Corners of a regular `fold`-gon (width across flats af, a flat normal at heading yaw) at height z, (fold, 3)."""
    rc = 0.5 * af / math.cos(math.pi / fold)
    ang = yaw + math.pi / fold + np.arange(fold) * 2 * math.pi / fold
    return np.stack((cx + rc * np.cos(ang), cy + rc * np.sin(ang), np.full(fold, z)), -1)


def _prism_sil(cam, p, z0, z1, x0, y0, shape, fold=6, ss=8):
    cx, cy, yaw, af = p
    P = np.concatenate((hex_vertices(cx, cy, yaw, af, z0, fold), hex_vertices(cx, cy, yaw, af, z1, fold)))
    u, v, d = cam.project(P)
    pts = np.stack((u - x0, v - y0), -1).astype(np.float32)
    hull = cv2.convexHull(pts)
    img = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(img, np.round((hull[:, 0, :] - 0.5) * ss).astype(np.int32), 1, lineType=cv2.LINE_8, shift=3)
    return img.astype(bool)


def fill_holes(mask):
    """The mask with its enclosed holes filled (a nut seen from above is a ring: its outline is what is fitted)."""
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cs, -1, 1, thickness=cv2.FILLED)
    return out.astype(bool) | mask


def nut_fit(cam, mask, unknown, h, xy0, af0=None, table_z=TZ, fold=6, pad=24):
    """The hexagonal prism (bottom on the table, top at table_z + h) whose silhouette in `cam` best matches `mask` (holes filled; IoU
    over the pixels not `unknown`). -> dict(xy, yaw (a flat normal's heading, in [-30, 30) deg), af, iou) or None."""
    mask = fill_holes(mask)
    vs, us = np.nonzero(mask)
    if len(us) < 40:
        return None
    H, W = mask.shape
    x0, x1 = max(0, us.min() - pad), min(W, us.max() + pad + 1)
    y0, y1 = max(0, vs.min() - pad), min(H, vs.max() + pad + 1)
    M = mask[y0:y1, x0:x1]
    valid = np.ones_like(M) if unknown is None else ~unknown[y0:y1, x0:x1]
    z0, z1 = table_z, table_z + h
    if af0 is None:  # from the mask's area on the top plane (a regular hexagon: area = sqrt(3)/2 af^2), a little big (the sides show)
        P = cam.mask_points_on_plane(mask, z1)
        P = P[np.isfinite(P[:, 0])]
        if len(P) < 20:
            return None
        u, v, d = cam.project(np.array([xy0[0], xy0[1], z1]))
        px = float(d) / calib.WRIST_K[0]
        area = len(P) * px * px
        af0 = math.sqrt(2.0 * area / math.sqrt(3.0)) * 0.95
    if xy0 is None:
        P = cam.mask_points_on_plane(mask, z1)
        xy0 = np.nanmedian(P[:, :2], 0)

    def score(p):
        S = _prism_sil(cam, p, z0, z1, x0, y0, M.shape, fold)
        inter = int((S & M & valid).sum())
        union = int(((S | M) & valid).sum())
        return inter / max(union, 1)

    period = 2 * math.pi / fold
    best = None
    for yaw in np.arange(-0.5 * period, 0.5 * period, math.radians(5.0)):
        p = (float(xy0[0]), float(xy0[1]), float(yaw), float(af0))
        s = score(p)
        if best is None or s > best[0]:
            best = (s, p)
    s, p = best
    p = list(p)
    for dxy, dyaw, daf in ((0.004, math.radians(3.0), 0.003), (0.002, math.radians(1.5), 0.0015), (0.001, math.radians(0.8), 0.0008),
                           (0.0005, math.radians(0.4), 0.0004), (0.00025, math.radians(0.2), 0.0002), (0.00012, math.radians(0.1), 0.0001)):
        improved = True
        rounds = 0
        while improved and rounds < 8:
            improved = False
            rounds += 1
            for k, st in ((0, dxy), (1, dxy), (2, dyaw), (3, daf)):
                for sgn in (1.0, -1.0):
                    q = list(p)
                    q[k] += sgn * st
                    sq = score(q)
                    if sq > s + 1e-6:
                        s, p, improved = sq, q, True
    yaw = (p[2] + 0.5 * period) % period - 0.5 * period
    return {"xy": np.array(p[:2]), "yaw": float(yaw), "af": float(p[3]), "iou": round(float(s), 4)}


# ---------------------------------------------------------------------- rod: vertical axis from symmetric silhouettes


def axis_line(cam, mask, xy0, z_lo, z_hi, unknown=None, trim=0.1, min_rows=12):
    """One view's line through a vertical axis, on the table plane: the silhouette's midline (between its two edges, across the image
    direction of the vertical, per 1-px level along it) fitted with a straight line; the plane through the camera centre and that image
    line; its trace at the axis's mid-height. -> (n (2,), c, info): n . (x, y) = c, |n| = 1; or None."""
    vs, us = np.nonzero(mask)
    if len(us) < 40:
        return None
    zm = 0.5 * (z_lo + z_hi)
    ub, vb, _ = cam.project(np.array([xy0[0], xy0[1], z_lo]))
    ut, vt, _ = cam.project(np.array([xy0[0], xy0[1], z_hi]))
    e = np.array([ut - ub, vt - vb], dtype=np.float64)
    L = float(np.linalg.norm(e))
    if L < 5:
        return None  # looked at from above: the axis is nearly a point in this image
    e /= L
    f = np.array([-e[1], e[0]])
    pu, pv = us + 0.5 - ub, vs + 0.5 - vb
    s = pu * e[0] + pv * e[1]
    t = pu * f[0] + pv * f[1]
    bins = np.floor(s).astype(int)
    lo_b, hi_b = int(np.floor(trim * L)), int(np.ceil((1 - trim) * L))
    rows, mids, wids = [], [], []
    bad = None
    if unknown is not None:
        bad = unknown[vs, us]
    for b in range(lo_b, hi_b):
        sel = bins == b
        if sel.sum() < 2:
            continue
        if bad is not None and bad[sel].any():
            continue  # an edge here may be hidden: no midpoint
        tt = t[sel]
        rows.append(b + 0.5)
        mids.append(0.5 * (tt.min() + tt.max()))
        wids.append(float(tt.max() - tt.min()))
    if len(rows) < min_rows:
        return None
    rows, mids, wids = np.array(rows), np.array(mids), np.array(wids)
    # a level much wider than the levels around it has something else beside the thing (a neighbour, a shadow): no midpoint there.
    # (The shank and the head have different widths; each level is compared with the median of its +-4 neighbours.)
    ok = np.ones(len(rows), bool)
    for i in range(len(rows)):
        lo_i, hi_i = max(0, i - 4), min(len(rows), i + 5)
        med = float(np.median(wids[lo_i:hi_i]))
        if wids[i] > 1.2 * med + 1.0:
            ok[i] = False
    rows, mids = rows[ok], mids[ok]
    if len(rows) < min_rows:
        return None
    A = np.stack((rows, np.ones_like(rows)), -1)
    keep = np.ones(len(rows), bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], mids[keep], rcond=None)
        r = mids - A @ coef
        sd = max(0.3, 2.5 * float(np.std(r[keep])))
        keep = np.abs(r) < sd
    coef, *_ = np.linalg.lstsq(A[keep], mids[keep], rcond=None)
    resid = float(np.std(mids[keep] - A[keep] @ coef))
    p_img = []
    for sv in (rows[keep].min(), rows[keep].max()):
        tv = coef[0] * sv + coef[1]
        p_img.append((ub + sv * e[0] + tv * f[0], vb + sv * e[1] + tv * f[1]))
    r1 = cam.rays(p_img[0][0], p_img[0][1])
    r2 = cam.rays(p_img[1][0], p_img[1][1])
    n3 = np.cross(r1, r2)
    nn = float(np.linalg.norm(n3))
    if nn < 1e-9:
        return None
    n3 /= nn
    C = cam.pos
    c = float(n3 @ C) - n3[2] * zm
    n2 = n3[:2]
    k = float(np.linalg.norm(n2))
    if k < 0.3:
        return None
    info = {"rows": int(keep.sum()), "resid_px": round(resid, 3), "len_px": round(L, 1), "tilt": round(float(coef[0]), 4)}
    return n2 / k, c / k, info


def axis_line_best(cam, merged, single, xy0, z_lo, z_hi, unknown=None):
    """axis_line on the chosen mask alone and on the mask merged with its same-coloured overlapping candidates: the single one unless
    it covers clearly fewer levels (only a screw's head: the shank came from another prompt). A merged neighbour makes a silhouette
    lopsided (held-out s101: merged 2.3 / 1.4 mm off on two views where the single mask was 0.0 mm). -> axis_line's result or None."""
    a = axis_line(cam, single, xy0, z_lo, z_hi, unknown=unknown) if single is not None else None
    b = axis_line(cam, merged, xy0, z_lo, z_hi, unknown=unknown) if merged is not None and merged is not single else None
    if a is None:
        return b
    if b is None or a[2]["rows"] >= 0.7 * b[2]["rows"]:
        a[2]["which"] = "single"
        return a
    b[2]["which"] = "merged"
    return b


def axis_xy(lines, xy0=None, min_angle_deg=25.0):
    """The axis point from several view lines (least squares). -> (xy, info) or (None, info) if the lines are too close to parallel."""
    if len(lines) < 2:
        return None, {"n": len(lines)}
    N = np.array([l[0] for l in lines])
    c = np.array([l[1] for l in lines])
    ang = 0.0
    for i in range(len(N)):
        for j in range(i + 1, len(N)):
            ang = max(ang, math.degrees(math.acos(min(1.0, abs(float(N[i] @ N[j]))))))
    if ang < min_angle_deg:
        return None, {"n": len(lines), "max_angle": round(ang, 1)}
    xy, *_ = np.linalg.lstsq(N, c, rcond=None)
    r = N @ xy - c
    return xy, {"n": len(lines), "max_angle": round(ang, 1), "resid_mm": [round(1000 * float(v), 2) for v in r]}
