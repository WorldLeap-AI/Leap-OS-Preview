"""Top height of a riding thing from two looks from above (p_belt, 12-01).

The left wrist camera is held still over the belt while the thing rides through its view, so two looks from above at steps tA < tB
see the thing moved by the belt's travel d = v (tB - tA) (v: the belt velocity fitted from the head camera's tracks). A surface at
height h over the belt then shifts in the image by the projection of d at distance (camera height - h): the nearer the surface to the
camera, the larger the shift (motion parallax). A plane sweep finds h: every sampled pixel of the earlier look's mask is cast onto the
plane h over the belt, moved by d and projected into the later look; the image patches agree where h is the height of the surface
seen there. Per sample the best-agreeing h (normalised cross-correlation of a small patch, with a clear peak); the thing's top = a
high quantile of those heights.

Why (development truth, V7R held-out 880 episodes): the shape's height comes from the head camera's visual hull cut at the lowest
height that still explains 97 % of the silhouettes (hull.tighten_top); seen from the head camera's height a protruding top changes
the silhouettes little and is cut away (a puppet 77 mm tall read 28-36 mm, a camera 111 mm read 60-68 mm) and a flat thing on the
belt's far side reads too tall (a peeler 13.5 mm read up to 49 mm); 34 catches with the height read > 15 mm too tall held 5 times.

Inputs: the two looks' camera poses (robot model + hand-eye calibration), masks and images, the belt velocity, the steps. Nothing from
assets or the simulator.
"""

from __future__ import annotations

import numpy as np
import cv2

from .. import calib

TZ = calib.TABLE_Z
H_GRID = np.arange(0.0, 0.262, 0.002)  # [src:common-sense] m over the belt: from the belt to above anything the hand can lift on it
HALF = 3  # [src:hand-set] patch half size, px (7 x 7 patches)
STEP = 3  # [src:hand-set] sample every this many px inside the mask
NCC_MIN = 0.85  # [src:hand-set] a sample counts when its best patch match is at least this good ...
PEAK_GAP = 0.05  # [src:hand-set] ... and clearly better than any height 1 cm or more away
MIN_SAMPLES = 25  # [src:hand-set] fewer confident samples: no answer
TOP_Q = 0.90  # [src:hand-set] the top: this quantile of the confident samples' heights (side walls and lower parts read lower)


def _gray(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)


H_BELT = np.arange(-0.03, 0.0305, 0.001)  # [src:common-sense] m: the belt around the thing is at height 0; a small band either side
BELT_RING = (15, 61)  # [src:hand-set] px: the belt is sampled in a ring this far outside the thing's mask (clear of its edge, inside its neighbourhood)


def sweep(camA, maskA, grayA, camB, maskB, grayB, shift_xy, h_grid=H_GRID):
    """-> (heights of the confident samples (m over the belt), their points (N, 3) in the world at the earlier look's step, info)
    or (None, None, info)."""
    m = cv2.erode(maskA.astype(np.uint8), np.ones((2 * HALF + 1, 2 * HALF + 1), np.uint8)).astype(bool)
    mB = cv2.dilate(maskB.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return _sweep(camA, m, grayA, camB, mB, grayB, shift_xy, h_grid, 0.01)


def belt_height(camA, maskA, grayA, camB, maskB, grayB, shift_xy):
    """The same sweep on the belt in a ring around the thing (both looks' masks kept clear): the height at which the belt's own texture
    agrees. It is 0 when the belt's travel and the camera's height are right; otherwise the bias that the thing's height shares.
    -> (median height of the confident belt samples or None, info)."""
    inner = cv2.dilate(maskA.astype(np.uint8), np.ones((2 * BELT_RING[0] + 1,) * 2, np.uint8)).astype(bool)
    outer = cv2.dilate(maskA.astype(np.uint8), np.ones((2 * BELT_RING[1] + 1,) * 2, np.uint8)).astype(bool)
    ring = outer & ~inner
    ring[: HALF + 1], ring[-HALF - 2:], ring[:, : HALF + 1], ring[:, -HALF - 2:] = False, False, False, False
    okB = ~cv2.dilate(maskB.astype(np.uint8), np.ones((2 * BELT_RING[0] + 1,) * 2, np.uint8)).astype(bool)
    h, _, info = _sweep(camA, ring, grayA, camB, okB, grayB, shift_xy, H_BELT, 0.005)
    return (None if h is None else float(np.median(h))), info


def _sweep(camA, m, grayA, camB, mB, grayB, shift_xy, h_grid, gap):
    vs, us = np.nonzero(m)
    keep = (vs % STEP == 0) & (us % STEP == 0)
    vs, us = vs[keep], us[keep]
    info = {"samples": int(len(vs))}
    if len(vs) < MIN_SAMPLES:
        return None, None, dict(info, why="too few samples")
    off = np.arange(-HALF, HALF + 1)
    dv, du = np.meshgrid(off, off, indexing="ij")
    dv, du = dv.ravel(), du.ravel()
    pa = grayA[(vs[:, None] + dv[None, :]), (us[:, None] + du[None, :])]  # (N, P)
    pa = pa - pa.mean(1, keepdims=True)
    na = np.sqrt((pa * pa).sum(1)) + 1e-6
    textured = na > 2.0 * np.sqrt(pa.shape[1])  # [src:hand-set] a patch with some contrast (grey levels)
    rays = camA.rays(us.astype(np.float64) + 0.5, vs.astype(np.float64) + 0.5)
    o = camA.pos
    Hh, Ww = grayB.shape
    scores = np.full((len(h_grid), len(vs)), -1.0, dtype=np.float32)
    shift = np.array([shift_xy[0], shift_xy[1], 0.0])
    for k, h in enumerate(h_grid):
        t = (TZ + h - o[2]) / np.where(np.abs(rays[:, 2]) > 1e-6, rays[:, 2], 1e-6)
        P = o[None, :] + rays * t[:, None] + shift[None, :]
        u, v, d = camB.project(P)
        ok = (d > 0.03) & (u >= HALF + 1) & (u < Ww - HALF - 2) & (v >= HALF + 1) & (v < Hh - HALF - 2)
        if not ok.any():
            continue
        ui, vi = np.clip(np.round(u).astype(int), 0, Ww - 1), np.clip(np.round(v).astype(int), 0, Hh - 1)
        ok &= mB[vi, ui]
        mx = (u[:, None] + du[None, :]).astype(np.float32)
        my = (v[:, None] + dv[None, :]).astype(np.float32)
        pb = cv2.remap(grayB, mx, my, cv2.INTER_LINEAR)
        pb = pb - pb.mean(1, keepdims=True)
        nb = np.sqrt((pb * pb).sum(1)) + 1e-6
        s = (pa * pb).sum(1) / (na * nb)
        scores[k] = np.where(ok, s, -1.0)
    best = scores.argmax(0)
    bs = scores[best, np.arange(len(vs))]
    far = np.abs(h_grid[:, None] - h_grid[best][None, :]) >= gap
    second = np.where(far, scores, -1.0).max(0)
    conf = textured & (bs >= NCC_MIN) & (bs - second >= PEAK_GAP)
    info.update(confident=int(conf.sum()), textured=int(textured.sum()))
    if conf.sum() < MIN_SAMPLES:
        return None, None, dict(info, why="too few confident samples")
    hb = h_grid[best[conf]]
    r = rays[conf]
    t = (TZ + hb - o[2]) / np.where(np.abs(r[:, 2]) > 1e-6, r[:, 2], 1e-6)
    return hb, o[None, :] + r * t[:, None], info


def top_height(looks, v, min_gap=4):
    """looks: [(hull.View with .rgb, step)] of one thing (whole looks from above, the wrist camera still), v: belt velocity (m / step).
    -> (top height over the belt in m or None, info). Uses the pairs of looks at least min_gap steps apart, the widest first.
    info["pts0"]: the confident samples' points (N, 3) moved back along the belt to step 0 (add v * t for step t)."""
    L = [(x[0], int(x[1])) for x in (looks or []) if x is not None and x[0] is not None and getattr(x[0], "rgb", None) is not None and not x[0].truncated]
    L.sort(key=lambda x: x[1])
    pairs = sorted(((a, b) for i, a in enumerate(L) for b in L[i + 1:] if b[1] - a[1] >= min_gap), key=lambda p: -(p[1][1] - p[0][1]))
    if not pairs:
        return None, {"why": "no pair of looks"}
    hs, ps, infos = [], [], []
    v2 = np.asarray(v, dtype=np.float64)[:2]
    for (va, ta), (vb, tb) in pairs[:2]:
        shift = v2 * (tb - ta)
        ga, gb = _gray(va.rgb), _gray(vb.rgb)
        h, P, info = sweep(va.cam, va.mask, ga, vb.cam, vb.mask, gb, shift)
        info.update(steps=(ta, tb))
        infos.append(info)
        if h is not None:
            hb, binfo = belt_height(va.cam, va.mask, ga, vb.cam, vb.mask, gb, shift)
            info["belt"] = None if hb is None else round(hb, 4)
            info["belt_confident"] = binfo.get("confident")
            if hb is not None:
                # the belt must read 0: the shared scale error of this pair (belt travel / camera height) taken out of the thing's heights
                zc = float(va.cam.pos[2]) - TZ
                k = (zc - hb) / zc
                h = zc - (zc - h) / k
                P = P.copy()
                P[:, 2] = TZ + h
            hs.append(h)
            ps.append(P - np.array([v2[0] * ta, v2[1] * ta, 0.0]))
    if not hs:
        return None, {"why": "no confident pair", "pairs": infos}
    H = np.concatenate(hs)
    top = float(np.quantile(H, TOP_Q))
    return top, {"pairs": infos, "n": int(len(H)), "q50": round(float(np.median(H)), 4), "top": round(top, 4), "pts0": np.concatenate(ps)}


RING_HIGH = 0.6  # [src:hand-set] samples at least this share of the top's height belong to the top face / rim


def inner_radius(pts0, v, t_ref, centre, top):
    """The radius (m, from the outline's centre) at which the top face of a round thing begins: the 5th percentile of the radii of
    the parallax samples on its top (height >= RING_HIGH of the top). A ring or an open container reads its hole / inner wall here;
    a solid top reads ~0. -> radius or None."""
    if pts0 is None or top is None or top <= 0.005 or len(pts0) < MIN_SAMPLES:
        return None
    P = np.asarray(pts0, dtype=np.float64)
    xy = P[:, :2] + np.asarray(v, dtype=np.float64)[:2] * t_ref
    h = P[:, 2] - TZ
    hi = h >= RING_HIGH * top
    if hi.sum() < MIN_SAMPLES:
        return None
    r = np.hypot(xy[hi, 0] - centre[0], xy[hi, 1] - centre[1])
    return float(np.percentile(r, 5))


def top_face_width(pts0, v, t_ref, top):
    """The narrow side (m) of the minimum-area rectangle around the parallax samples on the thing's top (height >= RING_HIGH of the
    top), in the frame of step t_ref: how wide the part of the thing near its top is. A lidded cylinder reads its full diameter; a
    figure reads its head. -> width or None."""
    if pts0 is None or top is None or top <= 0.005 or len(pts0) < MIN_SAMPLES:
        return None
    P = np.asarray(pts0, dtype=np.float64)
    hi = (P[:, 2] - TZ) >= RING_HIGH * top
    if hi.sum() < MIN_SAMPLES:
        return None
    xy = (P[hi, :2] + np.asarray(v, dtype=np.float64)[:2] * t_ref).astype(np.float32) * 1000.0
    (_, _), (w, h), _ = cv2.minAreaRect(xy)
    return float(min(w, h)) / 1000.0
