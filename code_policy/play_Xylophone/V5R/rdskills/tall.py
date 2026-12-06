"""Tall round things (dolls, figurines, bottles standing up) grasped straight down, and choosing a set of look-alikes of different sizes.

  width_profile(est, ang)             the hull's width along a closing-axis heading, per voxel layer (HULL_WIDTH_BIAS taken off: a hull
                                      is carved conservatively and comes out 5-19 mm too wide against development truth)
  grasp_height(est, ang, clear)       fingertip height for a straight-down grasp from that profile: the cross beam 1.5 cm over the top,
                                      the open fingers must fit round the widest part above the tips, over the pads the body must not
                                      get narrower going up (the fingers would squeeze it down and slide off), a wider part right
                                      above the pads holds it best. -> dict(zt, half, cw, cost, ...) or None
  grasp_cands(est, others, place_xy)  grasp.Grasp candidates at several headings, those whose fingers would come down on another thing
                                      (others: [(xy, r, h)]) left out. -> [Grasp] best first (kind "tall")
  profile_note(est, ang)              the profile every 1 cm, for the log
  descriptor(rgb, mask), hist_dist    a hue-saturation histogram of a mask and the distance of two
  size_key(est)                       a size for ordering from a coarse estimate (height and widest extent, log scale)
  choose_set(founds, descs, keys, n)  the n candidates that look most alike and all differ in size (a nesting set). -> (indices, value)

Merged 2026-11-11 from acct2-sort_nesting_dolls_by_size's `_sort_nesting_dolls_by_size_row.py` (these definitions only, unchanged), after
its validation in simulation: official V1R 86.7 (standard) / 69.3 (random); held-out 10/10, 5/5 and 7/10; the chosen set and its order
right in 15/15 held-out layouts against development truth. The largest doll can often be held by its head only: the main failure left.
"""

from __future__ import annotations

import itertools
import math

import cv2
import numpy as np

from . import calib, grasp as G

TZ = calib.TABLE_Z
TIP = calib.TIP
OPEN_GAP = calib.OPEN_GAP
FINGER_LEN = calib.FINGER_LEN
PAD_H = calib.PAD_H


# a visual hull is carved conservatively (masks dilated 1-2 px, 2.5 mm voxels counted whole): its widths come out wider than the thing.
# Held-out against simulator truth (s101, 20 things): +5 to +19 mm, median +9 mm along the best-measured axis; take off a safe part of it
HULL_WIDTH_BIAS = 0.006


def descriptor(rgb, mask):
    """Hue-saturation histogram (+ dark and grey shares) of the masked pixels, L1-normalised."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    px = hsv[mask]
    if len(px) < 10:
        return np.full(18 * 3 + 2, 1.0 / (18 * 3 + 2), np.float32)
    dark = px[:, 2] < 45
    grey = (~dark) & (px[:, 1] < 40)
    col = px[(~dark) & (~grey)]
    h = np.zeros((18, 3), np.float32)
    if len(col):
        hi = np.minimum(col[:, 0].astype(int) * 18 // 180, 17)
        si = np.minimum((col[:, 1].astype(int) - 40) * 3 // 216, 2)
        np.add.at(h, (hi, si), 1.0)
    v = np.concatenate((h.ravel(), [dark.sum(), grey.sum()])).astype(np.float32)
    return v / max(1.0, v.sum())


def hist_dist(a, b):
    """Bhattacharyya distance of two normalised histograms (0 = same, 1 = disjoint)."""
    bc = float(np.sum(np.sqrt(np.maximum(a, 0) * np.maximum(b, 0))))
    return math.sqrt(max(0.0, 1.0 - min(1.0, bc)))


def size_key(est):
    """Size for ordering from a coarse estimate: height and widest footprint extent together (log scale)."""
    h = max(0.01, float(est.height))
    w = max(0.008, float(est.size[0]))
    return 0.6 * math.log(h) + 0.4 * math.log(w)


def choose_set(founds, descs, keys, n):
    """Indices of the n candidates that look most alike and all differ in size (a nesting set), weighing the SAM 3 scores."""
    m = len(founds)
    if m <= n:
        return list(range(m)), 0.0
    D = np.array([[hist_dist(descs[i], descs[j]) for j in range(m)] for i in range(m)])
    best = None
    for comb in itertools.combinations(range(m), n):
        pairs = list(itertools.combinations(comb, 2))
        look = float(np.mean([D[i, j] for i, j in pairs]))
        same = sum(1 for i, j in pairs if abs(keys[i] - keys[j]) < 0.05)  # two of the same size: not one nesting set
        val = float(np.mean([founds[i].score for i in comb])) - 2.0 * look - 0.15 * same
        if best is None or val > best[0]:
            best = (val, list(comb))
    return best[1], best[0]


def width_profile(est, ang):
    """Width of the hull along the closing axis at heading `ang`, per voxel layer: (heights above the table (L,), widths (L,))."""
    P = est.points
    r = est.res
    hz = P[:, 2] - est.table_z
    s = P[:, :2] @ np.array([math.cos(ang), math.sin(ang)])
    L = max(1, int(math.ceil(max(est.height, r) / r)) + 1)
    idx = np.clip((hz / r).astype(int), 0, L - 1)
    lo, hi = np.full(L, np.inf), np.full(L, -np.inf)
    np.minimum.at(lo, idx, s)
    np.maximum.at(hi, idx, s)
    w = np.where(np.isfinite(lo), np.maximum(hi - lo + r - HULL_WIDTH_BIAS, 0.5 * r), 0.0)
    return (np.arange(L) + 0.5) * r, w


def grasp_height(est, ang, clear=0.008):
    """Fingertip height for a straight-down grasp with the closing axis at `ang`, from the hull's width profile:
    the cross beam stays 1.5 cm over the top; the fingers, opened to the widest part above the tips + `clear` each side, must fit the
    gripper; over the pads (2.2 cm) the body must not get narrower going up (a shoulder or the top of a head: the fingers squeeze the
    thing down and slide off it when lifting), a part right above the pads that is wider (a head over a neck) holds it best; lower is
    steadier and keeps the carry low. If no height fits with `clear`, smaller clearances are tried. -> dict(zt, half, cw, cost, ...) or None."""
    z, w = width_profile(est, ang)
    H = float(est.height)
    if H < 0.02 or len(z) < 4:
        return None
    above = np.maximum.accumulate(w[::-1])[::-1]  # widest at or above each layer
    z_lo = max(0.004, H - (FINGER_LEN - 0.015))
    for cl in (clear, 0.005, 0.003):
        best = None
        for zt in np.arange(z_lo, max(z_lo, H - 0.6 * PAD_H) + 1e-9, 0.004):
            i0 = int(np.searchsorted(z, zt))
            if i0 >= len(z):
                break
            half = 0.5 * float(above[i0]) + cl
            if 2 * half > OPEN_GAP - 0.002:
                continue
            pad = (z >= zt) & (z <= zt + PAD_H)
            if pad.sum() < 3:
                continue
            cw = float(w[pad].max())
            if cw < 0.012:
                continue
            lo = (z >= zt) & (z <= zt + 0.008)
            hi = (z >= zt + PAD_H - 0.008) & (z <= zt + PAD_H)
            w_lo = float(w[lo].mean()) if lo.any() else cw
            w_hi = float(w[hi].mean()) if hi.any() else cw
            narrowing = max(0.0, w_lo - w_hi)  # gets narrower going up over the pads
            top = (z > zt + PAD_H) & (z <= zt + PAD_H + 0.03)
            stopper = max(0.0, float(w[top].max()) - w_hi) if top.any() else 0.0
            cost = 40.0 * max(0.0, narrowing - 0.002) - 10.0 * min(stopper, 0.01) + 0.6 * zt + 2.0 * half
            if best is None or cost < best["cost"]:
                best = {"zt": float(zt), "half": float(half), "cw": cw, "cost": float(cost), "narrowing": round(narrowing, 4), "stopper": round(stopper, 4),
                        "clear": cl}
        if best is not None:
            return best
    return None


HEADINGS = tuple(math.radians(a) for a in (0, 30, -30, 60, -60, 90))


def grasp_cands(est, others, place_xy=None):
    """Straight-down grasps on a tall thing at several closing-axis headings (along x first: the row runs along x, so its fingers
    then come down between neighbours with the row's gap), each at its own height; headings whose fingers would come down on another
    thing (others: [(xy, r, h)]) are dropped. A hull from two views is widest across their diagonals: the heading with the smallest
    measured width is the best measured one (and gets the most clearance). -> [grasp.Grasp] best first."""
    out = []
    c = np.array(est.centre, dtype=np.float64)
    for k, ang in enumerate(HEADINGS):
        gh = grasp_height(est, ang)
        if gh is None:
            continue
        u = np.array([math.cos(ang), math.sin(ang)])
        bad = False
        for sgn in (-1.0, 1.0):
            for at in [c] + ([np.asarray(place_xy, dtype=np.float64)] if place_xy is not None else []):
                f = at + sgn * (gh["half"] + 0.006) * u
                for oxy, orad, oh in others:
                    if oh > gh["zt"] - 0.005 and np.linalg.norm(f - np.asarray(oxy)) < orad + 0.011:
                        bad = True
        if bad:
            continue
        cost = gh["cost"] + 0.02 * min(k, 3)
        g = G.Grasp(np.array([c[0], c[1], est.table_z + gh["zt"] + TIP]), float(ang), gh["half"], gh["cw"], float(cost), gh["zt"], False, "tall",
                    tuple(math.radians(t) for t in (0.0, 10.0, -10.0, 20.0, -20.0)))
        g.info.update(gh)
        out.append(g)
    out.sort(key=lambda g: g.cost)
    return out


def profile_note(est, ang=0.0):
    """The width profile along a heading every 1 cm (mm), for the log."""
    z, w = width_profile(est, ang)
    return [int(round(1000 * float(w[(z >= h) & (z < h + 0.01)].max()))) if ((z >= h) & (z < h + 0.01)).any() else 0 for h in np.arange(0.0, est.height, 0.01)]
