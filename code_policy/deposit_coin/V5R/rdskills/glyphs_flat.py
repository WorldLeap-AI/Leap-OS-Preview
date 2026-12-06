"""Reading a flat numeral piece from its outline on the table: its value, the heading of its 'up', and how far the best reading beats
the next one. numpy + OpenCV only; no model of the pieces. (One of three digit readers in the library: see the note in glyphs.py.)

The outline is a metric top view of the piece (planar.Raster from a top-down wrist look: flat.measure_job). It is compared with the
numerals 0-9 drawn by OpenCV's own Hershey fonts at several stroke weights (generic glyphs, nothing from the benchmark), over the turn
about the vertical: each candidate turn brings the outline upright, both are cropped to their box and stretched to one square, and
the soft overlap is the score; a mismatch in the number of holes (0, 6, 9: one; 8: two; most others none) costs extra.

Reading frame: as a person at the robot's place reads the table: x to the right, 'up' = away from the robot (+y). Common-sense prior,
stated: numerals set out for someone to read lie roughly facing that reader, so a reading that needs the piece turned by more than
FACE_DEG from facing the robot pays FACE_COST (this is what tells a 6 from a 9 and an 8 from an upside-down 8).

  colour_refine(rgb, mask)        redraw a SAM mask from colour (SAM 3 fills the small holes of 0 6 8 9 and blurs the edges)
  glyph_of(raster)                planar.Raster -> binary image in the reading frame
  read(img)                       -> dict(value, up_deg, score, margin, holes, centred, ...)
  read_as(img, value)             the best reading as a value already known (a piece looked at again after it was moved)
  refine_up(img, value, up_deg)   the heading of 'up' to 0.5 deg
  holes, templates                enclosed holes of a binary image; the rendered glyphs (cached)

Merged 2026-11-11 from acct2-arrange_largest_number's `_arrange_largest_number_read.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: readings by the frozen V1R on new layouts, each checked against the layout's
value in development: standard 52/52 and 53/53 (s103 0-19, all 20 episodes successful), heading error median under 3 deg; cluttered
mode 87/101 (s100 5-9, s101 0-9, s102 0-4), where almost every miss is a 6 / 8 / 9 whose 3 mm holes cannot be seen in one texture set
and is read as 5. Read from a top-down look centred on the piece (within 200 px of the image centre, mask off the image border):
off-centre or cut masks are right only about 60% of the time, the head image about 50%.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

S = 40  # normalised glyph side (px)
STEP_DEG = 3.0
FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_PLAIN)
WEIGHTS = (0.16, 0.22, 0.28, 0.34)  # stroke thickness / glyph height (the tiles are heavy, rounded numerals)
HOLE_COST = 0.12
FACE_DEG, FACE_COST = 100.0, 0.25
_T = {}


def holes(img, min_px=6):
    """Number of enclosed background regions (holes) of a binary image."""
    m = (img > 0).astype(np.uint8)
    pad = np.pad(1 - m, 1, constant_values=1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(pad, connectivity=4)
    outer = lab[0, 0]
    return int(sum(1 for k in range(1, n) if k != outer and st[k, cv2.CC_STAT_AREA] >= min_px))


def _norm(img):
    """Crop a binary image to its box and stretch it to S x S (float, softened). -> (S x S image, aspect w/h) or (None, 0)."""
    ys, xs = np.nonzero(img)
    if len(xs) < 10:
        return None, 0.0
    c = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32)
    h, w = c.shape
    out = cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(out, (0, 0), 0.8), w / float(h)


def templates():
    """[(value, S x S float glyph, holes, aspect)] for every font x weight (cached)."""
    if "all" not in _T:
        out = []
        for f in FONTS:
            for wr in WEIGHTS:
                for d in range(10):
                    H = 160
                    scale = cv2.getFontScaleFromHeight(f, H)
                    th = max(1, int(round(wr * H)))
                    img = np.zeros((2 * H + 2 * th, 2 * H + 2 * th), np.uint8)
                    (tw, tht), _ = cv2.getTextSize(str(d), f, scale, th)
                    cv2.putText(img, str(d), ((img.shape[1] - tw) // 2, (img.shape[0] + tht) // 2), f, scale, 255, th, cv2.LINE_AA)
                    img = (img > 127).astype(np.uint8)
                    g, asp = _norm(img)
                    out.append((d, g, holes(img, min_px=40), asp))
        _T["all"] = out
        _T["stack"] = np.stack([t[1] for t in out])  # (M, S, S)
        _T["vals"] = np.array([t[0] for t in out])
        _T["holes"] = np.array([t[2] for t in out])
    return _T["all"]


def colour_refine(rgb, mask, margin=6, min_contrast=14.0):
    """Redraw a SAM mask from colour (SAM fills the small holes of 0 6 8 9 and blurs the edges): inside the mask grown by `margin` px,
    the pixels nearer the thing's own median colour than the surroundings' median colour (CIELAB, lightness at half weight, so shading
    on a rounded top counts less than hue). The mask is kept as it is when the two colours are too alike or the result is far off.
    -> bool mask."""
    m = np.asarray(mask).astype(np.uint8)
    if m.sum() < 60:
        return np.asarray(mask, bool)
    grown = cv2.dilate(m, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    inner = cv2.erode(m, np.ones((5, 5), np.uint8))
    ring = (grown > 0) & (cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0)
    if inner.sum() < 30 or ring.sum() < 30:
        return np.asarray(mask, bool)
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 0.5
    ct, cb = np.median(lab[inner > 0], 0), np.median(lab[ring], 0)
    if float(np.linalg.norm(ct - cb)) < min_contrast:
        return np.asarray(mask, bool)
    out = (grown > 0) & (np.linalg.norm(lab - ct, axis=2) < np.linalg.norm(lab - cb, axis=2))
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labl, st, _ = cv2.connectedComponentsWithStats(out, 8)
    if n < 2:
        return np.asarray(mask, bool)
    out = labl == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    a0, a1 = float(m.sum()), float(out.sum())
    if not 0.65 * a0 < a1 < 1.35 * a0:
        return np.asarray(mask, bool)
    return out


def glyph_of(raster):
    """planar.Raster -> binary image in the reading frame (row 0 = farthest from the robot, columns to the right)."""
    return raster.img[::-1].astype(np.uint8)


def _turned(img, deg):
    """The image turned by deg (counter-clockwise as seen from above, i.e. in the reading frame) about its centroid, on a canvas that
    holds it at any turn."""
    ys, xs = np.nonzero(img)
    cy, cx = ys.mean(), xs.mean()
    r = int(math.ceil(math.hypot(ys.max() - ys.min(), xs.max() - xs.min()))) + 4
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), deg, 1.0)
    M[0, 2] += r - cx
    M[1, 2] += r - cy
    return cv2.warpAffine(img.astype(np.uint8) * 255, M, (2 * r, 2 * r), flags=cv2.INTER_LINEAR) > 127


def read(img, step_deg=STEP_DEG, face_ref=0.0):
    """Read one numeral. img: binary top view in the reading frame (glyph_of). face_ref: the heading (deg, counter-clockwise from +y)
    a reader would expect 'up' to point to (0 = away from the robot).
    -> dict(value, up_deg (heading of the numeral's up on the table, ccw from +y), score, margin (best - best other value), scores (10,),
    ups (10,), holes) or None."""
    templates()
    stack, vals, th = _T["stack"], _T["vals"], _T["holes"]
    img = (np.asarray(img) > 0).astype(np.uint8)
    if img.sum() < 50:
        return None
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nh = holes(img, min_px=max(6, int(0.004 * img.sum())))
    best = np.full(10, -9.0)
    best_up = np.zeros(10)
    for k in range(int(round(360.0 / step_deg))):
        a = k * step_deg  # turning the image by a (ccw) makes it upright -> the numeral's up points at heading -a
        g, _ = _norm(_turned(img, a))
        if g is None:
            continue
        inter = (stack * g[None]).sum((1, 2))
        union = (np.maximum(stack, g[None])).sum((1, 2))
        sc = inter / np.maximum(union, 1e-6) - HOLE_COST * np.abs(th - nh)
        up = ((-a - face_ref + 180.0) % 360.0) - 180.0
        if abs(up) > FACE_DEG:
            sc = sc - FACE_COST
        for v in range(10):
            s = float(sc[vals == v].max())
            if s > best[v]:
                best[v], best_up[v] = s, (-a + 180.0) % 360.0 - 180.0
    order = np.argsort(-best)
    v = int(order[0])
    return {"value": v, "up_deg": float(best_up[v]), "score": float(best[v]), "margin": float(best[v] - best[order[1]]), "second": int(order[1]),
            "scores": np.round(best, 3).tolist(), "ups": np.round(best_up, 1).tolist(), "holes": nh}


def read_as(img, value, step_deg=STEP_DEG):
    """The best reading of img as the given value (all turns, no facing prior): for a tile whose value is already known (looked at
    again after it was moved). -> dict(value, up_deg, score) or None."""
    templates()
    stack = _T["stack"][_T["vals"] == value]
    th = _T["holes"][_T["vals"] == value]
    img = (np.asarray(img) > 0).astype(np.uint8)
    if img.sum() < 50:
        return None
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nh = holes(img, min_px=max(6, int(0.004 * img.sum())))
    best = (-9.0, 0.0)
    for k in range(int(round(360.0 / step_deg))):
        a = k * step_deg
        g, _ = _norm(_turned(img, a))
        if g is None:
            continue
        sc = float((((stack * g[None]).sum((1, 2)) / np.maximum(np.maximum(stack, g[None]).sum((1, 2)), 1e-6)) - HOLE_COST * np.abs(th - nh)).max())
        if sc > best[0]:
            best = (sc, (-a + 180.0) % 360.0 - 180.0)
    return {"value": int(value), "up_deg": float(best[1]), "score": float(best[0]), "holes": nh}


def refine_up(img, value, up_deg, span=6.0, step=0.5):
    """Finer heading of the numeral's up around up_deg (same score, best template of that value)."""
    templates()
    stack = _T["stack"][_T["vals"] == value]
    img = (np.asarray(img) > 0).astype(np.uint8)
    best = (-9.0, up_deg)
    for u in np.arange(up_deg - span, up_deg + span + 1e-9, step):
        g, _ = _norm(_turned(img, -u))
        if g is None:
            continue
        sc = float(((stack * g[None]).sum((1, 2)) / np.maximum(np.maximum(stack, g[None]).sum((1, 2)), 1e-6)).max())
        if sc > best[0]:
            best = (sc, float(u))
    return best[1]
