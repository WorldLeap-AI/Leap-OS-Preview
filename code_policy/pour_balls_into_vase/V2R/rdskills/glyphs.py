"""Reading digits and arithmetic symbols from metric top views of the table, and the arithmetic of a row "a op b = r" with one symbol
missing. numpy + OpenCV only; nothing from the benchmark.

Digits: the silhouette of a numeral (a binary mask in a top view of the table, rows = away from the robot at the top) is matched against
digits drawn with OpenCV's built-in Hershey vector fonts with thick round strokes (a generic "rounded" type face), over the full turn,
after scaling both shapes into the same box (so the piece's size is never assumed).
Ambiguity under a half turn (6 / 9; the 2-fold 0 and 8) is settled by the usual reading convention: a numeral lying on a table is read
the way that needs the least turning for the person at the robot.
Symbols (+ - x / =) printed in a light colour on a dark disc: the light marks' connected components and their shapes decide; the yaw
comes from the marks' orientation.
Arithmetic: integer semantics (minus not below zero, exact division, not by zero); the missing symbol can be any of the row's slots.

  read_digit, digit_ranking, digit_probs   one numeral's silhouette -> {digit: (score, angle_deg)}; the ranking under the least-turning
                                           convention; soft probabilities over the ten digits
  hole_mask, holes, glyph_size, rot_mask, templates   the matcher's parts: holes of a shape, stroke width and height, rotation, the
                                           rendered templates (stroke width follows the observed one)
  light_marks, symbol_on_disc              the light marks on a dark disc -> (plus / minus / multiplication / division / equal, confidence, yaw)
  calc, holds, answers, best_rows          the row's arithmetic: is it true, which symbol fits the missing slot, the most probable
                                           readings of the other slots that leave an answer

THE BASE OF THIS MODULE MAY CHANGE. Three ports wrote a digit reader. This one was validated first and is here as it is; the other two
are in the library next to it, also unchanged: glyphs_flat.py (a flat numeral piece's outline -> value, heading of its 'up', margin)
and glyphs_cards.py (a digit printed on a card, the face rectified from its four corners). They have not been compared on one set of
images yet. When they have, the best matcher becomes the core here and the others become front ends of it; function names stay.
Until then pick by input: a silhouette mask in a top view -> this module or glyphs_flat; a printed face in a camera image -> glyphs_cards.
(The colour re-segmentation this reader needs before it, because SAM 3 fills the holes of 0 6 8 9, is maskcolour.refine.)

Merged 2026-11-11 from acct2-solve_equation's `_solve_equation_read.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: the frozen V1R end to end, in-process on new layouts (s102 0-19): 15/20. Digits on
held-out outlines (s101 4-21, 263 numerals, against the layout's values in development): 153/174 from close top-down looks (0.8 mm/px),
63/77 from the head camera (2.4 mm/px); symbols 115/115 (s101 12-31). Known limit: 6 / 8 / 9 and 5 / 6 of a rounded toy type face are
confused under generic fonts; read from a close top-down look whenever there is one.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

NORM = 40  # normalised box side (px)
OPS = ("plus", "minus", "multiplication", "division")
_FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX)  # sans-serif vector fonts (the serif ones have feet and curls)
_TPL = {}
HOLE_MIN = 0.012  # a hole counts when it is at least this share of the glyph's box (smaller ones are shading / mask noise)
HOLE_PEN = 0.07  # score lost per hole too many or too few (only when the glyph is resolved well enough to show its holes)
HOLE_W = 0.2  # weight of the overlap of the holes themselves (their places tell 6, 9, 8 and 0 apart)
FILL_W = 0.0  # weight of the overlap of the outer outlines (holes filled: shading specks and small slits do not count there)


def _norm(mask, other=None):
    """Crop to the shape's box and scale it into a NORM x NORM box keeping its aspect ratio (centred), as float in [0, 1]. other: a
    second image cropped and scaled the same way (the shape's holes). -> array, or (array, array) with other."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return None if other is None else (None, None)
    box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    s = (NORM - 2) / max(h, w)
    hh, ww = max(1, int(round(h * s))), max(1, int(round(w * s)))
    y0, x0 = (NORM - hh) // 2, (NORM - ww) // 2
    outs = []
    for im in ((mask,) if other is None else (mask, other)):
        r = cv2.resize(im[box].astype(np.float32), (ww, hh), interpolation=cv2.INTER_AREA)
        o = np.zeros((NORM, NORM), np.float32)
        o[y0: y0 + hh, x0: x0 + ww] = r
        outs.append(o)
    return outs[0] if other is None else (outs[0], outs[1])


def hole_mask(mask):
    """The holes of a shape (inside its outer outline, not part of it) that are at least HOLE_MIN of its box."""
    m = mask.astype(np.uint8)
    ys, xs = np.nonzero(m)
    out = np.zeros(m.shape, bool)
    if len(xs) < 5:
        return out
    box = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return out
    keep = [c for c, h in zip(cnts, hier[0]) if h[3] >= 0 and cv2.contourArea(c) >= HOLE_MIN * box]
    if keep:
        out = cv2.drawContours(np.zeros_like(m), keep, -1, 1, -1).astype(bool) & ~mask.astype(bool)
    return out


def rot_mask(mask, deg):
    """Rotate a binary mask by deg (counter-clockwise as seen with rows going down) on a canvas big enough to hold it."""
    h, w = mask.shape
    d = int(math.ceil(math.hypot(h, w))) + 2
    c = np.zeros((d, d), np.uint8)
    y0, x0 = (d - h) // 2, (d - w) // 2
    c[y0: y0 + h, x0: x0 + w] = mask.astype(np.uint8) * 255
    M = cv2.getRotationMatrix2D((d / 2, d / 2), deg, 1.0)
    return cv2.warpAffine(c, M, (d, d), flags=cv2.INTER_LINEAR) > 127


def holes(mask):
    """Number of holes in a binary shape (inner contours of at least HOLE_MIN of its box)."""
    m = mask.astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 5:
        return 0
    box = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    return sum(1 for c, h in zip(cnts, hier[0]) if h[3] >= 0 and cv2.contourArea(c) >= HOLE_MIN * box)


def glyph_size(mask):
    """(stroke width, glyph height) in px: twice the median of the distance transform along its ridge, and the long side of the
    shape's smallest enclosing rectangle (digits are taller than wide)."""
    m = mask.astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (dt > 0.5)
    w = 2.0 * float(np.median(dt[ridge])) if ridge.any() else 1.0
    ys, xs = np.nonzero(m)
    (_, _), (a, b), _ = cv2.minAreaRect(np.stack((xs, ys), 1).astype(np.float32))
    return w, max(a, b, 1.0)


def _render(ch, font, rel_thick, size=200):
    """One character drawn with a Hershey font, stroke width rel_thick x its height. -> bool mask."""
    scale = size / 30.0
    (tw, th), _ = cv2.getTextSize(ch, font, scale, 1)
    t = max(1, int(round(rel_thick * th)))
    img = np.zeros((th * 2 + 4 * t, tw + 4 * t + th), np.uint8)
    cv2.putText(img, ch, (2 * t, th + 2 * t), font, scale, 255, t, cv2.LINE_AA)
    return img > 127


def templates(rel=0.22):
    """{digit: [(normalised template, number of holes, normalised hole image), ...]} for strokes rel x the glyph's height (built once
    per 0.02 step of rel)."""
    k = int(round(float(np.clip(rel, 0.10, 0.36)) / 0.02))
    if k not in _TPL:
        out = {}
        for d in range(10):
            out[d] = []
            for f in _FONTS:
                m = _render(str(d), f, 0.02 * k)
                n, hn = _norm(m, hole_mask(m))
                out[d].append((n, holes(m), hn, np.clip(n + hn, 0.0, 1.0)))
        _TPL[k] = out
    return _TPL[k]


def _score(n, t):
    """Overlap of two normalised soft shapes (IoU of the soft masks)."""
    inter = np.minimum(n, t).sum()
    union = np.maximum(n, t).sum()
    return float(inter / max(union, 1e-6))


def read_digit(mask, step=6.0, fine=2.0, use_holes=True):
    """mask: top view of one numeral (rows = far to near: the robot's "up" is the top of the image). -> {digit: (score, angle_deg)}:
    the best overlap of each digit over the full turn and the angle (counter-clockwise as seen from above) that turns the upright digit
    into the observed one. Templates are drawn with the observed stroke width; with use_holes (the camera resolved the glyph well
    enough to show its holes) the number of holes must match too. Coarse search every `step` degrees, then refined around each
    digit's best."""
    m = mask.astype(bool)
    if m.sum() < 15:
        return {}
    w, h = glyph_size(m)
    tpl = templates(w / h)
    nh = holes(m) if use_holes else None
    hm = hole_mask(m) if use_holes else None
    cache = {}

    def norm_at(a):
        k = round(a, 3)
        if k not in cache:  # turn the observation back by a: compare with upright glyphs
            cache[k] = _norm(rot_mask(m, -a), rot_mask(hm, -a)) if use_holes else (_norm(rot_mask(m, -a)), None)
        return cache[k]

    def one(n, t, th, ht, tf):
        sc = _score(n[0], t)
        if FILL_W > 0.0 and n[1] is not None:
            sc = (1.0 - FILL_W) * sc + FILL_W * _score(np.clip(n[0] + n[1], 0.0, 1.0), tf)
        if nh is not None:
            sc -= HOLE_PEN * abs(nh - th)
            if nh > 0 and th > 0:
                sc += HOLE_W * (_score(n[1], ht) - 0.5)  # where the holes are: 6 low, 9 high, 8 both, 0 middle
        return sc

    def score(n, d):
        return max(one(n, t, th, ht, tf) for t, th, ht, tf in tpl[d])

    def turned(sc, a):  # within one digit too, the reading that needs the least turning wins a near tie (0 and 8 look alike upside down)
        return sc - TURN_PENALTY * abs(((a + 180.0) % 360.0) - 180.0) / 180.0

    out = {}
    for a in np.arange(-180.0, 180.0, step):
        n = norm_at(a)
        if n[0] is None:
            continue
        for d in tpl:
            sc = score(n, d)
            if d not in out or turned(sc, a) > turned(*out[d]):
                out[d] = (sc, float(a))
    for d in list(out):
        sc0, a0 = out[d]
        for a in np.arange(a0 - step + fine, a0 + step, fine):
            n = norm_at(float(a))
            if n[0] is None:
                continue
            sc = score(n, d)
            a = float(((a + 180.0) % 360.0) - 180.0)
            if turned(sc, a) > turned(*out[d]):
                out[d] = (sc, a)
    return out


TURN_PENALTY = 0.04  # score lost per half turn of reading angle (settles 6 / 9: read with the least turning)


def digit_ranking(reading):
    """[(digit, adjusted score, raw score, angle)] best first; the adjustment is the least-turning reading convention."""
    rows = [(d, sc - TURN_PENALTY * abs(a) / 180.0, sc, a) for d, (sc, a) in reading.items()]
    rows.sort(key=lambda r: -r[1])
    return rows


def digit_probs(reading, tau=0.025):
    """Soft probabilities over the ten digits from the adjusted scores (temperature tau)."""
    rk = digit_ranking(reading)
    if not rk:
        return {}
    top = rk[0][1]
    w = {d: math.exp((s - top) / tau) for d, s, _, _ in rk}
    z = sum(w.values())
    return {d: v / z for d, v in w.items()}


def light_marks(patch_rgb, disc_mask=None):
    """Light, unsaturated pixels of a top-view patch (a symbol printed in white / light grey), relative to the patch itself: brighter
    than the disc's own median by a clear margin."""
    lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    ref = L[disc_mask] if disc_mask is not None and disc_mask.any() else L.ravel()
    base = float(np.median(ref))
    return (L > base + 0.5 * (255.0 - base)) & (chroma < 25.0)


def symbol_on_disc(white, disc_mask=None):
    """Classify the light marks on a symbol disc (top view, rows = far to near): (name, confidence, yaw_deg). name is one of plus,
    minus, multiplication, division, equal; yaw turns the upright symbol into the observed one (counter-clockwise as seen from above,
    within the symbol's own symmetry)."""
    w = white.astype(np.uint8)
    if disc_mask is not None:
        w &= disc_mask.astype(np.uint8)
    w = cv2.morphologyEx(w, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(w, connectivity=8)
    tot = float(w.sum())
    comps = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= max(4, 0.03 * tot)]
    if not comps:
        return None, 0.0, 0.0
    areas = np.array([stats[k, cv2.CC_STAT_AREA] for k in comps], float)

    def shape(k):
        ys, xs = np.nonzero(lab == k)
        pts = np.stack((xs, -ys), 1).astype(float)  # image x right, y up (= away from the robot)
        pts -= pts.mean(0)
        cov = pts.T @ pts / max(len(pts), 1)
        ev, evec = np.linalg.eigh(cov)
        elong = math.sqrt(ev[1] / max(ev[0], 1e-6))
        ang = math.degrees(math.atan2(evec[1, 1], evec[0, 1]))
        return elong, (ang + 90) % 180 - 90, pts

    big = [k for k, a in zip(comps, areas) if a >= 0.25 * areas.max()]
    if len(comps) >= 3 and len(big) == 1:
        el, ang, _ = shape(big[0])
        if el > 2.0:
            return "division", 0.8, ang
    if len(big) == 2:
        e1, a1, _ = shape(big[0])
        e2, a2, _ = shape(big[1])
        if e1 > 2.0 and e2 > 2.0:
            d = (a2 - a1 + 90) % 180 - 90
            return "equal", 0.8, a1 + 0.5 * d
    if len(big) == 1:
        el, ang, pts = shape(big[0])
        if el > 2.5:
            return "minus", 0.8, ang
        best = None  # a cross: its arms' direction = the angle (mod 90) where the points lie closest to the two axes
        for a in np.arange(-45.0, 45.0, 1.0):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            u = pts[:, 0] * c + pts[:, 1] * s
            v = -pts[:, 0] * s + pts[:, 1] * c
            cost = float(np.mean(np.minimum(np.abs(u), np.abs(v))))
            if best is None or cost < best[0]:
                best = (cost, a)
        a = best[1]
        if abs(a) <= 22.5:
            return "plus", 0.7, a
        return "multiplication", 0.7, (a - 45.0 if a > 0 else a + 45.0)
    return None, 0.0, 0.0


# ---------------------------------------------------------------------------------------------------------------- arithmetic
def calc(a, op, b):
    if op == "plus":
        return a + b
    if op == "minus":
        return a - b if a - b >= 0 else None
    if op == "multiplication":
        return a * b
    if op == "division":
        return a // b if b != 0 and a % b == 0 else None
    return None


def holds(tokens):
    """tokens: the row's symbols left to right (digits 0-9, operator names, 'equal'). Whether they read as a true 'a op b = r' (a, b,
    r numbers of one or more digits)."""
    if any(t is None for t in tokens) or tokens.count("equal") != 1:
        return False
    e = tokens.index("equal")
    left, right = tokens[:e], tokens[e + 1:]
    ops = [i for i, t in enumerate(left) if t in OPS]
    if len(ops) != 1 or not right or any(not isinstance(t, int) for t in right):
        return False
    i = ops[0]
    A, B = left[:i], left[i + 1:]
    if not A or not B or any(not isinstance(t, int) for t in A + B):
        return False

    def num(ds):
        if len(ds) > 1 and ds[0] == 0:
            return None  # no leading zeros
        v = 0
        for d in ds:
            v = 10 * v + d
        return v

    a, b, r = num(A), num(B), num(right)
    if a is None or b is None or r is None:
        return False
    v = calc(a, left[i], b)
    return v is not None and v == r


def answers(tokens, missing):
    """Every symbol that makes the row true when put in slot `missing`."""
    out = []
    for cand in list(range(10)) + list(OPS):
        t = list(tokens)
        t[missing] = cand
        if holds(t):
            out.append(cand)
    return out


def best_rows(dists, missing, k=6):
    """dists: per slot {symbol: probability} (the missing slot's entry is ignored). The most probable readings of the other slots for
    which the row has an answer. -> [(probability, tokens, answers)] best first (at most k)."""
    slots = [s for s in range(len(dists)) if s != missing]
    beams = [(1.0, {})]
    for s in slots:
        opts = sorted(dists[s].items(), key=lambda kv: -kv[1])[:4]
        beams = sorted(((p * q, {**tk, s: v}) for p, tk in beams for v, q in opts if q > 1e-4), key=lambda b: -b[0])[:200]
    out = []
    for p, tk in beams:
        tokens = [tk.get(s) for s in range(len(dists))]
        ans = answers(tokens, missing)
        if ans:
            out.append((p, tokens, ans))
        if len(out) >= k:
            break
    return out
