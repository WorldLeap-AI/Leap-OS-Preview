"""Reading a digit printed on a flat card from a camera image, with generic knowledge only. numpy + OpenCV only; nothing from the
benchmark. (One of three digit readers in the library: see the note in glyphs.py.)

The card is found in the image (its segmentation mask -> the four corners of its outline), its face is resampled square by the
homography of those corners (no card size, no pose needed), the ink is cut out (Otsu: the smaller brightness class, so dark on light
and light on dark both work), and the ink is compared with digits rendered from OpenCV's built-in Hershey stroke fonts at many stroke
weights. Both the query and every template are reduced to the same normal form (cropped to the ink, scaled to a fixed height, centred,
slightly blurred); the score of a digit is its best normalised correlation over the templates. A topology check makes it font-robust:
the number of enclosed holes (0: 1 2 3 5 7, 1: 0 4 6 9, 2: 8) and, for one hole, whether it sits high (4 9) or low (6) must agree with
the class.

  read_card(rgb, mask, digits=range(10))   the card a mask covers -> dict(digit, score, margin, corners, fill, scores, info) or None
  read_digit(gray_patch, digits)           a rectified face -> (digit or None, score, margin to the runner-up, {digit: score}, info)
  quad_corners, quad_fill, rectify_quad    the four corners of a mask's outline; how much of that quadrilateral the mask fills; the face
                                           resampled to a square
  digit_ink, normal_form, holes, bank      ink of a face; the normal form; hole count and height; the rendered templates
  vote(reads)                              several reads of one card (frames or views) -> digit by score-weighted votes
  card_base(cam, corners, z_table)         where a card standing on the table touches it (midpoint, edge length, yaw)

Merged 2026-11-11 from acct2-press_by_number's `_press_by_number_read.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: in-process runs on new layouts (s101 / s110 / s111 / s112, 140 episodes): both cards
read right in 140/140 (280 cards, no error). Offline on 18 head images: 36/36, and 16/16 with the images inverted (light ink on dark);
top score 0.89-0.99, smallest margin to the runner-up 0.061 (8 against 3 / 6).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

H, W = 40, 40  # normal form
HOLES = {0: 1, 1: 0, 2: 0, 3: 0, 4: 1, 5: 0, 6: 1, 7: 0, 8: 2, 9: 1}
FACES = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_PLAIN)
WEIGHTS = (0.05, 0.09, 0.13, 0.17, 0.21)  # stroke width as a fraction of the glyph height (light .. heavy print)


# ---------------------------------------------------------------------------------------------------------------- the card's outline

def quad_corners(mask):
    """Four corners (TL, TR, BR, BL in the image) of the convex outline of the largest blob of a mask, or None."""
    m = np.ascontiguousarray(mask.astype(np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    quad = None
    if hasattr(cv2, "approxPolyN"):
        try:
            quad = cv2.approxPolyN(hull, 4, ensure_convex=True).reshape(-1, 2).astype(np.float64)
        except cv2.error:
            quad = None
    if quad is None or len(quad) != 4:
        peri = cv2.arcLength(hull, True)
        for eps in np.linspace(0.01, 0.12, 23):
            ap = cv2.approxPolyDP(hull, eps * peri, True)
            if len(ap) == 4:
                quad = ap.reshape(-1, 2).astype(np.float64)
                break
    if quad is None or len(quad) != 4:
        return None
    top = quad[np.argsort(quad[:, 1])[:2]]
    bot = quad[np.argsort(quad[:, 1])[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bot[np.argsort(bot[:, 0])]
    return np.array([tl, tr, br, bl])


def quad_fill(mask, corners):
    """Share of the quadrilateral covered by the mask (a card's mask fills its outline; a loose blob does not)."""
    area = cv2.contourArea(np.asarray(corners, dtype=np.float32))
    return float(mask.sum()) / max(area, 1.0)


def rectify_quad(gray, corners, size=96, inset=0.08):
    """Resample the inside of an image quadrilateral (TL, TR, BR, BL) to a size x size square (homography), dropping `inset` of the side
    at each border (the card's edge and its shading)."""
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    Hm = cv2.getPerspectiveTransform(np.float32(corners), dst)
    warped = cv2.warpPerspective(gray, Hm, (size, size), flags=cv2.INTER_LINEAR)
    i0, i1 = int(round(inset * size)), int(round((1 - inset) * size))
    return warped[i0:i1, i0:i1]


# ---------------------------------------------------------------------------------------------------------------- ink and normal form

def normal_form(ink_bin):
    """Binary digit image (0/1) -> (H, W) float32 normal form, or None."""
    ys, xs = np.nonzero(ink_bin)
    if len(ys) < 10:
        return None
    crop = ink_bin[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = crop.shape
    s = (H - 4) / h
    nw = max(1, min(W - 2, int(round(w * s))))
    crop = cv2.resize(crop, (nw, H - 4), interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W), np.float32)
    x0 = (W - nw) // 2
    out[2:H - 2, x0:x0 + nw] = crop
    return cv2.GaussianBlur(out, (5, 5), 1.0)


def holes(ink_bin):
    """(number of enclosed holes, mean row of the holes in [0, 1] of the digit's height) of a binary digit."""
    ys, xs = np.nonzero(ink_bin)
    if len(ys) == 0:
        return 0, None
    crop = ink_bin[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    pad = np.pad(crop, 1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats((1 - pad).astype(np.uint8), 4)
    found = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if x == 0 or y == 0 or x + w >= pad.shape[1] or y + h >= pad.shape[0]:
            continue  # the background around the digit
        if a < max(4, 0.01 * crop.size):
            continue
        found.append(cent[i][1] / pad.shape[0])
    return len(found), (float(np.mean(found)) if found else None)


def digit_ink(gray_patch):
    """Binary ink of a digit printed on a plain face (patch = the face only): Otsu splits the face in two brightness classes and the
    smaller class is the ink (dark print on a light card or light print on a dark one); then the component(s) that make up the digit
    (the largest one and those of similar size near the middle; nothing touching the border)."""
    g = cv2.GaussianBlur(gray_patch.astype(np.uint8), (3, 3), 0)
    _, b = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if b.mean() > 0.5:  # the dark class is the larger one: the print is the light class
        b = 1 - b
    n, lab, stats, cent = cv2.connectedComponentsWithStats(b.astype(np.uint8), 8)
    if n <= 1:
        return None
    h, w = b.shape
    keep = np.zeros_like(b)
    inner = []
    for i in range(1, n):
        x, y, ww, hh, a = stats[i]
        touches = x == 0 or y == 0 or x + ww >= w or y + hh >= h
        cx, cy = cent[i]
        if not touches and 0.15 * w < cx < 0.85 * w and 0.1 * h < cy < 0.9 * h:
            inner.append((a, i))
    if not inner:
        return None
    big = max(a for a, _ in inner)
    for a, i in inner:
        if a >= 0.25 * big:
            keep[lab == i] = 1
    return keep if keep.any() else None


# ---------------------------------------------------------------------------------------------------------------- templates

def _render(d, face, weight, slant=0.0, size=160):
    """A digit drawn with a Hershey font, stroke width = weight x glyph height; slant shears it (italic print)."""
    scale = 4.0
    (tw, th), _ = cv2.getTextSize(str(d), face, scale, 1)
    scale *= 120.0 / max(th, 1)
    thick = max(1, int(round(weight * 120)))
    img = np.zeros((size + 120, size + 120), np.uint8)
    cv2.putText(img, str(d), (40, 40 + 120 + 20), face, scale, 255, thick, cv2.LINE_AA)
    if slant:
        M = np.float32([[1, -slant, slant * img.shape[0] / 2], [0, 1, 0]])
        img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    return (img > 127).astype(np.uint8)


_BANK = None


def bank():
    """{digit: [normal forms]} rendered once from the built-in fonts."""
    global _BANK
    if _BANK is None:
        out = {d: [] for d in range(10)}
        for d in range(10):
            for face in FACES:
                for w in WEIGHTS:
                    for slant in (0.0, 0.12):
                        nf = normal_form(_render(d, face, w, slant))
                        if nf is not None:
                            out[d].append((nf - nf.mean()) / (nf.std() + 1e-6))
        _BANK = out
    return _BANK


def read_digit(gray_patch, digits=range(10)):
    """A rectified card face (grey) -> (digit or None, score, margin to the runner-up, {digit: score}, info)."""
    ink = digit_ink(gray_patch)
    if ink is None:
        return None, 0.0, 0.0, {}, {"ink": 0}
    q = normal_form(ink)
    if q is None:
        return None, 0.0, 0.0, {}, {"ink": int(ink.sum())}
    nh, hy = holes(ink)
    qz = (q - q.mean()) / (q.std() + 1e-6)
    B = bank()
    scores = {d: max(float((qz * t).mean()) for t in B[d]) for d in digits}
    allowed = []
    for d in digits:
        ok = HOLES[d] == nh
        if ok and nh == 1 and hy is not None and d in (4, 6, 9):
            ok = (hy > 0.5) if d == 6 else (hy < 0.55)
        if ok:
            allowed.append(d)
    cand = allowed or list(digits)
    best = max(cand, key=lambda d: scores[d])
    rest = sorted((scores[d] for d in cand if d != best), reverse=True)
    if not rest:  # the topology leaves one class: the runner-up is the best of the others, and the topology counts for a little
        rest = [max([scores[d] for d in digits if d != best] or [0.0]) - 0.05]
    margin = scores[best] - rest[0]
    ys, xs = np.nonzero(ink)
    info = {"holes": nh, "hole_y": None if hy is None else round(hy, 2), "topology_used": len(allowed) > 0 and len(allowed) < len(list(digits)),
            "ink_h": int(ys.max() - ys.min() + 1), "aspect": round(float(xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1), 2)}
    return best, scores[best], margin, scores, info


def read_card(rgb, mask, size=96, digits=range(10)):
    """Read the digit on the card a segmentation mask covers. -> dict(digit, score, margin, corners, fill, scores, info) or None."""
    corners = quad_corners(mask)
    if corners is None:
        return None
    gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    best = None
    for inset in (0.08, 0.12, 0.05):
        patch = rectify_quad(gray, corners, size=size, inset=inset)
        d, s, m, sc, info = read_digit(patch, digits)
        if d is not None and (best is None or s > best["score"]):
            best = {"digit": d, "score": s, "margin": m, "scores": sc, "info": dict(info, inset=inset)}
        if d is not None and s > 0.85 and m > 0.08:
            break
    if best is None:
        return {"digit": None, "score": 0.0, "margin": 0.0, "corners": corners, "fill": quad_fill(mask, corners), "scores": {}, "info": {}}
    best.update(corners=corners, fill=quad_fill(mask, corners))
    return best


def vote(reads):
    """Several reads of one card (frames or views) -> (digit, total score, margin) by score-weighted votes."""
    tot = {}
    for r in reads:
        if r and r.get("digit") is not None:
            tot[r["digit"]] = tot.get(r["digit"], 0.0) + max(0.0, r["score"]) * (1.0 + r["margin"])
    if not tot:
        return None, 0.0, 0.0
    order = sorted(tot.items(), key=lambda kv: -kv[1])
    return order[0][0], order[0][1], order[0][1] - (order[1][1] if len(order) > 1 else 0.0)


def card_base(cam, corners, z_table):
    """Where a card standing on the table touches it: its lower corners' rays meet the table plane. -> (midpoint xy, edge length m, yaw)."""
    bl, br = corners[3], corners[2]
    P = cam.to_plane(np.array([bl[0], br[0]]), np.array([bl[1], br[1]]), z_table)
    e = P[1] - P[0]
    return 0.5 * (P[0][:2] + P[1][:2]), float(np.hypot(e[0], e[1])), float(math.atan2(e[1], e[0]))
