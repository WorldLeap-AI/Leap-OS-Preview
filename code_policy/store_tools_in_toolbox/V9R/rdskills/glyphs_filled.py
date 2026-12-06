"""Reading a flat digit block when its small holes cannot be seen: glyphs_flat.read / read_as with a second, hole-filled template.

glyphs_flat matches the outline seen from above against rendered digits and charges for a wrong number of holes. On some textures of
the random mode the 3 mm holes of 6 / 8 / 9 are in shadow, no mask shows them (maskcolour does not recover them either), and the hole
charge then turns those digits into a 5. Here every template with holes (0 4 6 8 9 in some of the fonts) also exists with its holes
filled, counted as having none and charged FILLED_COST extra. When the holes are visible the true template still leads (the filled
one pays HOLE_COST per missing hole); when they are not, the outer outline alone tells an 8 from a 5.

    from rdskills import glyphs_filled as GH
    r = GH.read(img)                # same call and result as glyphs_flat.read
    r = GH.read_as(img, value)      # same as glyphs_flat.read_as

Everything else (rasters, refine_up, colour_refine, ...) is used from glyphs_flat, which is unchanged.

Merged 2026-11-11 from acct2-arrange_largest_number (_arrange_largest_number_glyph.py, the whole file; identical to its frozen V2R).
Evidence: 291 readings from held-out dumps re-read offline: 267 right with glyphs_flat.read, 289 with this; every 6 / 8 / 9 -> 5 is gone,
standard-mode readings unchanged. Held-out random s103 0-29 with the V2R: mostly all right (an 8 -> 6 and a 7 -> 1 once or twice).
"""

from __future__ import annotations

import cv2
import numpy as np

from . import glyphs_flat as GF

FILLED_COST = 0.03
_T = {}


def _fill(img):
    """Binary image with its enclosed holes filled."""
    m = (img > 0).astype(np.uint8)
    pad = np.pad(1 - m, 1, constant_values=1)
    n, lab = cv2.connectedComponents(pad, connectivity=4)
    outside = lab == lab[0, 0]
    return (~outside[1:-1, 1:-1]).astype(np.uint8)


def templates():
    """glyphs_flat's rendered glyphs plus, for those with holes, the same glyph filled in. -> (stack, vals, holes, extra cost)."""
    if "stack" not in _T:
        gs, vs, hs, cs = [], [], [], []
        for f in GF.FONTS:
            for wr in GF.WEIGHTS:
                for d in range(10):
                    H = 160
                    scale = cv2.getFontScaleFromHeight(f, H)
                    th = max(1, int(round(wr * H)))
                    img = np.zeros((2 * H + 2 * th, 2 * H + 2 * th), np.uint8)
                    (tw, tht), _ = cv2.getTextSize(str(d), f, scale, th)
                    cv2.putText(img, str(d), ((img.shape[1] - tw) // 2, (img.shape[0] + tht) // 2), f, scale, 255, th, cv2.LINE_AA)
                    img = (img > 127).astype(np.uint8)
                    nh = GF.holes(img, min_px=40)
                    g, _ = GF._norm(img)
                    gs.append(g), vs.append(d), hs.append(nh), cs.append(0.0)
                    if nh:
                        g2, _ = GF._norm(_fill(img))
                        gs.append(g2), vs.append(d), hs.append(0), cs.append(FILLED_COST)
        _T.update(stack=np.stack(gs), vals=np.array(vs), holes=np.array(hs), cost=np.array(cs))
    return _T["stack"], _T["vals"], _T["holes"], _T["cost"]


def read(img, step_deg=GF.STEP_DEG, face_ref=0.0):
    """glyphs_flat.read with the filled-in glyphs too. -> same dict."""
    stack, vals, th, extra = templates()
    img = (np.asarray(img) > 0).astype(np.uint8)
    if img.sum() < 50:
        return None
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nh = GF.holes(img, min_px=max(6, int(0.004 * img.sum())))
    best = np.full(10, -9.0)
    best_up = np.zeros(10)
    pen = GF.HOLE_COST * np.abs(th - nh) + extra
    for k in range(int(round(360.0 / step_deg))):
        a = k * step_deg
        g, _ = GF._norm(GF._turned(img, a))
        if g is None:
            continue
        inter = (stack * g[None]).sum((1, 2))
        union = (np.maximum(stack, g[None])).sum((1, 2))
        sc = inter / np.maximum(union, 1e-6) - pen
        up = ((-a - face_ref + 180.0) % 360.0) - 180.0
        if abs(up) > GF.FACE_DEG:
            sc = sc - GF.FACE_COST
        for v in range(10):
            s = float(sc[vals == v].max())
            if s > best[v]:
                best[v], best_up[v] = s, (-a + 180.0) % 360.0 - 180.0
    order = np.argsort(-best)
    v = int(order[0])
    return {"value": v, "up_deg": float(best_up[v]), "score": float(best[v]), "margin": float(best[v] - best[order[1]]), "second": int(order[1]),
            "scores": np.round(best, 3).tolist(), "ups": np.round(best_up, 1).tolist(), "holes": nh}


def read_as(img, value, step_deg=GF.STEP_DEG):
    """glyphs_flat.read_as with the filled-in glyphs too."""
    stack, vals, th, extra = templates()
    sel = vals == value
    stack, th, extra = stack[sel], th[sel], extra[sel]
    img = (np.asarray(img) > 0).astype(np.uint8)
    if img.sum() < 50:
        return None
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nh = GF.holes(img, min_px=max(6, int(0.004 * img.sum())))
    pen = GF.HOLE_COST * np.abs(th - nh) + extra
    best = (-9.0, 0.0)
    for k in range(int(round(360.0 / step_deg))):
        a = k * step_deg
        g, _ = GF._norm(GF._turned(img, a))
        if g is None:
            continue
        sc = float((((stack * g[None]).sum((1, 2)) / np.maximum(np.maximum(stack, g[None]).sum((1, 2)), 1e-6)) - pen).max())
        if sc > best[0]:
            best = (sc, (-a + 180.0) % 360.0 - 180.0)
    return {"value": int(value), "up_deg": float(best[1]), "score": float(best[0]), "holes": nh}


colour_refine, glyph_of, refine_up, holes = GF.colour_refine, GF.glyph_of, GF.refine_up, GF.holes
