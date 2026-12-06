"""Reading numeral tiles whose holes may not show (arrange_largest_number's helper, on top of rdskills.glyphs_flat).

glyphs_flat.read counts the holes of the outline (0 6 9: one, 8: two) and charges a mismatch; when a tile's small holes cannot be seen
(held-out cluttered mode: one finish whose 3 mm holes are shadowed, even from 10 cm), an 8, 6 or 9 then reads as 5. Here every glyph
with holes also takes part with its holes filled in (no holes, charged FILLED_COST), so the outer outline alone can still tell an 8
from a 5; when the holes do show, the true glyph keeps its full score and the filled one pays HOLE_COST for each missing hole.
Same interface and reading frame as glyphs_flat.read / read_as (the rest is glyphs_flat's).
"""

from __future__ import annotations

import cv2
import numpy as np

from .. import glyphs_flat as GF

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
