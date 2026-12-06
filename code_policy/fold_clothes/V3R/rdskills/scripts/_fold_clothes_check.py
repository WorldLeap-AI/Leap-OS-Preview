"""fold_clothes: the script's own check of the fold, from the head camera, and what a repair is aimed at.

Before folding, the script measured the flat garment (_fold_clothes_see.Garment: its frame, with u across from the left sleeve to the
right one and v from the hem to the collar, and its body's box). Folded the way the script folds it, the cloth lies over the upper
half of that body box: the sleeves on the chest, the hem over on the shoulders. So the check looks at the cloth now (SAM 3 garment
mask in the head image, cast onto the table) in the garment's frame from before, and counts the cloth that lies outside that region
(beyond the body's sides, or below the fold line - the middle of the body's height):
  - much of it below the fold line: the hem is not over (redo the hem fold from the lowest cloth);
  - else a small part outside: a sleeve or cuff sticking out (redo that sleeve from the outermost cloth, on its side).
Only shares of the cloth seen are compared (no garment size is assumed). A cuff that ends inside the body's outline but away from
the opposite chest does not show in the outline: this check does not see it.
"""

from __future__ import annotations

import math

import numpy as np

from . import _fold_clothes_see as FS

# [src:hand-set] cloth up to this far (m) beyond the body's measured side edges still counts as folded in (a folded body bulges a little)
MARGIN_U = 0.03
# [src:hand-set] cloth up to this far (m) below the fold line (the middle of the measured body height) still counts as folded over
MARGIN_V = 0.04
OUT_MAX = 0.02  # [src:hand-set] something sticks out (a sleeve) when more than this share of the cloth seen lies outside the folded region
HEM_MAX = 0.25  # [src:hand-set] the hem is not over when more than this share of the cloth seen lies below the fold line (a quarter)
MIN_CELLS = 200  # [src:hand-set] fewer 4 mm table cells of cloth than this (0.003 m2): too little cloth seen to judge
# [src:hand-set] the mask taken for the garment now is the one with the most cloth over (and up to this far around) the body measured
#   before folding, less what it has further away (in random scenes another thing can score higher for the garment words, and a mask
#   of the whole table covers the body too)
NEAR_BODY = 0.10
# [src:hand-set] and it has to cover at least this share of a folded top's expected area (half the measured body box): less is
#   another thing or a broken mask, and no verdict is drawn from it
MIN_FOLDED_SHARE = 0.3
EDGE_Q = 2.0  # [src:hand-set] percentile used for 'the outermost cloth' on a side or 'the lowest cloth' (robust to a stray cell)


def _garment_masks(rgb, prompts, exclude):
    """Every mask SAM 3 gives for the garment words (the robot's own body left out), the same thing under several words merged."""
    from .. import seg as SG

    res = SG.segmenter().many(rgb, list(prompts), 0.1, 30)
    objs = []  # [score sum, mask]
    for text in prompts:
        sc, ms = res[text]
        for sv, m in zip(sc, ms):
            if exclude is not None:
                m = m & ~exclude
            if m.sum() < 30:
                continue
            hit = next((o for o in objs if SG.iou(m, o[1]) > 0.5), None)
            if hit is None:
                objs.append([float(sv), m])
            else:
                hit[0] += float(sv)
    return objs


def layout(cam, rgb, prompts, exclude, g):
    """Where the cloth is now, in the frame of the garment measured before folding (a GPU job): the garment mask is the one with the
    most cloth over the body measured before. -> dict or None (no mask, or none covering enough of where the folded top should be)."""
    b = g.box
    expected = 0.5 * (b["u_r"] - b["u_l"]) * b["h"] / FS.RES ** 2
    best = None
    for score, m in _garment_masks(rgb, tuple(dict.fromkeys(tuple(prompts) + FS.GENERIC)), exclude):
        occ, unk, (x0, y0) = FS.table_raster(cam, m, exclude, centre=np.asarray(g.centre, dtype=np.float64))
        rr, cc = np.nonzero(occ)
        if not len(rr):
            continue
        xy = np.stack((x0 + (cc + 0.5) * FS.RES, y0 + (rr + 0.5) * FS.RES), 1)
        uv = g.to_local(xy)
        inside = ((uv[:, 0] > b["u_l"] - NEAR_BODY) & (uv[:, 0] < b["u_r"] + NEAR_BODY) & (uv[:, 1] > b["hem_v"] - NEAR_BODY)
                  & (uv[:, 1] < b["v_top"] + NEAR_BODY))
        near, far = int(inside.sum()), int((~inside).sum())
        if best is None or near - far > best[0] - best[1]:
            best = (near, far, score, m, uv, unk, occ)
    if best is None or best[0] < MIN_FOLDED_SHARE * expected or best[1] > best[0]:
        return None
    near, far, score, m, uv, unk, occ = best
    v_fold = b["hem_v"] + 0.5 * b["h"]
    left = uv[:, 0] < b["u_l"] - MARGIN_U
    right = uv[:, 0] > b["u_r"] + MARGIN_U
    below = uv[:, 1] < v_fold - MARGIN_V
    n = max(len(uv), 1)
    return {"n": int(len(uv)), "uv": uv.astype(np.float32), "v_fold": float(v_fold), "mask_px": int(m.sum()), "score": round(float(score), 3),
            "near": near, "far": far, "expected": int(expected),
            "left": round(float(left.sum()) / n, 3), "right": round(float(right.sum()) / n, 3), "low": round(float(below.sum()) / n, 3),
            "out": round(float((left | right | below).sum()) / n, 3), "unknown": int((unk & ~occ).sum())}


def outside(lay, g):
    """The cloth cells outside the folded region and how far out each is (m), in the garment frame."""
    uv, b = lay["uv"].astype(np.float64), g.box
    du = np.maximum(b["u_l"] - MARGIN_U - uv[:, 0], 0.0) + np.maximum(uv[:, 0] - b["u_r"] - MARGIN_U, 0.0)
    dv = np.maximum(lay["v_fold"] - MARGIN_V - uv[:, 1], 0.0)
    d = np.hypot(du, dv)
    keep = d > 0
    return uv[keep], d[keep]


def faults(lay, g):
    """What is not folded, from a layout: [] (folded), ['hem'], or ['left'] / ['right'] (the sleeve on that side sticks out);
    None when there is too little cloth seen to judge."""
    if lay is None or lay["n"] < MIN_CELLS:
        return None
    if lay["low"] > HEM_MAX:
        return ["hem"]
    if lay["out"] > OUT_MAX:
        out, _ = outside(lay, g)
        return ["left" if float(np.median(out[:, 0])) < 0.0 else "right"]
    return []


def summary(lay):
    return None if lay is None else {k: lay[k] for k in ("n", "left", "right", "low", "out", "mask_px", "score")}


def hem_targets(lay, g, hem_in, side_in, past):
    """Pinch points for redoing the hem fold from the cloth below the fold line: per arm (0 = left, 1 = right) the lowest cloth near that
    side (moved hem_in up from the edge and side_in in from the side) and where it goes (past the body's top edge). -> P or None."""
    uv, b = lay["uv"].astype(np.float64), g.box
    below = uv[uv[:, 1] < lay["v_fold"] - MARGIN_V]
    if len(below) < 20:
        return None
    v_low = float(np.percentile(below[:, 1], EDGE_Q))
    edge = below[below[:, 1] < v_low + 0.03]  # [src:hand-set] the lowest 3 cm band: where the hem edge lies now
    if len(edge) < 6:
        edge = below
    u_l = float(np.percentile(edge[:, 0], EDGE_Q))
    u_r = float(np.percentile(edge[:, 0], 100.0 - EDGE_Q))
    a = math.atan2(g.ey[1], g.ey[0])
    P = {}
    for arm, u in ((0, u_l + side_in), (1, u_r - side_in)):
        P[arm] = {"hem_pinch": g.to_env([u, v_low + hem_in]), "hem_to": g.to_env([u, b["v_top"] + past]), "hem_a": a}
    return P


def sleeve_target(lay, g, side, cuff_in):
    """Pinch point and finger heading for redoing the sleeve that sticks out on that side: the cloth farthest outside the folded
    region on that side (its end), moved cuff_in back along the cloth towards the region. -> (env xy, heading) or None."""
    out, d = outside(lay, g)
    if len(out) < 10:
        return None
    sel = out[:, 0] < 0.0 if side == "left" else out[:, 0] >= 0.0
    if sel.sum() < 10:
        sel = np.ones(len(out), bool)
    out, d = out[sel], d[sel]
    far = float(np.percentile(d, 100.0 - EDGE_Q))
    tip = out[d >= far - 0.02]  # [src:hand-set] the outermost 2 cm of the cloth that sticks out
    end = np.median(tip, 0)
    rest = out[d < far - 0.02]
    toward = (np.median(rest, 0) if len(rest) >= 5 else np.array([0.0, lay["v_fold"]])) - end  # along the cloth, back towards the region
    toward /= max(float(np.linalg.norm(toward)), 1e-6)
    pinch = g.to_env(end + cuff_in * toward)
    along = toward[0] * g.ex + toward[1] * g.ey  # env direction from the end back along the sleeve
    return pinch, math.atan2(along[1], along[0]) + math.pi / 2
