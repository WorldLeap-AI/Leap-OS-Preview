"""Where a flat-lying long-sleeved top is and where its parts are, from the head camera image only (no templates, no meshes).

SAM 3 cuts the garment out by name; the mask is mapped onto the calibrated table plane (a metric raster, each cell looked up through the
camera model, so it has no holes); then the raster's own shape gives everything, using only common sense about tops:
- a top lies mirror-symmetric about its centre line: the line (angle, offset) whose mirror image overlaps the outline best is the
  garment's y axis;
- the body is the thick part: a morphological opening with a disc about as wide as a sleeve removes the sleeves;
- the sleeves join the body at the shoulders, so the end of the centre line where they join is the collar end (+y), the other the hem;
- a cuff is the far end of its sleeve, the hem corners the bottom corners of the body, the shoulders its top corners, the chest its
  upper part.
Frames: env (x right, y away from the robot, z up); garment frame as for any top: x from its left sleeve to its right sleeve, y from the
hem to the collar ("left" = the wearer's left when the collar is away from the robot, i.e. the robot's left).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .. import calib
from .. import seg as SG

TZ = calib.TABLE_Z
# [src:rl] the plane the garment's mask is cast onto, as a height over the table: a correction set by the task's outcome, not a cloth
#   thickness. Dose exploration (fix_o1, 11-18, seed 109 standard layouts 0-19, 20 episodes per value): episode successes 16 / 17 / 19 /
#   18 / 19 / 18 at 0 / 2 / 4 / 6 / 8 / 10 mm (at 0 mm the right cuff was carried out of place in the hem fold); the middle of the
#   plateau 2-10 mm (its upper edge was not reached)
CLOTH_Z = TZ + 0.006
RES = 0.004  # raster cell (m)
SPAN = 0.9  # raster side (m) around the mask's centre on the table
GENERIC = ("clothes", "garment", "clothing")  # generic words for clothes, beside the instruction's own noun


@dataclass
class Garment:
    ok: bool
    centre: np.ndarray  # body centre (env xy)
    ex: np.ndarray  # garment x axis (env, unit 2-vector): from its left sleeve to its right sleeve
    ey: np.ndarray  # garment y axis: from the hem to the collar
    kp: dict  # name -> env xy: left/right cuff, hem corner, shoulder, chest; body extents
    info: dict = field(default_factory=dict)
    box: dict = field(default_factory=dict)  # the body in garment coordinates (m): u_l, u_r, hem_v, v_top, hem corners, top ends, h

    @property
    def yaw(self):
        return math.atan2(self.ex[1], self.ex[0])

    def to_env(self, uv):
        uv = np.asarray(uv, dtype=np.float64)
        return self.centre + uv[..., :1] * self.ex + uv[..., 1:2] * self.ey

    def to_local(self, xy):
        d = np.asarray(xy, dtype=np.float64)[..., :2] - self.centre
        return np.stack((d @ self.ex, d @ self.ey), -1)


# ---------------------------------------------------------------------------------------------- the mask


PARTS = ("collar", "neckline", "hem")  # garment-part words: where they are along the centre line tells the collar end from the hem


def garment_mask(cam, rgb, prompts, exclude=None, threshold=0.1):
    """The garment in the head image and where its parts are: SAM 3 for the garment words (masks of the same thing merged, scores
    summed over the words) and the part words, one image encoding. -> (mask (H, W) bool or None, score, prompt,
    {part: (score, xy of its mask on the table)})."""
    seg = SG.segmenter()
    words = list(dict.fromkeys(list(prompts) + list(PARTS)))
    res = seg.many(rgb, words, threshold, 30)
    objs = []  # [score sum, mask, best prompt, best score]
    for text in prompts:
        sc, ms = res[text]
        for sv, m in zip(sc, ms):
            if exclude is not None:
                m = m & ~exclude
            a = float(m.sum())
            if a < 3000 or a > 200000:  # a garment spread on the table covers tens of thousands of pixels; small hits are other things
                continue
            ok, _ = SG.on_table(cam, m)
            if not ok:
                continue
            hit = next((o for o in objs if SG.iou(m, o[1]) > 0.5), None)
            if hit is None:
                objs.append([float(sv), m, text, float(sv)])
            else:
                hit[0] += float(sv)
                if float(sv) > hit[3]:
                    hit[2], hit[3] = text, float(sv)
    parts = {}
    for w in PARTS:
        sc, ms = res[w]
        if len(sc):
            P = cam.mask_points_on_plane(ms[0], CLOTH_Z)[:, :2]
            P = P[np.isfinite(P).all(1)]
            if len(P):
                parts[w] = (float(sc[0]), np.median(P, 0), ms[0])
    if not objs:
        return None, 0.0, "", parts
    # prefer the big thing when scores are close (a clutter item can match a garment word too)
    best = max(objs, key=lambda o: o[0] + 0.3 * min(1.0, float(o[1].sum()) / 20000.0))
    m = SG.refine_mask(best[1], open_px=1, close_px=2, keep_largest=True)
    return m, float(best[0]), best[2], parts


def table_raster(cam, mask, unknown=None, centre=None, span=SPAN, res=RES, z=CLOTH_Z):
    """Mask -> raster on the plane z: cell (r, c) centre = (x0 + (c + .5) res, y0 + (r + .5) res). Every cell is projected into the
    image and reads the mask there. -> (occ (n, n) bool, unk (n, n) bool, (x0, y0))."""
    if centre is None:
        vs, us = np.nonzero(mask)
        P = cam.to_plane(us + 0.5, vs + 0.5, z)
        centre = np.nanmedian(P[:, :2], 0)
    n = int(round(span / res))
    x0, y0 = centre[0] - 0.5 * span, centre[1] - 0.5 * span
    cs = x0 + (np.arange(n) + 0.5) * res
    rs = y0 + (np.arange(n) + 0.5) * res
    X, Y = np.meshgrid(cs, rs)
    u, v, d = cam.project(np.stack((X, Y, np.full_like(X, z)), -1))
    H, W = mask.shape
    inside = (d > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui, vi = np.clip(u.astype(int), 0, W - 1), np.clip(v.astype(int), 0, H - 1)
    occ = inside & mask[vi, ui]
    unk = ~inside
    if unknown is not None:
        unk |= inside & unknown[vi, ui] & ~mask[vi, ui]
    return occ, unk, (x0, y0)


# ---------------------------------------------------------------------------------------------- shape analysis


def _fill(b):
    b = b.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    if n > 2:
        b = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    inv = (1 - b).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 4)
    border = set(np.unique(np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))))
    for k in range(1, n):
        if k not in border:
            b[lab == k] = 1
    return b.astype(bool)


def _disc(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def symmetry_axis(occ, known, c, angles=None, offsets=None):
    """The line through c + offset * normal at angle a (direction (cos a, sin a), raster px units) whose mirror image of occ overlaps
    occ best over the known cells. -> (score, angle, offset)."""
    if angles is None:
        angles = np.radians(np.arange(0.0, 180.0, 2.0))
    if offsets is None:
        offsets = np.arange(-8, 9, 2.0)
    occ_f = occ.astype(np.float32)
    kn = known.astype(np.float32)
    n = occ.shape[0]
    best = (-1.0, 0.0, 0.0)
    for a in angles:
        d = np.array([math.cos(a), math.sin(a)])
        nrm = np.array([-d[1], d[0]])
        R = np.outer(d, d) - np.outer(nrm, nrm)  # mirror about the line's direction
        for o in offsets:
            p = np.asarray(c, dtype=np.float64) + o * nrm
            M = np.zeros((2, 3), np.float32)
            M[:, :2] = R
            M[:, 2] = p - R @ p
            ref = cv2.warpAffine(occ_f, M, (n, n), flags=cv2.INTER_NEAREST, borderValue=0)
            refk = cv2.warpAffine(kn, M, (n, n), flags=cv2.INTER_NEAREST, borderValue=0)
            w = kn * refk
            inter = float((occ_f * ref * w).sum())
            uni = float((np.maximum(occ_f, ref) * w).sum())
            s = inter / max(uni, 1.0)
            if s > best[0]:
                best = (s, float(a), float(o))
    return best


def analyse(occ, unk, origin, parts=None, res=RES):
    """The garment's frame and parts from its table raster. -> Garment (env frame)."""
    info = {}
    parts = parts or {}
    B = _fill(occ)
    known = ~unk | B
    area = float(B.sum()) * res * res
    info["area_m2"] = round(area, 4)
    if area < 0.02:
        return Garment(False, np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0]), {}, info | {"why": "too small"})
    rows, cols = np.nonzero(B)
    c = np.array([cols.mean(), rows.mean()])  # raster (col = x, row = y) px
    # body: the thick part. The opening's disc is sized from the distance transform: the body's half width is its largest value,
    # a sleeve is much thinner (a disc of ~1/3 of the body's half width fits in the body, not in a sleeve)
    dt = cv2.distanceTransform(B.astype(np.uint8), cv2.DIST_L2, 5)
    r_body = float(dt.max())
    r_open = max(4.0, 0.45 * r_body)
    body = cv2.morphologyEx(B.astype(np.uint8), cv2.MORPH_OPEN, _disc(r_open)).astype(bool)
    body = _fill(body) if body.any() else B
    info["r_open_m"] = round(r_open * res, 3)
    # centre line: mirror symmetry of the whole outline (sleeves included: the body alone is also symmetric across)
    s0, a0, o0 = symmetry_axis(B, known, c)
    s1, a1, o1 = symmetry_axis(B, known, c, angles=np.radians(np.arange(-3.0, 3.01, 0.5)) + a0, offsets=np.arange(o0 - 2, o0 + 2.01, 0.5))
    info["sym_iou"] = round(s1, 3)
    d = np.array([math.cos(a1), math.sin(a1)])
    nrm = np.array([-d[1], d[0]])
    p_line = c + o1 * nrm
    # sleeves: what the opening removed, the biggest piece on each side of the centre line
    rest = (B & ~cv2.dilate(body.astype(np.uint8), _disc(1)).astype(bool)).astype(np.uint8)
    rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, _disc(1))
    n, lab, st, cen = cv2.connectedComponentsWithStats(rest, 8)
    side_best = {}
    for k in range(1, n):
        a_k = st[k, cv2.CC_STAT_AREA]
        if a_k * res * res < 0.002:
            continue
        sgn = 1 if float((cen[k] - p_line) @ nrm) > 0 else -1
        if sgn not in side_best or a_k > side_best[sgn][1]:
            side_best[sgn] = (k, a_k)
    body_pts = np.stack(np.nonzero(body)[::-1], 1).astype(np.float64)  # (col, row)
    sleeves = {}
    for sgn, (k, _) in side_best.items():
        pts = np.stack(np.nonzero(lab == k)[::-1], 1).astype(np.float64)
        # where it joins the body: its cells next to the body
        near = cv2.dilate(body.astype(np.uint8), _disc(2)).astype(bool)[pts[:, 1].astype(int), pts[:, 0].astype(int)]
        join = pts[near].mean(0) if near.sum() >= 3 else pts[np.argmin(np.linalg.norm(pts - c, axis=1))]
        far = np.linalg.norm(pts - join, axis=1)
        tip = pts[far >= far.max() - 0.03 / res].mean(0)  # the cuff: the last 3 cm of the sleeve
        sleeves[sgn] = {"join": join, "cuff": tip, "len": float(far.max()) * res, "area": float(len(pts)) * res * res}
    info["sleeves"] = len(sleeves)
    bc = body_pts.mean(0)
    x0, y0 = origin

    def px(xy):  # env xy -> raster (col, row)
        return np.array([(xy[0] - x0) / res - 0.5, (xy[1] - y0) / res - 0.5])

    # which end of the centre line is the collar: votes (positive: +d is the collar end), each from common sense about tops
    votes = {}
    # (1) the armpits: the outline's concave parts (convex hull minus outline) lie between the sleeves and the body, below the
    # sleeves, i.e. towards the hem
    cnt, _ = cv2.findContours(B.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnt:
        Hm = np.zeros(B.shape, np.uint8)
        cv2.fillConvexPoly(Hm, cv2.convexHull(max(cnt, key=cv2.contourArea)), 1)
        dr, dc = np.nonzero((Hm > 0) & ~B)
        if len(dr) > 20:
            dv = float(((np.stack((dc, dr), 1) - bc) @ d).mean()) * res
            votes["armpit"] = -float(np.clip(dv / 0.02, -1.0, 1.0))
    # (2) the part words SAM 3 found: a collar / neckline is at the collar end, a hem at the other
    for w, sgn, wt in (("collar", 1.0, 2.0), ("neckline", 1.0, 2.0), ("hem", -1.0, 1.0)):
        if w in parts and parts[w][0] >= 0.15:
            dv = float((px(parts[w][1]) - bc) @ d) * res
            if abs(dv) > 0.03:
                votes[w] = sgn * wt * parts[w][0] * float(np.sign(dv))
    # (3) the sleeves join the body in its upper half (weak: long sleeves may lie along the body)
    if sleeves:
        dv = float(np.mean([(sv["join"] - bc) @ d for sv in sleeves.values()])) * res
        votes["join"] = 0.5 * float(np.clip(dv / 0.03, -1.0, 1.0))
    vote = float(sum(votes.values()))
    info["up_votes"] = {k: round(v, 2) for k, v in votes.items()}
    if vote < 0:
        d, nrm = -d, -nrm
    info["up_margin"] = round(abs(vote), 2)

    def env(p):
        return np.array([x0 + (p[0] + 0.5) * res, y0 + (p[1] + 0.5) * res])

    ey = d / np.linalg.norm(d)
    ex = np.array([ey[1], -ey[0]])  # garment x: to the robot's right when the collar is away
    centre_px = p_line + float((bc - p_line) @ d) * d  # on the centre line, at the body's middle height
    centre = env(centre_px)
    # the body in garment coordinates (m)
    bu = (body_pts - centre_px) @ ex * res
    bv = (body_pts - centre_px) @ ey * res
    v_top, v_bot = float(np.percentile(bv, 99.5)), float(np.percentile(bv, 0.5))
    u_l, u_r = float(np.percentile(bu, 0.5)), float(np.percentile(bu, 99.5))
    # the hem edge and its corners from the full outline (the opening rounds the body's corners off)
    full = np.stack(np.nonzero(B)[::-1], 1).astype(np.float64)
    fu = (full - centre_px) @ ex * res
    fv = (full - centre_px) @ ey * res
    band = (fv < v_bot + 0.035) & (fu > u_l - 0.03) & (fu < u_r + 0.03)
    if band.sum() > 10:
        hem_v = float(np.percentile(fv[band], 1.0))
        lo = band & (fv < hem_v + 0.03)
        hem_l = float(np.percentile(fu[lo], 1.0)) if lo.sum() > 3 else u_l
        hem_r = float(np.percentile(fu[lo], 99.0)) if lo.sum() > 3 else u_r
    else:
        hem_v, hem_l, hem_r = v_bot, u_l, u_r
    # the top edge (shoulder line) and its ends
    top = bv > v_top - 0.04
    sh_l = float(np.percentile(bu[top], 2.0)) if top.sum() > 3 else u_l
    sh_r = float(np.percentile(bu[top], 98.0)) if top.sum() > 3 else u_r
    h = v_top - hem_v
    box = {"u_l": u_l, "u_r": u_r, "hem_v": hem_v, "v_top": v_top, "hem_l": hem_l, "hem_r": hem_r, "sh_l": sh_l, "sh_r": sh_r, "h": h}
    kp = {}

    def put(name, u, v):
        kp[name] = centre + u * ex + v * ey

    put("left_hem", hem_l, hem_v)
    put("right_hem", hem_r, hem_v)
    put("left_shoulder", sh_l, v_top)
    put("right_shoulder", sh_r, v_top)
    # the chest: the upper part of the body, a quarter of its width either side of the centre line
    put("left_chest", 0.5 * u_l, hem_v + 0.65 * h)
    put("right_chest", 0.5 * u_r, hem_v + 0.65 * h)
    for sgn, sv in sleeves.items():
        cu = float((sv["cuff"] - centre_px) @ ex) * res  # which side: by the cuff's garment u
        name = "left" if cu < 0 else "right"
        kp[f"{name}_sleeve"] = env(sv["cuff"])
        kp[f"{name}_sleeve_join"] = env(sv["join"])
    info.update(body_w=round(u_r - u_l, 3), body_h=round(h, 3), hem_v=round(hem_v, 3), v_top=round(v_top, 3))
    ok = "left_sleeve" in kp and "right_sleeve" in kp and info["sym_iou"] > 0.5
    return Garment(ok, centre, ex, ey, kp, info, box)


def find_garment(cam, rgb, prompts, exclude=None):
    """Head image -> (Garment, mask). The job a script runs on the GPU pool."""
    m, s, text, parts = garment_mask(cam, rgb, tuple(dict.fromkeys(tuple(prompts) + GENERIC)), exclude)
    if m is None:
        return Garment(False, np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0]), {}, {"why": "no mask"}), None
    occ, unk, origin = table_raster(cam, m, exclude)
    g = analyse(occ, unk, origin, parts={w: (v[0], v[1]) for w, v in parts.items()})
    g.info.update(mask_score=round(s, 3), prompt=text, mask_px=int(m.sum()), parts={w: round(v[0], 2) for w, v in parts.items()})
    return g, m
