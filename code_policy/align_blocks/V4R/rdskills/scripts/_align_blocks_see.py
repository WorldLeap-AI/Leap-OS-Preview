"""Perception for sweeping square blocks into a row with a straight-edged tool (helper of scripts/align_blocks.py; mesh-free).

Only the head RGB image, the camera calibration, the table height and SAM 3 are used. Nothing about the objects is known in advance:
  * the tool: SAM 3 masks for the instruction's tool word and generic straight-edge words; the one that is long and thin on the table is
    the tool. Its direction comes from the mask on any horizontal plane (a central projection onto parallel planes keeps directions);
    its back bottom edge (the side facing the robot, where the hands push) is where the mask's near boundary meets the table: the head
    camera looks down at it from behind, so the lowest mask pixels across the tool are on the table. The front bottom edge likewise
    (far boundary), which gives the tool's width at the table.
  * a block: SAM 3 mask; its top face is the brighter part of the mask (an upward face under ceiling light: common-sense prior, checked
    by the fit); the top face is cast onto the plane of the block's top and the block's height comes from the silhouette of an upright
    box (common-sense prior: blocks are upright boxes) whose top is that face: the box is lowered onto the table and its outline must
    match the whole mask. -> centre, yaw (mod 90 deg), side lengths, height. No size is assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .. import calib

TZ = calib.TABLE_Z

# a straight-edged tool may be named many ways; SAM 3 knows some names better than others (held-out head images: "set square" 0.10-0.13,
# "ruler" 0.77-0.89, "stick" 0.06-0.70 on the same long tool). The mask's shape decides which candidate is the tool.
STRAIGHTEDGE_WORDS = ("ruler", "stick")


def tool_prompts(phrase):
    p = " ".join(str(phrase).split())
    return [p] + [w for w in STRAIGHTEDGE_WORDS if w != p.lower()]


def block_prompts(phrase):
    """Prompts for the blocks: the instruction's noun in the singular first (SAM 3 gives one mask per instance; the plural also returns
    masks of two blocks together), the phrase itself, and 'cube'."""
    p = " ".join(str(phrase).split())
    words = p.split()
    sing = " ".join(words[:-1] + [words[-1][:-1]]) if words and words[-1].lower().endswith("s") and len(words[-1]) > 3 else p
    out = [sing, p, "cube"]
    return list(dict.fromkeys(w for w in out if w))


@dataclass
class Edge:
    """A straight-edged tool lying on the table. u: unit vector along it (x component >= 0); n: unit normal pointing away from the robot.
    The back bottom edge is the line {p: p . n = back}; the front bottom edge {p . n = back + width}. lo..hi: its visible extent along u
    (p . u). centre: the point of the back edge line at the middle of the extent."""

    u: np.ndarray
    n: np.ndarray
    back: float
    width: float
    lo: float
    hi: float
    score: float = 0.0
    prompt: str = ""
    info: dict = field(default_factory=dict)

    @property
    def yaw(self):
        return math.atan2(self.u[1], self.u[0])

    @property
    def centre(self):
        m = 0.5 * (self.lo + self.hi)
        return m * self.u + self.back * self.n

    @property
    def length(self):
        return self.hi - self.lo


@dataclass
class Block:
    c: np.ndarray  # centre (x, y)
    yaw: float  # heading of one side (rad, any of the four)
    sx: float  # side along yaw
    sy: float  # side across
    h: float  # height above the table
    fit: float  # IoU of the box outline with the mask
    score: float = 0.0
    mask: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def side(self):
        return 0.5 * (self.sx + self.sy)


def frame_of(yaw):
    u = np.array([math.cos(yaw), math.sin(yaw)])
    n = np.array([-u[1], u[0]])
    return u, n


def _pca_dir(P):
    Q = P - P.mean(0)
    w, V = np.linalg.eigh(Q.T @ Q)
    u = V[:, -1]
    return u / np.linalg.norm(u), float(math.sqrt(max(w[-1], 0) / len(P))), float(math.sqrt(max(w[0], 0) / len(P)))


def edge_from_mask(cam, mask, robot=None, bin_w=0.03, q=4.0):
    """The tool's bottom edges from its head-camera mask. robot: pixels of the robot's own body (their neighbours are cut, not seen).
    -> Edge or None (not long and thin)."""
    vs, us = np.nonzero(mask)
    if len(us) < 200:
        return None
    P = cam.to_plane(us + 0.5, vs + 0.5, TZ)[:, :2]
    ok = np.isfinite(P).all(1)
    P, us, vs = P[ok], us[ok], vs[ok]
    u, s1, s2 = _pca_dir(P)
    if u[0] < 0:
        u = -u
    n = np.array([-u[1], u[0]])
    if n[1] < 0:  # away from the robot (the robot stands at -y)
        n = -n
    a, o = P @ u, P @ n
    length = float(np.percentile(a, 99.5) - np.percentile(a, 0.5))
    if length < 0.15 or s1 < 6 * s2:
        return None
    near_robot = None
    if robot is not None and robot.any():
        grown = cv2.dilate(robot.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        near_robot = grown[vs, us]
    # per bin along the tool: the nearest (back) and farthest (front) table points; bins touching the robot's pixels are cut there
    edges = np.arange(np.percentile(a, 0.5), np.percentile(a, 99.5) + 1e-9, bin_w)
    rows = []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        sel = (a >= a0) & (a < a1)
        if sel.sum() < 30:
            continue
        if near_robot is not None and near_robot[sel].any():
            continue
        rows.append((0.5 * (a0 + a1), np.percentile(o[sel], q), np.percentile(o[sel], 100 - q), int(sel.sum())))
    if len(rows) < 3:
        return None
    R = np.array(rows)
    # back edge: a line o = b0 + b1 a (robust): refines the direction too (the near boundary is on the table)
    A = np.stack((np.ones(len(R)), R[:, 0]), 1)
    keep = np.ones(len(R), bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], R[keep, 1], rcond=None)
        res = R[:, 1] - A @ coef
        mad = np.median(np.abs(res[keep])) + 5e-4
        keep = np.abs(res) < 3 * mad
    b0, b1 = coef
    th = math.atan(b1)
    yaw = math.atan2(u[1], u[0]) + th
    u2 = np.array([math.cos(yaw), math.sin(yaw)])
    n2 = np.array([-u2[1], u2[0]])
    if n2[1] < 0:
        n2 = -n2
    a2, o2 = P @ u2, P @ n2
    back = float(np.median([np.percentile(o2[(a2 >= r[0] - bin_w / 2) & (a2 < r[0] + bin_w / 2)], q) for r in R[keep]]))
    front = float(np.median([np.percentile(o2[(a2 >= r[0] - bin_w / 2) & (a2 < r[0] + bin_w / 2)], 100 - q) for r in R[keep]]))
    lo, hi = float(np.percentile(a2, 0.5)), float(np.percentile(a2, 99.5))
    info = {"bins": int(keep.sum()), "of": len(R), "len": round(hi - lo, 3), "w": round(front - back, 4), "turn_deg": round(math.degrees(th), 2)}
    return Edge(u2, n2, back, front - back, lo, hi, info=info)


def find_edge(cam, cands, robot=None, min_score=0.2):
    """The straight-edged tool among SAM candidates [(score, mask, prompt)] (any prompt): the long thin one with the best score.
    -> Edge or None."""
    best = None
    for s, m, text in cands:
        if s < min_score:
            continue
        e = edge_from_mask(cam, m, robot)
        if e is None:
            continue
        val = s + min(e.length, 0.5)
        if best is None or val > best[0]:
            e.score, e.prompt = float(s), text
            e.info["area"] = int(m.sum())
            best = (val, e, m)
    return (best[1], best[2]) if best else (None, None)


# ---------------------------------------------------------------------------------------------------------------- blocks


TOP_MODE = "L"  # "Lc" (lightness minus half the chroma) was worse on held-out frames: 4.0 vs 3.3 mm, 1.8 vs 0.9 deg


def _top_face(rgb, mask, mode=None):
    """The upward face of a block in its mask: it gets the most light from above, so it is the brightest part: Otsu on lightness inside
    the mask, largest connected component."""
    mode = mode or TOP_MODE
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    if mode == "Lc":
        L = L - 0.5 * np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    L = np.clip(L - (L[mask].min() if mask.any() else 0.0), 0, 255)
    vals = L[mask]
    if len(vals) < 20:
        return None
    thr, _ = cv2.threshold(np.clip(vals, 0, 255).reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = mask & (L > thr)
    n, lab_img, st, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    top = lab_img == k
    if top.sum() < 0.12 * mask.sum() or top.sum() < 12:
        return None
    return top


def _rect_poly(c, yaw, sx, sy):
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    return np.array([c + 0.5 * (i * sx * u + j * sy * v) for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def _fill(cam, P3, roi, hull=True):
    u, v, d = cam.project(P3)
    if (d <= 0).any():
        return None
    pts = np.stack((u - roi[2], v - roi[0]), 1).astype(np.float32)
    if hull:
        pts = cv2.convexHull(pts)[:, 0]
    out = np.zeros((roi[1] - roi[0], roi[3] - roi[2]), np.uint8)
    cv2.fillConvexPoly(out, np.round(pts * 4).astype(np.int32), 1, lineType=cv2.LINE_8, shift=2)
    return out.astype(bool)


def _iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def _box_score(cam, x, M, T, roi, w_top, K=None):
    """x = (cx, cy, yaw, sx, sy, h): IoU of the upright box's outline with the mask + w_top x IoU of its top face with the bright part
    (only over the pixels K where the block could be seen: not behind something nearer)."""
    cx, cy, yaw, sx, sy, h = x
    if sx < 0.005 or sy < 0.005 or h < 0.004:
        return -1.0
    q = _rect_poly(np.array([cx, cy]), yaw, sx, sy)
    top3 = np.c_[q, np.full(4, TZ + h)]
    out = _fill(cam, np.concatenate((top3, np.c_[q, np.full(4, TZ)])), roi)
    if out is None:
        return -1.0
    if K is not None:
        out = out & K
    s = _iou(out, M)
    if T is not None and w_top > 0:
        ot = _fill(cam, top3, roi, hull=False)
        s += w_top * _iou(ot if K is None else ot & K, T)
    return s


def block_from_mask(cam, rgb, mask, h_range=(0.004, 0.15), h_step=0.002, w_top=0.5, unknown=None, h_fixed=None, fit_yaw=False):
    """A block's pose and size from its head-camera mask (see the module docstring): the top face cast at a range of heights gives a
    first box (best outline match), then a pattern search over (centre, yaw, sides, height) fits the box outline to the mask and its top
    face to the bright part together. unknown: pixels of things nearer the camera (the block may be hidden there); h_fixed: a height
    measured before (e.g. when the block's bottom is hidden). h_range: [src:common-sense] the heights of blocks pushed along a table, a
    few mm to 15 cm (the fit picks the height; this is only where it looks). -> Block or None."""
    top = _top_face(rgb, mask)
    vs, us = np.nonzero(mask)
    pad = 6
    roi = (max(0, vs.min() - pad), min(mask.shape[0], vs.max() + pad + 1), max(0, us.min() - pad), min(mask.shape[1], us.max() + pad + 1))
    M = mask[roi[0] : roi[1], roi[2] : roi[3]]
    T = top[roi[0] : roi[1], roi[2] : roi[3]] if top is not None else None
    K = None if unknown is None else ~unknown[roi[0] : roi[1], roi[2] : roi[3]]
    src = top if top is not None else mask
    tv, tu = np.nonzero(src)
    best = None
    hs = [h_fixed] if h_fixed is not None else np.arange(h_range[0], h_range[1] + 1e-9, h_step)
    for h in hs:
        P = cam.to_plane(tu + 0.5, tv + 0.5, TZ + h)[:, :2]
        P = P[np.isfinite(P).all(1)]
        if len(P) < 8:
            continue
        (cx, cy), (w, l), ang = cv2.minAreaRect(P.astype(np.float32))
        x = np.array([cx, cy, math.radians(ang), w, l, h])
        sc = _box_score(cam, x, M, T, roi, w_top, K)
        if best is None or sc > best[0]:
            best = (sc, x)
    if best is None:
        return None
    sc, x = best
    # the top face's outline gives the heading at any height (a central projection onto parallel planes keeps angles); the blurred
    # outline of the whole block moved it by 3-4 deg when it was refined too (held-out frames)
    steps = np.array([0.002, 0.002, math.radians(1.0) if fit_yaw else 0.0, 0.002, 0.002, 0.0 if h_fixed is not None else 0.002])
    for _ in range(60):
        improved = False
        for k in range(6):
            if steps[k] == 0:
                continue
            for sgn in (1.0, -1.0):
                y = x.copy()
                y[k] += sgn * steps[k]
                s2 = _box_score(cam, y, M, T, roi, w_top, K)
                if s2 > sc + 1e-6:
                    sc, x, improved = s2, y, True
        if not improved:
            steps *= 0.5
            if steps[0] < 2.5e-4:
                break
    cx, cy, yaw, sx, sy, h = x
    iou = _box_score(cam, x, M, None, roi, 0.0, K)
    return Block(np.array([cx, cy]), float(yaw), float(sx), float(sy), float(h), iou,
                 info={"top": top is not None, "top_px": int(src.sum()), "px": int(mask.sum()), "score": round(float(sc), 3)})


def wrap_quarter(a):
    """Angle modulo 90 deg into [-45, 45) deg (a square looks the same every quarter turn)."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def find_blocks(cam, rgb, cands, n_want, tool_mask=None, max_side=0.12, min_score=0.3, unknown=None, h_fixed=None):
    """Blocks among SAM candidates [(score, mask, prompt)] best first: not the tool, a box no larger than max_side, de-duplicated.
    A block whose fitted height is far from the others' (its bright part took in a lit side face: the box then comes out flat and
    wide, held-out frames 7 of 153) is fitted again at the others' median height. -> [Block] (at most n_want, best first)."""
    out = []
    for s, m, text in cands:
        if s < min_score:
            continue
        if tool_mask is not None and (m & tool_mask).sum() > 0.3 * m.sum():
            continue
        if any((m & b.mask).sum() > 0.3 * min(m.sum(), b.mask.sum()) for b in out):
            continue
        b = block_from_mask(cam, rgb, m, unknown=unknown, h_fixed=h_fixed)
        if b is None or max(b.sx, b.sy) > max_side or b.fit < 0.5:
            continue
        b.score, b.mask = float(s), m
        b.info["prompt"] = text
        out.append(b)
        if len(out) >= n_want:
            break
    if h_fixed is None and len(out) >= 3:
        for k, b in enumerate(out):
            others = [o.h for j, o in enumerate(out) if j != k]
            hm = float(np.median(others))
            if abs(b.h - hm) > max(0.006, 0.25 * hm) and max(others) - min(others) < max(0.006, 0.25 * hm):
                b2 = block_from_mask(cam, rgb, b.mask, unknown=unknown, h_fixed=hm)
                if b2 is not None:
                    b2.score, b2.mask = b.score, b.mask
                    b2.info.update(prompt=b.info.get("prompt"), refit_h=round(b.h, 4))
                    out[k] = b2
    return out
