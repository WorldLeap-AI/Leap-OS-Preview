"""Seeing a board game on the table, from the head camera plus one top-down wrist look: the board (its top surface, its 3 x 3 cells),
which cells hold a piece, our own pieces still on the table, and whether the other player is still moving.

Everything comes from RGB images, joints and the calibration (head camera, wrist camera = FK x hand-eye, table height):
- board: SAM 3 mask in the head image and in one top-down wrist image; the height of its top surface by a plane sweep of the two images
  (where they agree, its printed grid lines up); its outline on that plane, a square; the cells are the 3 x 3 split of it (a tic-tac-toe
  grid divides the board into nine equal cells: category knowledge, no model of this board).
- cells: a cell holds a piece when its disc in the head image (projected at the measured board top) has changed from how it looked on
  the empty board at the start; it is 'clean' when it still looks the same.
- our pieces: SAM 3 masks of the pieces in the head image, on the table on the robot's side of the board (each player's pieces lie in
  front of them); centre and width from the footprint of the (hole-filled) mask, a prism as tall as the pieces' measured height.
- the pieces' height: one top-down wrist look over our pieces at the start; the height of their top faces by the same plane sweep of
  the head image and the wrist image as the board's (where the two images of a piece's top face agree).
- the other player: per-step change of the head image (motion), with the robot's own arms masked out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .. import calib, planar as PL, seg as SG
from ..cameras import robot_mask, topview

TZ = calib.TABLE_Z
BOARD_PROMPTS = ("tic-tac-toe board", "game board", "board")
# our pieces are tic-tac-toe "O"s: the instruction's game and generic English words for that piece, no words for how these ones look
# (colour, material); which of them finds the pieces is decided by the SAM 3 scores on the image (all are run, the best masks kept).
# Held-out head images: "ring" 0.94, "circle piece" 0.88, "game piece" 0.31 (and the whole board), "O piece" nothing.
PIECE_PROMPTS = ("ring", "circle piece", "O piece", "game piece")
# The pieces' height is measured at run time (piece_height_job) and handed to the footprint tests below as `ph` (1 cm off would move a
# centre ~2 mm at the head's 65 deg view). Before it is measured, or if no look could measure it, ph is None: the footprint of
# something flat (height 0, the plain projection).
PH_RANGE = (0.0, 0.04)  # [src:hand-set] heights swept for a piece's top face (m above its support): a flat game piece, up to 4 cm
PH_STEP = 0.0005  # [src:hand-set] sweep step of the piece height (m)
PH_MIN_NCC = 0.3  # [src:hand-set] a piece's sweep counts only if its best agreement of the two images reaches this correlation


@dataclass
class Board:
    centre: np.ndarray  # (2,)
    yaw: float  # of the board axis nearest the env x axis
    side: float
    top: float  # z of the playing surface
    cells: np.ndarray  # (9, 2): index 3 * row + col, row 0 nearest the robot, col 0 on its left
    info: dict = field(default_factory=dict)

    @property
    def pitch(self):
        return self.side / 3.0

    def to_local(self, xy):
        d = np.asarray(xy, dtype=np.float64) - self.centre
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)


def board_from_points(P, top, info=None):
    """A square outline (footprint points (N, 2)) -> Board with its 3 x 3 cells."""
    (cx, cy), (w, l), ang = cv2.minAreaRect(P.astype(np.float32))
    side = 0.5 * (w + l)
    yaw = math.radians(ang)
    yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4  # the axis nearest +x
    ex = np.array([math.cos(yaw), math.sin(yaw)])
    ey = np.array([-math.sin(yaw), math.cos(yaw)])
    c = np.array([cx, cy])
    cells = np.array([c + (col - 1) * side / 3.0 * ex + (row - 1) * side / 3.0 * ey for row in range(3) for col in range(3)])
    inf = dict(info or {})
    inf.update(w=round(float(w), 4), l=round(float(l), 4))
    return Board(c, yaw, side, top, cells, inf)


def _best_mask(cam, rgb, res, prompts, exclude, near_xy=None, z=TZ + 0.01, min_area=400, max_d=0.12):
    best = None
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if exclude is not None:
                m = m & ~exclude
            a = int(m.sum())
            if a < min_area:
                continue
            P = cam.mask_points_on_plane(m, z)
            P = P[np.isfinite(P).all(1)]
            if len(P) < 50:
                continue
            c = np.median(P, 0)[:2]
            d = 0.0 if near_xy is None else float(np.linalg.norm(c - near_xy))
            if d > max_d:
                continue
            border = bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())
            val = float(s) - 2.0 * d - (0.3 if border else 0.0)
            if best is None or val > best[0]:
                best = (val, m, float(s), text, c, border)
    return best


def head_board_job(cam, rgb, exclude):
    """First glance: the board's mask in the head image and a coarse centre (mask cast 1 cm above the table). -> dict or None."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(BOARD_PROMPTS), 0.1, 200)
    b = _best_mask(cam, rgb, res, BOARD_PROMPTS, exclude, min_area=2000)
    if b is None:
        return None
    _, m, s, text, c, border = b
    m = SG.refine_mask(m, keep_largest=True)
    P = cam.mask_points_on_plane(m, TZ + 0.01)
    P = P[np.isfinite(P).all(1)]
    coarse = board_from_points(P[:, :2], TZ + 0.01, {"src": "head"})
    return {"mask": m, "sam": round(s, 3), "prompt": text, "coarse": coarse}


def _gray(img):
    return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32)


def surface_height(head, hrgb, wcam, wrgb, region_xy, centre, h_range=(0.0, 0.05), step=0.001, span=0.30, res=0.001):
    """Height of a flat textured top surface seen by two cameras (plane sweep): both images are laid on the horizontal plane
    z = table + h for each h, and the h where the two agree best (normalised cross-correlation of the brightness inside the surface's
    region) is the surface's height; parabolic refinement around the best. region_xy: a function (h) -> bool raster of the surface.
    -> (h, score, scores)."""
    scores = []
    hs = np.arange(h_range[0], h_range[1] + 1e-9, step)
    for h in hs:
        z = TZ + h
        A, va = topview(hrgb, head, centre, 0.0, z, (span, span), res)
        B, vb = topview(wrgb, wcam, centre, 0.0, z, (span, span), res)
        m = region_xy(h) & va & vb
        if m.sum() < 500:
            scores.append(-1.0)
            continue
        a, b = _gray(A)[m], _gray(B)[m]
        a, b = a - a.mean(), b - b.mean()
        scores.append(float((a * b).sum() / max(1e-6, math.sqrt(float((a * a).sum()) * float((b * b).sum())))))
    k = int(np.argmax(scores))
    h = float(hs[k])
    if 0 < k < len(hs) - 1:
        y0, y1, y2 = scores[k - 1], scores[k], scores[k + 1]
        den = y0 - 2 * y1 + y2
        if den < -1e-9:
            h += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) * step
    return h, float(scores[k]), scores


def measure_board_job(wcam, wrgb, wself, head, hrgb, near_xy):
    """Board from the head image + one top-down wrist image: the board's mask in the wrist image (SAM 3), the height of its top surface
    by plane sweep (its printed grid is texture on that surface), then its outline cast on that plane (from straight above the
    outline is the top face's), a square split 3 x 3 into the cells."""
    seg = SG.segmenter()
    res = seg.many(wrgb, list(BOARD_PROMPTS), 0.1, 400)
    b = _best_mask(wcam, wrgb, res, BOARD_PROMPTS, wself, near_xy=np.asarray(near_xy), z=TZ + 0.015, min_area=5000)
    if b is None:
        return None
    _, wm, s, text, c, border = b
    wm = SG.refine_mask(wm, keep_largest=True)
    span, rr = 0.30, 0.001

    def region(h):
        R = PL.plane_raster(wcam, wm, TZ + h, c, span, rr, wself)
        return cv2.erode(R.img.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)

    h, score, scores = surface_height(head, hrgb, wcam, wrgb, region, c, span=span, res=rr)
    P = wcam.mask_points_on_plane(wm & ~wself if wself is not None else wm, TZ + h)
    P = P[np.isfinite(P).all(1)][:, :2]
    if len(P) < 500:
        return None
    bd = board_from_points(P, TZ + h, {"src": "head+top", "sam": round(s, 3), "border": border, "ncc": round(score, 3),
                                       "ncc_curve": [round(x, 2) for x in scores[::5]]})
    return {"board": bd, "wmask": wm}


def cell_masks(cam, board: Board, frac=0.30, lift=0.004, shape=calib.IMAGE_SHAPE):
    """Each cell's disc (radius frac x pitch, just above the board top) as a head-image mask (9, H, W)."""
    out = np.zeros((9,) + tuple(shape), bool)
    ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    r = frac * board.pitch
    for k, c in enumerate(board.cells):
        P = np.stack((c[0] + r * np.cos(ang), c[1] + r * np.sin(ang), np.full_like(ang, board.top + lift)), -1)
        u, v, d = cam.project(P)
        if (d > 0.01).all():
            m = np.zeros(shape, np.uint8)
            cv2.fillConvexPoly(m, np.round(np.stack((u, v), 1)).astype(np.int32), 1)
            out[k] = m.astype(bool)
    return out


def grad_of(rgb):
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy)


def cell_change(rgb, ref, masks, exclude=None, ref_grad=None):
    """Per cell: how much more texture (mean brightness gradient) its disc has now than in the reference image of the empty board.
    An empty cell is a flat patch whatever the lighting; a piece brings edges and highlights even where it looks as dark as the
    board (held-out dumps, 576 cell samples: occupied >= 4.1, empty <= 0.45; the plain colour difference to the reference drifts
    by 12+ grey levels over a game and could not tell them apart). Pixels under `exclude` (the robot's own arms) are not counted;
    a cell mostly hidden by them reads NaN."""
    G = grad_of(rgb)
    G0 = grad_of(ref) if ref_grad is None else ref_grad
    out = np.full(len(masks), np.nan)
    for k, m in enumerate(masks):
        mm = m & ~exclude if exclude is not None else m
        n = int(mm.sum())
        if n >= max(20, 0.5 * m.sum()):
            out[k] = float(G[mm].mean() - G0[m].mean())
    return out


def _fill(m):
    """The mask with its holes filled (a ring -> its disc)."""
    m8 = m.astype(np.uint8)
    cs, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m8)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool)


@dataclass
class Piece:
    xy: np.ndarray
    width: float
    score: float
    area_px: int
    mask: np.ndarray | None = None


def _ph(ph):
    """The footprint test height: the measured piece height, or 0 (something flat) while there is none."""
    return 0.0 if ph is None else float(ph)


def pieces_job(cam, rgb, exclude, board: Board, min_gap=0.01, max_dist=0.45, ph=None):
    """Our pieces still on the table: SAM 3 masks for the piece prompts, off the board and on the robot's side of it.
    ph: the pieces' measured height (None: not measured yet). -> [Piece] (unordered)."""
    PIECE_H = _ph(ph)
    seg = SG.segmenter()
    res = seg.many(rgb, list(PIECE_PROMPTS), 0.1, 40)
    cands = []
    for text in PIECE_PROMPTS:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            # the robot's own arms: a mask mostly on them is not a piece; a piece's mask is not cut by them (the grown arm mask
            # reaches over a piece next to a hand and would shift its centre)
            if exclude is not None and (m & exclude).sum() > 0.5 * m.sum():
                continue
            if not (60 <= m.sum() <= 20000):
                continue
            cands.append((float(s), m, text))
    cands = SG.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.5)
    out = []
    for s, m, text in cands:
        mf = _fill(m)
        P = cam.mask_points_on_plane(mf, TZ + 0.5 * PIECE_H)
        P = P[np.isfinite(P).all(1)]
        if len(P) < 20:
            continue
        c0 = np.median(P, 0)[:2]
        loc = board.to_local(c0)
        if loc[1] > -0.5 * board.side - min_gap or abs(loc[0]) > max_dist:  # on the board, or not on our side of it
            continue
        F = PL.footprint([(cam, mf, None)], PIECE_H, c0, span=0.12, res=0.0005)
        if F.img.sum() < 200:
            continue
        Q = F.points()
        c = Q.mean(0)
        (_, _), (w, l), _ = cv2.minAreaRect(Q.astype(np.float32))
        width = float(min(w, l))
        if not (0.015 <= width <= 0.08):
            continue
        out.append(Piece(c, width, s, int(m.sum()), mf))
    return out


def pieces_on_board_job(cam, rgb, board: Board, cells, ph=None, recover=False, crosses=False):
    """Where our pieces on the board are: SAM 3 masks for the piece prompts near each of the given cells, centre and width from the
    footprint on the board's top surface (ph: the pieces' measured height, None: not measured).
    -> {cell: (xy, offset from the cell centre (m), width (m))}."""
    PIECE_H = _ph(ph)
    seg = SG.segmenter()
    prompts = ("X-shaped game piece", "cross piece") if crosses else ("ring", "circle piece", "O piece")
    res = seg.many(rgb, list(prompts), 0.1, 40)
    cands = []
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if 60 <= m.sum() <= 20000:
                cands.append((float(s), m, text))
    cands = SG.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.5)
    found = []
    for s, m, text in cands:
        mf = _fill(m)
        P = cam.mask_points_on_plane(mf, board.top + 0.5 * PIECE_H)
        P = P[np.isfinite(P).all(1)]
        if len(P) < 20:
            continue
        c0 = np.median(P, 0)[:2]
        F = PL.footprint([(cam, mf, None)], PIECE_H, c0, span=0.12, res=0.0005, table_z=board.top)
        if F.img.sum() < 200:
            continue
        Q = F.points()
        (_, _), (w, l), _ = cv2.minAreaRect(Q.astype(np.float32))
        if not (0.015 <= min(w, l) <= 0.08):  # not a piece (a whole-board mask, a speck)
            continue
        found.append((Q.mean(0), float(min(w, l))))
    # First associate centred pieces, then seek a displaced ring near its intended cell.
    radius = board.pitch if recover else 0.5 * board.pitch  # [src:common-sense] at most one neighbouring cell on recovery
    edges = sorted((float(np.linalg.norm(xy - board.cells[c])), c, k)
                   for k, (xy, _) in enumerate(found) for c in cells)
    out, used = {}, set()
    for distance, cell, k in edges:
        if distance >= radius:
            break
        if cell not in out and k not in used:
            out[cell] = (found[k][0], distance, found[k][1])
            used.add(k)
    return out


def piece_height_job(head, hrgb, wcam, wrgb, wself, pieces, span=0.08, res=0.0005):
    """Height of our pieces' top faces above the table, from the head image and one top-down wrist image over them: for each piece seen
    in both, its wrist mask (SAM 3) is the region where the two images, both laid on the plane z = table + h, are compared (normalised
    cross-correlation, plane sweep as for the board's top; from straight above the mask is the top face). The median over the pieces
    whose sweep peaks clearly. pieces: the head image's Pieces (on the table). -> dict(h (m, or None), per-piece details)."""
    seg = SG.segmenter()
    res_w = seg.many(wrgb, list(PIECE_PROMPTS), 0.1, 40)
    cands = []
    for text in PIECE_PROMPTS:
        sc, ms = res_w[text]
        for s, m in zip(sc, ms):
            if wself is not None and (m & wself).sum() > 0.2 * m.sum():  # [src:hand-set] mostly on the own fingers: not a piece
                continue
            if m.sum() < 200:  # [src:hand-set] a speck (px)
                continue
            cands.append((float(s), m, text))
    cands = SG.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.5)
    out, hs = [], []
    used = set()
    for p in pieces:
        best = None
        for j, (s, m, text) in enumerate(cands):
            if j in used:
                continue
            P = wcam.mask_points_on_plane(_fill(m), TZ + 0.01)
            P = P[np.isfinite(P).all(1)]
            if len(P) < 50:
                continue
            d = float(np.linalg.norm(np.median(P, 0)[:2] - p.xy))
            if d < 0.5 * p.width and (best is None or d < best[0]):  # [src:measured] within half the piece's measured width
                best = (d, j, m, s)
        if best is None:
            out.append({"xy": [round(float(x), 4) for x in p.xy], "wrist": None})
            continue
        d, j, m, s = best
        used.add(j)
        c = np.asarray(p.xy, dtype=np.float64)

        def region(h, m=m):
            R = PL.plane_raster(wcam, m, TZ + h, c, span, res, wself)
            return R.img & R.valid

        h, score, scores = surface_height(head, hrgb, wcam, wrgb, region, c, h_range=PH_RANGE, step=PH_STEP, span=span, res=res)
        ok = score >= PH_MIN_NCC and PH_RANGE[0] < h < PH_RANGE[1]
        out.append({"xy": [round(float(x), 4) for x in p.xy], "h": round(h, 4), "ncc": round(score, 3), "ok": bool(ok), "sam": round(s, 2),
                    "curve": [round(x, 2) for x in scores[::4]]})
        if ok:
            hs.append(h)
    return {"h": float(np.median(hs)) if hs else None, "n": len(hs), "pieces": out}


def small_gray(rgb, k=4):
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (g.shape[1] // k, g.shape[0] // k), interpolation=cv2.INTER_AREA).astype(np.int16)


def small_mask(m, k=4):
    return cv2.resize(m.astype(np.uint8), (m.shape[1] // k, m.shape[0] // k), interpolation=cv2.INTER_NEAREST).astype(bool)


def motion(g0, g1, keep, thr=10):
    """Share of the kept pixels whose (downsampled) brightness changed by more than thr between two frames."""
    d = np.abs(g1 - g0) > thr
    n = int(keep.sum())
    return float((d & keep).sum()) / max(1, n)


def own_arms(head, arms, q):
    return robot_mask(head, arms, q, grow=1.8)
