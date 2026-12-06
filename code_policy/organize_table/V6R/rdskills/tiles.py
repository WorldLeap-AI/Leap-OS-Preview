"""What the cameras say about a game of tiles on the table: when the other player has finished a move and what it changed, the row of
standing tiles, the fallen tile and its size, which tiles of the row show the same face, the wall's top tile.

Pure functions on images and calibrated cameras (rdskills.cameras.Cam, wrist cameras from FK x hand-eye). Nothing here knows a layout,
an asset or a task configuration; every size and position comes from the images.
Category knowledge (what anyone who has seen such tiles knows; the colours themselves are read off the images): a tile is a box, one big
side printed (a light face with coloured symbols), its back half one plain colour; tiles of one kind have the same face. Sizes:
- the back colour is learned from the first head frame (the opponent's tile that later fell showed its back to the robot);
- the fallen tile (it tipped towards the robot about the bottom edge it stood on, which the first head frame shows) gives the tile's
  height H (that edge to its near end on the table), thickness T (its far edge's ray against the plane it stood on) and width W;
- the row of standing tiles: its front line (faces' bottom edge on the table), its ends, its pitch, a strip of its faces at 1 px/mm;
- the wall's top tile: the plane where the bright back-coloured top faces have the measured tile size.

  Watch(keep=mask).feed(t, rgb) -> done  the other player's move is over: something changed a lot (its arm came in), the head image has
                                         been still for 6 steps since, and at most 40% of the most cells that ever differed from the
                                         first frame still do (or it has been still for 25 steps). Call feed every step, arms held still.
  change_regions, change_mask, changed_colour, dominant_hue_bin   what changed between two head frames (the robot left out), and the colour
                                         that was inside a region and is gone (the table's own colour excluded: where the other gripper
                                         stops on the spot the thing stood, the table would count as 'the colour that went')
  discard_from_change, tile_dims, discard_face   the tile that was knocked over, its size (W, H, T), its printed face at 1 px/mm
  rectify, top_plane, row_strip          any planar rectangle -> a 1 px/mm image and its valid mask; a square of a horizontal plane; a
                                         vertical plane stitched from several wrist frames
  symbols, row_columns, row_pitch, gaps, match, find_peaks   the faces of a row: columns that show a face, the spacing, the seams, and
                                         the tiles whose face looks like a given one (NCC of the symbol images, both ways up, 3 scales)
  head_row, back_blobs, find_wall, wall_top   the standing row, the back-coloured groups and the wall's top tile
  hsv, light_mask, colour_model, colour_model_px, colour_mask, dark_border_mask, small_grey   colour tools

Next to it in the library: watch.py (Watcher: things that were TAKEN away, and in which order). This Watch is the other half, things
that were knocked over or moved. The hand motions for these tiles are in tiles_moves.py.

Merged 2026-11-11 from acct2-make_kong's `_make_kong_see.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: in-process runs on new layouts, s100-s103: in more than 70 stable layouts the end of the
other player's move was called at step 64-83 and the fallen tile was found every time; the tiles of the same kind were matched right
in every stable layout from the third run on; the final version scored 20/20 on s102 0-9 and s103 0-9. Offline (s110 0-5): the fallen
tile's x within 5 mm, the line it stood on within 0.3 mm; the three matching tiles 6/6, peak 0.83-0.97.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import calib

TZ = calib.TABLE_Z
PX = 1000.0  # rectified pixels per metre (1 px/mm)
LIGHT_S, LIGHT_V = 70, 95  # a printed face: unsaturated and not dark (0-255 HSV; faces seen obliquely at the row's ends are V 110-130, the wooden table S 150+)


# ---------------------------------------------------------------------- colours
def hsv(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)


def light_mask(rgb):
    h = hsv(rgb)
    return (h[..., 1] <= LIGHT_S) & (h[..., 2] >= LIGHT_V)


def colour_model(rgb, mask, s_min=80, v_min=50):
    """Median (h, s, v) of the saturated pixels inside mask, or None (fewer than 30 such pixels)."""
    h = hsv(rgb)[mask]
    h = h[(h[:, 1] >= s_min) & (h[:, 2] >= v_min)]
    if len(h) < 30:
        return None
    ang = h[:, 0].astype(np.float64) * (2 * math.pi / 180.0)  # OpenCV hue is 0-179
    hm = (math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0
    return (float(hm), float(np.median(h[:, 1])), float(np.median(h[:, 2])))


def colour_mask(rgb, model, dh=14, v_frac=0.35):
    """Pixels of the model's colour: hue within dh (circular), saturation >= 0.45 x, value >= v_frac x the model's."""
    if model is None:
        return np.zeros(rgb.shape[:2], bool)
    h = hsv(rgb).astype(np.int32)
    d = np.abs(h[..., 0] - int(round(model[0])))
    d = np.minimum(d, 180 - d)
    return (d <= dh) & (h[..., 1] >= 0.45 * model[1]) & (h[..., 2] >= v_frac * model[2])


def _filled(mask):
    """Each blob with its holes (printed symbols) filled."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, cnts, -1, 1, thickness=-1)
    return out > 0


def dark_border_mask(rgb):
    """The gripper's own black fingers in a wrist image: dark blobs that touch the image border (printed black symbols never do)."""
    dark = (hsv(rgb)[..., 2] < 35).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    h, w = dark.shape
    out = np.zeros(dark.shape, bool)
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if area > 500 and (x == 0 or y == 0 or x + bw >= w or y + bh >= h):
            out |= lab == k
    return cv2.dilate(out.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


# ---------------------------------------------------------------------- waiting for the other player
def small_grey(rgb, keep=None):
    g = cv2.resize(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY), (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
    return g


class Watch:
    """Watches the head image while the robot holds still: the other player's move is over once something changed a lot (its arm came
    in), the image has been still for `still_n` steps since, and it differs from the first frame only in a small region (its arm is
    back where it started; what is left is the tile it moved)."""

    MOVE_CELLS = 250  # cells (of 160 x 120) that differ from the first frame by > CELL_D: the other arm is in the picture
    CELL_D = 25.0
    STILL = 0.35  # mean |change| per step (0-255) below which the image is still
    BACK = 0.4  # once the other arm is back at most this share of the most cells that ever differed still differ (the moved tile)
    LONG_STILL = 25  # still this long after something moved: over, whatever still differs
    # held-out probe (s110, 6 layouts): the other arm changes 700-950 cells and pauses 8-10 steps twice on the way (then >= 0.7 of the
    # peak differ); once it is home 60-115 cells stay changed (the tile it knocked over), 245-330 where it came to rest a bit off

    def __init__(self, keep=None, still_n=6):
        self.keep = None if keep is None else cv2.resize(keep.astype(np.uint8), (160, 120), interpolation=cv2.INTER_NEAREST) > 0
        self.first = self.prev = None
        self.moved_t = None
        self.still = 0
        self.still_n = still_n
        self.peak = 0
        self.done_t = None
        self.why = ""
        self.trace = []

    def feed(self, t, rgb):
        g = small_grey(rgb)
        if self.first is None:
            self.first = self.prev = g
        k = self.keep if self.keep is not None else np.ones(g.shape, bool)
        step = float(np.abs(g - self.prev)[k].mean())
        cells = int(((np.abs(g - self.first) > self.CELL_D) & k).sum())
        self.prev = g
        self.peak = max(self.peak, cells)
        if self.moved_t is None and cells >= self.MOVE_CELLS:
            self.moved_t = t
        self.still = self.still + 1 if step < self.STILL else 0
        self.trace.append((t, round(step, 2), cells))
        if self.moved_t is not None and self.still >= self.still_n and 0 < cells <= self.BACK * self.peak:
            self.done_t, self.why = t, "back"
            return True
        if self.moved_t is not None and self.still >= self.LONG_STILL:
            self.done_t, self.why = t, "still"
            return True
        return False


# ---------------------------------------------------------------------- what the other player changed
def change_regions(first, now, robot=None, d=40, min_px=60):
    """Regions that changed between two head frames (largest per-channel difference > d), opened and closed; the robot's own body left
    out. -> list of bool masks, largest first."""
    diff = np.abs(first.astype(np.int16) - now.astype(np.int16)).max(-1) > d
    if robot is not None:
        diff &= ~robot
    m = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    ks = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_px]
    return [lab == k for k in sorted(ks, key=lambda k: -stats[k, cv2.CC_STAT_AREA])]


def change_mask(first, now, robot=None, d=40, min_px=60):
    rs = change_regions(first, now, robot, d, min_px)
    return rs[0] if rs else None


def dominant_hue_bin(rgb, s_min=80, v_min=50, bins=18):
    """The hue bin most of the image's saturated pixels fall in (the table: it fills most of the head camera's picture)."""
    h = hsv(rgb).reshape(-1, 3)
    h = h[(h[:, 1] >= s_min) & (h[:, 2] >= v_min)]
    if len(h) == 0:
        return None
    return int(np.argmax(np.histogram(h[:, 0], bins=bins, range=(0, 180))[0]))


def changed_colour(first, now, mask, s_min=80, v_min=50, bins=18):
    """The colour that was inside `mask` in the first frame and is gone in the second: hue histograms of the saturated pixels in both,
    the bin that lost the most; -> (h, s, v) median of the first frame's pixels near that hue, or None. (Whatever lies under both, the
    table, shows in one frame or the other over the same region and mostly cancels; the table's own hue - the image's dominant one -
    is never taken: where the tile stood, something other than the table can show now, e.g. the other player's hand.)"""
    h0, h1 = hsv(first)[mask], hsv(now)[mask]
    tb = dominant_hue_bin(first, s_min, v_min, bins)
    h0 = h0[(h0[:, 1] >= s_min) & (h0[:, 2] >= v_min)]
    h1 = h1[(h1[:, 1] >= s_min) & (h1[:, 2] >= v_min)]
    if len(h0) < 30:
        return None
    a = np.histogram(h0[:, 0], bins=bins, range=(0, 180))[0].astype(np.float64)
    b = np.histogram(h1[:, 0], bins=bins, range=(0, 180))[0].astype(np.float64)
    lost = a - b
    if tb is not None:
        for k in (tb - 1, tb, tb + 1):
            lost[k % bins] = -1e9
    j = int(np.argmax(lost))
    if a[j] - b[j] < 30:
        return None
    hc = (j + 0.5) * 180.0 / bins
    d = np.abs(h0[:, 0].astype(np.float64) - hc)
    d = np.minimum(d, 180 - d)
    sel = h0[d <= 180.0 / bins]
    return colour_model_px(sel)


def colour_model_px(px):
    if len(px) < 30:
        return None
    ang = px[:, 0].astype(np.float64) * (2 * math.pi / 180.0)
    hm = (math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0
    return (float(hm), float(np.median(px[:, 1])), float(np.median(px[:, 2])))


def discard_from_change(cam, first, now, robot=None):
    """The tile the other player knocked over, from the first head frame and one after its move.
    -> dict(x, y_line (where the bottom of its back stood on the table), back (its back colour), change px, ...) or None.
    In the first frame the tile showed its back to the robot: the colour that left the changed region is the back colour, and the bottom
    of the region that had it is the edge the tile tipped over."""
    regions = change_regions(first, now, robot)
    if not regions:
        return None
    ch = model = None
    for r in regions[:4]:  # the biggest change that lost a saturated colour (the other player's arm, if not quite home, is grey)
        model = changed_colour(first, now, r)
        if model is not None:
            ch = r
            break
    if model is None:
        return {"why": "no back colour", "change_px": int(regions[0].sum())}
    back = colour_mask(first, model) & ch
    back = cv2.morphologyEx(back.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    if back.sum() < 30:
        return {"why": "no back in change", "change_px": int(ch.sum())}
    vs, us = np.nonzero(back)
    cols = np.unique(us)
    vb = np.array([vs[us == c].max() for c in cols])
    P = cam.to_plane(cols + 0.5, vb + 1.0, TZ)
    ok = np.isfinite(P).all(1)
    if ok.sum() < 3:
        return {"why": "no edge", "change_px": int(ch.sum())}
    P = P[ok]
    x, y = float(np.median(P[:, 0])), float(np.median(P[:, 1]))
    light_now = light_mask(now) & ch
    lp = cam.mask_points_on_plane(light_now, TZ + 0.02) if light_now.sum() >= 20 else None
    face_xy = None if lp is None else np.nanmedian(lp, 0)[:2]
    return {"x": x, "y_line": y, "back": model, "change_px": int(ch.sum()), "back_px": int(back.sum()), "x_span": float(np.ptp(P[:, 0])),
            "face_xy": None if face_xy is None else [float(face_xy[0]), float(face_xy[1])], "mask": ch}


# ---------------------------------------------------------------------- the row of standing tiles, from the head camera
def head_row(cam, rgb, back, robot=None):
    """Front line and ends of the row of standing tiles that face the robot, from a head image with the arms out of the way.
    The row's tops show the back colour as one long thin band (the longest back-coloured band along x; the table's light highlights
    and loose tiles are not long and thin); below it in the image are the light faces; in each column of the band the last light
    pixel below it is the faces' bottom edge, cast onto the table. -> dict(y_front, x0, x1, n) or None."""
    m = colour_mask(rgb, back)
    if robot is not None:
        m &= ~robot
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    pieces = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 25:
            continue
        vs, us = np.nonzero(lab == k)
        P = cam.to_plane(us + 0.5, vs + 0.5, TZ + 0.05)
        P = P[np.isfinite(P).all(1)]
        if len(P) < 10:
            continue
        pieces.append({"k": k, "x0": float(P[:, 0].min()), "x1": float(P[:, 0].max()), "y": float(np.median(P[:, 1])),
                       "ext_y": float(np.ptp(P[:, 1]))})
    best = None
    for p in pieces:
        ext_x = p["x1"] - p["x0"]
        if ext_x < 0.15 or p["ext_y"] > 0.4 * ext_x:
            continue
        if best is None or ext_x > best["x1"] - best["x0"]:
            best = p
    if best is None:
        return None
    # pieces of the same band (broken by a hand in front, a shading change): same line, thin, within 6 cm of what is joined so far
    band_ks, x0b, x1b = [best["k"]], best["x0"], best["x1"]
    grown = True
    while grown:
        grown = False
        for p in pieces:
            if p["k"] in band_ks or abs(p["y"] - best["y"]) > 0.015 or p["ext_y"] > 0.04:
                continue
            if p["x0"] - x1b < 0.06 and x0b - p["x1"] < 0.06:
                band_ks.append(p["k"])
                x0b, x1b = min(x0b, p["x0"]), max(x1b, p["x1"])
                grown = True
    band = np.isin(lab, band_ks)
    # the faces as one light region: printed symbols closed over vertically (the table's highlights in front stay apart)
    light = cv2.morphologyEx(light_mask(rgb).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)) > 0
    H_img = rgb.shape[0]
    cols, vb = [], []
    for u in np.unique(np.nonzero(band)[1]):
        v = int(np.nonzero(band[:, u])[0].max()) + 1
        if v >= H_img or not light[min(v + 1, H_img - 1), u]:
            continue
        while v + 1 < H_img and light[v + 1, u]:
            v += 1
        cols.append(u)
        vb.append(v)
    if len(cols) < 20:
        return None
    pts = cam.to_plane(np.asarray(cols) + 0.5, np.asarray(vb) + 1.0, TZ)
    pts = pts[np.isfinite(pts).all(1)]
    y = float(np.median(pts[:, 1]))
    near = pts[np.abs(pts[:, 1] - y) < 0.01]
    if len(near) < 20:
        return None
    return {"y_front": float(np.median(near[:, 1])), "x0": float(np.percentile(near[:, 0], 0.5)), "x1": float(np.percentile(near[:, 0], 99.5)),
            "n": int(len(near))}


# ---------------------------------------------------------------------- rectification
def rectify(rgb, cam, corners, size, interp=cv2.INTER_LINEAR):
    """corners (4, 3): a planar rectangle's top-left, top-right, bottom-right, bottom-left as they should appear; size (w, h) px ->
    (warped image, valid mask) or (None, None) if a corner is behind the camera."""
    w, h = size
    u, v, d = cam.project(np.asarray(corners, dtype=np.float64))
    if (d <= 0.02).any():
        return None, None
    src = np.stack((u - 0.5, v - 0.5), 1).astype(np.float32)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(rgb, M, (w, h), flags=interp)
    ones = np.ones(rgb.shape[:2], dtype=np.uint8)
    ones[:2, :] = ones[-2:, :] = 0
    ones[:, :2] = ones[:, -2:] = 0
    valid = cv2.warpPerspective(ones, M, (w, h), flags=cv2.INTER_NEAREST) > 0
    return out, valid


def top_plane(rgb, cam, cx, cy, z, half, self_mask=None):
    """A square of the horizontal plane z centred at (cx, cy), 2*half wide, at 1 px/mm, image up = +y (away from the robot)."""
    n = int(round(2 * half * PX))
    corners = np.array([[cx - half, cy + half, z], [cx + half, cy + half, z], [cx + half, cy - half, z], [cx - half, cy - half, z]])
    out, valid = rectify(rgb, cam, corners, (n, n))
    if out is None:
        return None, None
    if self_mask is not None:
        sm, _ = rectify(self_mask.astype(np.uint8) * 255, cam, corners, (n, n), interp=cv2.INTER_NEAREST)
        valid &= sm < 128
    return out, valid


def row_strip(frames, y_front, x0, x1, height, margin=0.03):
    """frames: [(rgb, cam, self_mask)]. The vertical plane y = y_front from x0 - margin to x1 + margin, table to `height` above it, at
    1 px/mm (top row = top). Each column from the camera that sees it most frontally. -> (strip, valid, xa = x of column 0)."""
    xa, xb = x0 - margin, x1 + margin
    w, hpx = int(round((xb - xa) * PX)), int(round(height * PX))
    corners = np.array([[xa, y_front, TZ + height], [xb, y_front, TZ + height], [xb, y_front, TZ], [xa, y_front, TZ]])
    acc = np.zeros((hpx, w, 3), np.uint8)
    best = np.full((hpx, w), -1e9, np.float32)
    xs = xa + (np.arange(w) + 0.5) / PX
    for rgb, cam, sm in frames:
        out, valid = rectify(rgb, cam, corners, (w, hpx))
        if out is None:
            continue
        if sm is not None:
            smr, _ = rectify(sm.astype(np.uint8) * 255, cam, corners, (w, hpx), interp=cv2.INTER_NEAREST)
            valid &= smr < 128
        score = np.broadcast_to(-np.abs(xs - cam.pos[0])[None, :], (hpx, w))
        take = valid & (score > best)
        acc[take] = out[take]
        best[take] = score[take]
    return acc, best > -1e8, xa


# ---------------------------------------------------------------------- the fallen tile: size
def tile_dims(frames, x_d, y_line, back, half=0.07):
    """Size of the fallen tile from the wrist frames [(rgb, cam, self_mask)]: (W, H, T, info) or (None, info).
    It tipped towards the robot about the bottom edge it stood on (y = y_line): lying on its back it spans y_line - H .. y_line, face up
    at height T. In the table plane its nearest back-coloured / light pixels are its near end's bottom edge: H = y_line - y_near.
    Its face's far edge is at y_line, one thickness up: that edge's ray meets the plane y = y_line at height T. W = the light face's
    width just inside the far edge."""
    zs, hs, ws, used = [], [], [], []
    n = int(round(2 * half * PX))
    cy = y_line - 0.04
    mid = n // 2
    bx = int(0.008 * PX)
    for k, (rgb, cam, sm) in enumerate(frames):
        # near end on the table plane
        out_t, val_t = top_plane(rgb, cam, x_d, cy, TZ, half, sm)
        if out_t is None or val_t[:, mid - bx: mid + bx].mean() < 0.8:
            continue
        tile = (light_mask(out_t) | colour_mask(out_t, back, v_frac=0.2)) & val_t  # its near end's bottom is in its own shade
        tile = _filled(cv2.morphologyEx(tile.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)))
        prior = int(round((cy + half - y_line) * PX))  # the row of y_line in this rectified square
        colt = tile[:, mid - bx: mid + bx].mean(1)
        r = min(max(prior + 4, 0), n - 1)
        if colt[r] < 0.5:
            continue
        while r < n - 1 and colt[r + 1] > 0.5:
            r += 1
        y_near = cy + half - (r + 1.0) / PX
        # far edge: the first light row going up from inside the face, in the plane of a guessed thickness, then its ray against y_line
        z0 = TZ + 0.5 * (y_line - y_near) * 0.5  # a first plane for the far edge's search only (half the half-height up)
        out, val = top_plane(rgb, cam, x_d, cy, z0, half, sm)
        if out is None:
            continue
        w = _filled(cv2.morphologyEx((light_mask(out) & val).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        col = w[:, mid - bx: mid + bx].mean(1)
        rows = np.nonzero(col > 0.5)[0]
        rows = rows[np.abs(rows - prior) < 0.03 * PX]
        if len(rows) == 0:
            continue
        far = int(rows.min())
        P = np.array([[x_d, cy + half - (far + 0.5) / PX, z0]])
        d = P[0] - cam.pos
        if abs(d[1]) < 1e-6:
            continue
        t = (y_line - cam.pos[1]) / d[1]
        zf = float(cam.pos[2] + t * d[2])
        zs.append(zf)
        hs.append(y_line - y_near)
        used.append(k)
    if zs:  # the face's width just inside its far edge, in the plane of the measured thickness
        zt = float(np.median(zs))
        for k in used:
            rgb, cam, sm = frames[k]
            out, val = top_plane(rgb, cam, x_d, cy, zt, half, sm)
            if out is None:
                continue
            w = _filled(cv2.morphologyEx((light_mask(out) & val).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
            col = w[:, mid - bx: mid + bx].mean(1)
            rows = np.nonzero(col > 0.5)[0]
            rows = rows[np.abs(rows - prior) < 0.015 * PX]
            if len(rows) == 0:
                continue
            far = int(rows.min())
            band = w[far + int(0.004 * PX): far + int(0.016 * PX)].mean(0) > 0.5
            if band[mid]:
                lft = rgt = mid
                while lft > 0 and band[lft - 1]:
                    lft -= 1
                while rgt < n - 1 and band[rgt + 1]:
                    rgt += 1
                if lft > 0 and rgt < n - 1:
                    ws.append((rgt - lft + 1) / PX)
    info = {"views": used, "T_all": [round(z - TZ, 4) for z in zs], "H_all": [round(h, 4) for h in hs], "W_all": [round(w_, 4) for w_ in ws]}
    if not zs:
        return None, info
    T = float(np.median(zs)) - TZ
    # a view whose near edge ran on into something else (a shadow, a neighbour) reads long: the shorter one when they disagree
    H = float(np.min(hs)) if np.ptp(hs) > 0.008 else float(np.median(hs))
    W = float(np.median(ws)) if ws else None
    info.update(T=round(T, 4), H=round(H, 4), W=None if W is None else round(W, 4))
    if not (0.01 < T < 0.06 and 0.03 < H < 0.12) or W is None or not (0.02 < W < 0.09):
        return None, info
    return (W, H, T), info


# ---------------------------------------------------------------------- the fallen tile: face
def discard_face(frames, x_d, y_line, dims, inset=0.003, half=0.06):
    """The fallen tile's printed face, cut out at 1 px/mm (H - 2 inset) x (W - 2 inset), long side vertical (which end is the top is
    left to the matcher), from the wrist view that sees it most completely. -> (face, info) or (None, info).
    The face lies in the plane z = T between y_line - H and y_line; its far edge is clean (the cameras look from the robot side; the near
    edge runs into the light layer of its near end seen from above), so the cut-out hangs from the far edge."""
    W, H, T = dims
    cy = y_line - H / 2
    n = int(round(2 * half * PX))
    mid = n // 2
    best, infos = None, []
    for k, (rgb, cam, sm) in enumerate(frames):
        out, valid = top_plane(rgb, cam, x_d, cy, TZ + T, half, sm)
        if out is None:
            continue
        w = _filled(cv2.morphologyEx((light_mask(out) & valid).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        bx = int(0.008 * PX)
        col = w[:, mid - bx: mid + bx].mean(1)
        prior = int(round((cy + half - y_line) * PX))
        rows = np.nonzero(col > 0.5)[0]
        rows = rows[np.abs(rows - prior) < 0.015 * PX]
        far = int(rows.min()) if len(rows) else prior
        band = w[far + int(0.004 * PX): far + int(0.02 * PX)].mean(0) > 0.5
        c = mid
        if not band[c]:
            idx = np.nonzero(band)[0]
            if len(idx) == 0:
                infos.append({"view": k, "face": "no band"})
                continue
            c = int(idx[np.argmin(np.abs(idx - c))])
        lft, rgt = c, c
        while lft > 0 and band[lft - 1]:
            lft -= 1
        while rgt < n - 1 and band[rgt + 1]:
            rgt += 1
        width = (rgt - lft + 1) / PX
        xc = (lft + rgt + 1) / 2.0 if abs(width - W) < 0.01 else float(mid)
        hw, hh = (W / 2 - inset) * PX, (H - 2 * inset) * PX
        top = far + inset * PX
        src = np.array([[xc - hw, top], [xc + hw, top], [xc + hw, top + hh], [xc - hw, top + hh]], np.float32)
        Wp, Hp = int(round(2 * hw)), int(round(hh))
        M = cv2.getPerspectiveTransform(src, np.array([[0, 0], [Wp - 1, 0], [Wp - 1, Hp - 1], [0, Hp - 1]], np.float32))
        face = cv2.warpPerspective(out, M, (Wp, Hp))
        vfrac = float((cv2.warpPerspective(valid.astype(np.uint8), M, (Wp, Hp), flags=cv2.INTER_NEAREST) > 0).mean())
        info = {"view": k, "width_mm": round(1000 * width, 1), "far_shift_mm": far - prior, "valid": round(vfrac, 3),
                "xy": [round(x_d - half + xc / PX, 4), round(cy + half - (far / PX + H / 2), 4)]}
        infos.append(info)
        if best is None or vfrac > best[2]:
            best = (face, info, vfrac)
    if best is None or best[2] < 0.9:
        return None, {"face": "not seen", "views": infos}
    return best[0], dict(best[1], views=infos)


# ---------------------------------------------------------------------- the row's faces
def symbols(img):
    """Colour difference from the face's own light ground (the printed symbols), float32, lightly blurred."""
    f = img.astype(np.float32)
    ground = np.percentile(f.reshape(-1, 3), 90, axis=0)
    s = np.clip(ground[None, None, :] - f, 0, 255).astype(np.float32)
    return np.ascontiguousarray(cv2.GaussianBlur(s, (0, 0), 1.0), dtype=np.float32)


def find_peaks(r, k, min_sep):
    r = r.copy()
    out = []
    for _ in range(k):
        i = int(np.argmax(r))
        if not np.isfinite(r[i]) or r[i] <= -1:
            break
        out.append((i, float(r[i])))
        r[max(0, i - min_sep): i + min_sep + 1] = -2
    return out


def row_columns(strip, valid, xa):
    """Which strip columns show a face: light and seen. -> (bool per column, x of the row's left end, right end) or (None, None, None)."""
    w = light_mask(strip) & valid
    col = w.mean(0) > 0.25
    idx = np.nonzero(col)[0]
    if len(idx) < 20:
        return None, None, None
    return col, xa + idx.min() / PX, xa + (idx.max() + 1) / PX


def row_pitch(strip, valid, lo=0.025, hi=0.09):
    """The spacing of the faces along the row: the strongest autocorrelation lag of the face columns' symbol profile (mm-scale
    structure repeats once per tile: the gaps between faces, the faces' rounded edges). -> metres or None."""
    s = symbols(strip).sum(-1)
    s[~valid] = 0
    prof = s.mean(0)
    prof = prof - cv2.GaussianBlur(prof[None, :].astype(np.float32), (0, 0), 25)[0]
    n = len(prof)
    a = np.correlate(prof, prof, mode="full")[n - 1:]
    i0, i1 = int(lo * PX), min(int(hi * PX), n - 1)
    if i1 <= i0 + 2:
        return None
    lag = i0 + int(np.argmax(a[i0:i1]))
    return lag / PX


def gaps(strip, valid, xa, pitch):
    """x of the dark lines between neighbouring faces (the 1-2 mm seams): columns darker than both sides by a margin, kept when they
    fall on a regular grid of the pitch. -> sorted list of x."""
    g = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g[~valid] = np.nan
    prof = np.nanmedian(g, 0)
    out = []
    for i in range(3, len(prof) - 3):
        if not np.isfinite(prof[i]):
            continue
        side = np.nanmax([prof[i - 3], prof[i + 3]])
        if prof[i] < side - 20 and prof[i] <= np.nanmin(prof[i - 2: i + 3]):
            out.append(xa + (i + 0.5) / PX)
    return out


def match(strip, valid, xa, face, pitch, scales=(0.95, 1.0, 1.05)):
    """-> (three tile centre x's, info) for the tiles of the row whose faces look like `face` (a cut-out of a face, either way up) or
    (None, info). The template slides along the strip (and a few px up and down) at a few scales; the three best separate peaks win.
    Tiles of a kind sit side by side in a sorted hand (common sense about the game), so when the three best are not neighbours the best
    triple of neighbours among the six best peaks is taken."""
    s = symbols(strip)
    s[~valid] = 0
    resp, Wt = None, face.shape[1]
    for sc in scales:
        f = face if sc == 1.0 else cv2.resize(face, (max(8, int(round(face.shape[1] * sc))), max(8, int(round(face.shape[0] * sc)))), interpolation=cv2.INTER_AREA)
        if f.shape[0] > s.shape[0] or f.shape[1] > s.shape[1]:
            continue
        for g in (f, np.ascontiguousarray(f[::-1, ::-1])):
            r = cv2.matchTemplate(s, symbols(g), cv2.TM_CCOEFF_NORMED).max(0)
            # index = column of the template's centre
            rr = np.full(s.shape[1], -1.0, np.float32)
            off = g.shape[1] // 2
            rr[off: off + len(r)] = r
            resp = rr if resp is None else np.maximum(resp, rr)
    if resp is None:
        return None, {"why": "face larger than strip"}
    cover = np.convolve(valid.mean(0), np.ones(Wt) / Wt, mode="same")
    resp = np.where(cover > 0.7, resp, -1.0)
    sep = int(0.8 * pitch * PX)
    peaks = find_peaks(resp, 6, sep)
    if len(peaks) < 3:
        return None, {"peaks": peaks}
    top = peaks[:3]
    xs = sorted(xa + (i + 0.5) / PX for i, _ in top)
    adjacent = xs[2] - xs[0] <= 2.5 * pitch
    if not adjacent:
        cand = sorted((xa + (i + 0.5) / PX, sc) for i, sc in peaks)
        trip = None
        for a_ in range(len(cand)):
            for b_ in range(a_ + 1, len(cand)):
                for c_ in range(b_ + 1, len(cand)):
                    if cand[c_][0] - cand[a_][0] <= 2.5 * pitch:
                        sc = cand[a_][1] + cand[b_][1] + cand[c_][1]
                        if trip is None or sc > trip[0]:
                            trip = (sc, [cand[a_][0], cand[b_][0], cand[c_][0]])
        if trip is not None:
            xs = trip[1]
    scores = [round(sc, 3) for _, sc in peaks]
    margin = (min(sc for _, sc in top) - peaks[3][1]) if len(peaks) > 3 else 1.0
    return xs, {"peaks": scores, "peak_x": [round(xa + (i + 0.5) / PX, 4) for i, _ in peaks], "margin": round(float(margin), 3),
                "adjacent": bool(adjacent), "xs": [round(x, 4) for x in xs]}


# ---------------------------------------------------------------------- the wall
def wall_top(rgb, cam, near_xy, dims, back, self_mask=None, max_err=0.45, radius=0.15):
    """The top tile of the wall stack nearest the robot, from a wrist frame looking down at the wall: dict(x, y, z (tile centre),
    top (its top face), yaw (long axis), n (tiles in the stack), ...) or None.
    Bright back-coloured top faces are cast onto the planes 1, 2, 3 tile thicknesses above the table; the plane where they have the
    measured tile size is the stacks' height; every top face (or each half of two merged ones) is a stack; the one nearest the robot
    (smallest y) is the one to draw from (the human demonstrations draw from there)."""
    tw, th, tt = dims
    m = colour_mask(rgb, back, v_frac=0.75)
    if self_mask is not None:
        m &= ~self_mask
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 300:
            continue
        x, y, bw, bh, _ = stats[k]
        if x == 0 or y == 0 or x + bw >= m.shape[1] or y + bh >= m.shape[0]:  # cut by the image border: its size says nothing
            continue
        vs, us = np.nonzero(lab == k)
        comps.append((us + 0.5, vs + 0.5))
    best_n, fits = None, {}
    for nt in (1, 2, 3):
        z = TZ + nt * tt
        lst = []
        for us, vs in comps:
            p = cam.to_plane(us, vs, z)[:, :2]
            p = p[np.isfinite(p).all(1)].astype(np.float32)
            if len(p) < 50 or np.linalg.norm(p.mean(0) - np.asarray(near_xy)) > radius:
                continue
            (cx, cy), (a, b), ang = cv2.minAreaRect(p)
            lo, hi = min(a, b), max(a, b)
            e1 = abs(lo - tw) / tw + abs(hi - th) / th
            e2 = abs(lo - th) / th + abs(hi - (2 * tw + 0.003)) / (2 * tw + 0.003)
            kind, err = ("one", e1) if e1 <= e2 else ("two", e2)
            lst.append((err, kind, (cx, cy), (a, b), ang))
        if lst:
            score = min(l_[0] for l_ in lst)
            fits[nt] = lst
            if best_n is None or score < best_n[0]:
                best_n = (score, nt)
    if best_n is None or best_n[0] > max_err:
        return None
    nt = best_n[1]
    stacks = []
    for err, kind, (cx, cy), (a, b), ang in fits[nt]:
        if err > max_err:
            continue
        t = math.radians(ang)
        ua, ub = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
        long_dir = ua if a >= b else ub
        c = np.array([cx, cy])
        if kind == "two":  # two stacks side by side: the long side of the union runs across the tiles
            for q in (c + long_dir * (max(a, b) / 4), c - long_dir * (max(a, b) / 4)):
                stacks.append((q, ub if a >= b else ua, err, kind))
        else:
            stacks.append((c, long_dir, err, kind))
    if not stacks:
        return None
    c, tile_long, err, kind = min(stacks, key=lambda st: st[0][1])
    yaw = math.atan2(tile_long[1], tile_long[0])
    if yaw > math.pi / 2:
        yaw -= math.pi
    elif yaw <= -math.pi / 2:
        yaw += math.pi
    return {"x": float(c[0]), "y": float(c[1]), "z": float(TZ + (nt - 0.5) * tt), "top": float(TZ + nt * tt), "yaw": yaw, "n": nt, "kind": kind,
            "err": round(float(err), 3), "stacks": len(stacks)}


def back_blobs(cam, rgb, back, robot=None, z=TZ + 0.03, min_px=25):
    """Back-coloured blobs in the head image, cast onto a plane a few cm up: [dict(cx, cy, x0, x1, area, mask)]."""
    m = colour_mask(rgb, back)
    if robot is not None:
        m &= ~robot
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_px:
            continue
        vs, us = np.nonzero(lab == k)
        P = cam.to_plane(us + 0.5, vs + 0.5, z)
        P = P[np.isfinite(P).all(1)]
        if len(P) < 10:
            continue
        out.append({"cx": float(np.median(P[:, 0])), "cy": float(np.median(P[:, 1])), "x0": float(P[:, 0].min()), "x1": float(P[:, 0].max()),
                    "y0": float(P[:, 1].min()), "y1": float(P[:, 1].max()), "area": int(stats[k, cv2.CC_STAT_AREA]), "mask": lab == k})
    return out


def find_wall(blobs, row, discard, min_gap=0.04):
    """The wall among the back-coloured blobs of the head image: not on the row's line (the standing tiles' tops), not the group the
    fallen tile came from (the other player's tiles: blobs within a few cm of where it stood). -> dict(cx, cy, area) of the biggest
    remaining cluster, or None."""
    rest = []
    for b in blobs:
        if row is not None and -0.01 < b["cy"] - row["y_front"] < 0.05 and b["y1"] - b["y0"] < 0.05:
            continue  # the row's tops
        if discard is not None and abs(b["cy"] - discard["y_line"]) < 0.05 and b["x0"] - 0.08 < discard["x"] < b["x1"] + 0.08:
            continue  # the other player's standing tiles
        rest.append(b)
    if not rest:
        return None
    big = max(rest, key=lambda b: b["area"])
    cl = [b for b in rest if abs(b["cx"] - big["cx"]) < 0.10 and abs(b["cy"] - big["cy"]) < 0.12]
    a = sum(b["area"] for b in cl)
    return {"cx": sum(b["cx"] * b["area"] for b in cl) / a, "cy": sum(b["cy"] * b["area"] for b in cl) / a, "area": a,
            "x0": min(b["x0"] for b in cl), "x1": max(b["x1"] for b in cl), "y0": min(b["y0"] for b in cl), "y1": max(b["y1"] for b in cl)}


