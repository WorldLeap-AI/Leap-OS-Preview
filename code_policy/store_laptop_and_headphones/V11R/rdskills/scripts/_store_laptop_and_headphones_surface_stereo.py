"""Measure an open screen, its hinge and its horizontal key deck from two current calibrated RGB images."""

import itertools
import math
import cv2
import numpy as np
from .. import calib
from . import _store_laptop_and_headphones_see as see


def features(rgb, mask):
    # [src:hand-set] Upsample the bounded, named display for scale-space feature detection.
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    x0 = max(0, x - 3)
    y0 = max(0, y - 3)
    roi = np.s_[y0 : y + h + 3, x0 : x + w + 3]
    scale = 2
    img = cv2.resize(rgb[roi], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(
        mask[roi].astype(np.uint8),
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    keys, desc = cv2.SIFT_create(
        nfeatures=500, contrastThreshold=0.015
    ).detectAndCompute(img, m)
    if desc is None:
        return None
    pts = np.array([k.pt for k in keys]) / scale + np.array([x0, y0]) + 0.5 / scale
    return pts, desc


def rays3(cam, wc, aa, bb):
    u = cam.rays(*aa.T)
    v = wc.rays(*bb.T)
    dot = (u * v).sum(1)
    base = wc.pos - cam.pos
    x = (u @ base - dot * (v @ base)) / (1 - dot**2)
    y = (dot * (u @ base) - v @ base) / (1 - dot**2)
    a = cam.pos + x[:, None] * u
    b = wc.pos + y[:, None] * v
    return (a + b) / 2, np.linalg.norm(a - b, axis=1), np.minimum(x, y)


def matched(a, b):
    if a is None or b is None or min(len(a[0]), len(b[0])) < 2:
        return None
    matcher = cv2.BFMatcher()

    def neighbors(v, w):
        return {
            (p.queryIdx, p.trainIdx)
            for p, q in matcher.knnMatch(v[1], w[1], k=2)
            if p.distance < 0.85 * q.distance
        }

    pairs = sorted(neighbors(a, b) & {(j, i) for i, j in neighbors(b, a)})
    if not pairs:
        return None
    i, j = np.asarray(pairs).T
    return a[0][i], b[0][j]


def plane(left, right, key):
    ca, g, p = left
    cb, h, q = right
    if key not in p or key not in q:
        return None
    match = matched(features(g, p[key]), features(h, q[key]))
    if match is None:
        return None
    a, b = match
    pts, gap, depth = rays3(ca, cb, a, b)
    # [src:calib] Corresponding rays must pass within a third of a finger and intersect in front of each eye.
    keep = (gap < calib.FINGER_THICK / 3) & (depth > 0)
    pts = pts[keep]
    a = a[keep]
    if len(pts) < 5:
        return len(pts), 0, None, None, None
    # Deduplicate multi-scale detections landing on the same pixel.
    _, idx = np.unique(a.round().astype(int), axis=0, return_index=True)
    pts = pts[idx]
    a = a[idx]
    if len(pts) < 5:
        return len(pts), 0, None, None, None
    # [src:hand-set] Sample a bounded number of non-collinear triples; refit supported rays with all of their matches.
    if len(pts) <= 12:
        combos = np.asarray(list(itertools.combinations(range(len(pts)), 3)))
    else:
        rng = np.random.default_rng(0)
        combos = rng.integers(0, len(pts), size=(400, 3))
    tri = pts[combos]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    valid = np.linalg.norm(n, axis=1) > 0.9
    err = np.abs(((pts[None, :, :] - tri[:, :1, :]) * n[:, None, :]).sum(2))
    # [src:calib] Fit a flat surface within a quarter finger and retain support spread over the image.
    votes = (err < calib.FINGER_THICK / 5) & valid[:, None]
    i = votes.sum(1).argmax()
    chosen = pts[votes[i]]
    if len(chosen) < 5:
        return len(pts), len(chosen), None, None, None
    c = chosen.mean(0)
    _, sv, vh = np.linalg.svd(chosen - c, full_matrices=False)
    px = a[votes[i]].astype("float32")
    area = cv2.contourArea(cv2.convexHull(px)) / p[key].sum()
    return len(pts), len(chosen), round(area, 3), c, vh[-1]


def intersections(cam, u, v, c, n):
    rays = cam.rays(u, v)
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = ((c - cam.pos) @ n) / (rays @ n)
    return cam.pos + rays * distance[:, None]


def extent(cam, mask, c, ex, rise):
    v, u = np.nonzero(mask)
    k = max(1, len(u) // 4500)
    surf = intersections(cam, u[::k] + 0.5, v[::k] + 0.5, c, np.cross(ex, rise)) - c
    return np.c_[surf @ ex, surf @ rise]


def sample(cam, mask, xyz):
    u, v, z = cam.project(xyz)
    ok = (z > 0) & (u >= 1) & (u < cam.W - 1) & (v >= 1) & (v < cam.H - 1)
    return mask[v.astype(int).clip(0, cam.H - 1), u.astype(int).clip(0, cam.W - 1)], ok


def outer(shots, parts, c, ex, rise, old):
    # The named display need only be partly visible. Take the union of both observations to determine a central strip.
    uv = [extent(sh[0], pt[0], c, ex, rise) for sh, pt in zip(shots, parts)]
    low = min(np.quantile(v[:, 0], 0.01) for v in uv)
    high = max(np.quantile(v[:, 0], 0.99) for v in uv)
    mid = (low + high) * 0.5
    width = high - low
    if not 0.64 * 2 * old["half_w"] < width < 1.36 * 2 * old["half_w"]:
        return
    # A physical top edge must have background visible immediately beyond it in each camera. A clipped image cannot supply an edge.
    zmax = max(np.quantile(v[:, 1], 0.99) for v in uv)
    ticks = np.arange(zmax - 0.03, zmax + 0.041, 0.001)
    xs = mid + np.linspace(-0.38, 0.38, 31) * width
    world = c + xs[:, None, None] * ex + ticks[None, :, None] * rise

    def edge(sh, pt):
        within, ok = sample(sh[0], pt[2], world)
        edges = []
        for vis, body in zip(ok, within):
            # Search from outside in for a run of visible non-body pixels preceded by body pixels.
            ends = (
                np.where(
                    np.convolve(
                        (vis & body).astype(int), np.ones(3, dtype=int), "valid"
                    )[:-5]
                    == 3
                )[0]
                + 2
            )
            good = [
                idx
                for idx in ends
                if vis[idx + 1 : idx + 5].all() and not body[idx + 1 : idx + 5].any()
            ]
            if good:
                edges.append(ticks[good[-1]])
        return np.asarray(edges)

    edges = [edge(sh, pt) for sh, pt in zip(shots, parts)]
    if any(len(x) < 5 for x in edges):
        return
    upper = [np.median(v) for v in edges]
    if np.ptp(upper) > calib.FINGER_THICK:
        return
    return mid, width, float(np.mean(upper)), [len(x) for x in edges]


def registration(shots, parts, c, ex, rise):
    # [src:hand-set] Test heights around the observed lower screen rim. Validate texture in independent image tiles.
    cam, rgb, _ = shots[0]
    wc, wrgb, _ = shots[1]
    body, keys, screen = parts[0][2], parts[0][1], parts[0][0]
    lower = cam.rays(*np.array(np.nonzero(screen))[::-1] + 0.5)
    normal = np.cross(ex, rise)
    surf = cam.pos + lower * (((c - cam.pos) @ normal) / (lower @ normal))[:, None]
    bottom = np.quantile(surf[:, 2], 0.035)
    upper = np.quantile(surf[:, 2], 0.97)
    # Deck meets the screen below the displayed image. Use its observed height to bound the search.
    heights = np.arange(
        max(calib.TABLE_Z, bottom - (upper - bottom) * 0.55),
        bottom + calib.FINGER_THICK,
        0.0015,
    )
    if not len(heights):
        return None
    # Sample the keys plus their surrounding trim and palmrest, excluding the display. Smooth the closer camera to the head pixel scale.
    y, x = np.nonzero(
        body
        & ~cv2.dilate(screen.astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)
    )
    if len(y) < 60:
        return None
    stride = max(1, len(x) // 2200)
    y, x = y[::stride], x[::stride]
    rays = cam.rays(x + 0.5, y + 0.5)
    dist = (heights[:, None] - cam.pos[2]) / rays[:, 2]
    pts = cam.pos + dist[..., None] * rays
    u, v, z = wc.project(pts)
    ref = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[y, x].astype(float)
    luma = cv2.cvtColor(wrgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(luma, (5, 5), 1.0)
    other = cv2.remap(
        blur, (u - 0.5).astype("float32"), (v - 0.5).astype("float32"), cv2.INTER_LINEAR
    )
    mask = parts[1][2] & ~parts[1][0]
    inside = mask[v.astype(int).clip(0, wc.H - 1), u.astype(int).clip(0, wc.W - 1)]
    inside &= (u >= 1) & (u < wc.W - 1) & (v >= 1) & (v < wc.H - 1)
    # Texture within independent fixed camera tiles. A printed key row can repeat; require consensus over different tiles.
    tiles = np.stack([x // 12, y // 12], axis=1)
    scores = []
    groups = []
    for tile in np.unique(tiles, axis=0):
        select = (tiles == tile).all(1)
        if select.sum() < 24 or ref[select].std() < 8:
            continue
        groups.append(tuple(tile))
        a = ref[select][None, :]
        b = other[:, select].astype(float)
        m = inside[:, select]
        cnt = m.sum(1).clip(1)
        a = a - (a * m).sum(1)[:, None] / cnt[:, None]
        b = b - (b * m).sum(1)[:, None] / cnt[:, None]
        den = np.sqrt((a * a * m).sum(1) * (b * b * m).sum(1))
        score = np.where(
            (m.sum(1) >= max(20, 0.6 * select.sum())) & (den > 0),
            (a * b * m).sum(1) / np.maximum(den, 1),
            np.nan,
        )
        scores.append(score)
    if not scores:
        return None
    scores = np.array(scores)
    return heights, scores.T, np.asarray(groups)


def background(head, top, panels):
    cam, rgb, hidden = head
    wcam, wrgb, whidden = top
    # Restrict to the images' common tabletop area near the measured object, outside the robot and its named panel.
    stride = 3
    y, x = np.mgrid[3 : cam.H - 3 : stride, 3 : cam.W - 3 : stride]
    xyz = cam.to_plane(x + 0.5, y + 0.5, calib.TABLE_Z)
    valid = np.isfinite(xyz).all(axis=2) & ~hidden[y, x] & ~panels[0][y, x]
    xyz = np.nan_to_num(xyz)
    u, v, d = wcam.project(xyz)
    ok = (d > 0) & (u >= 2) & (u < wcam.W - 2) & (v >= 2) & (v < wcam.H - 2) & valid
    safe = np.nonzero(ok)
    ix = u[safe].astype(int)
    iy = v[safe].astype(int)
    ok[safe] &= ~(whidden[iy, ix] | panels[1][iy, ix])
    ok = cv2.erode(ok.astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)
    if ok.sum() < 50:
        return []
    uu = np.where(ok, u - 0.5, -1).astype("float32")
    vv = np.where(ok, v - 0.5, -1).astype("float32")
    b = cv2.remap(cv2.GaussianBlur(wrgb, (5, 5), 1.0), uu, vv, cv2.INTER_LINEAR).astype(
        float
    )
    a = rgb[y, x].astype(float)
    out = []

    def score(aa, bb):
        aa = aa - aa.mean(0)
        bb = bb - bb.mean(0)
        sa = np.linalg.norm(aa, axis=0)
        sb = np.linalg.norm(bb, axis=0)
        valid = (sa > 5 * np.sqrt(len(aa))) & (sb > 5 * np.sqrt(len(aa)))
        if valid.any():
            return float(((aa * bb).sum(0)[valid] / (sa * sb)[valid]).mean())

    for j in range(0, len(y) - 6, 6):
        for i in range(0, x.shape[1] - 6, 6):
            sl = np.s_[j : j + 6, i : i + 6]
            keep = ok[sl]
            if keep.sum() < 32:
                continue
            good = score(a[sl][keep], b[sl][keep])
            if good is None:
                continue
            alt = []
            for dj, di in ((-6, 0), (6, 0), (0, -6), (0, 6)):
                jj, ii = j + dj, i + di
                if jj < 0 or ii < 0 or jj + 6 > ok.shape[0] or ii + 6 > ok.shape[1]:
                    continue
                shifted = np.s_[jj : jj + 6, ii : ii + 6]
                vis = keep & ok[shifted]
                if vis.sum() < 24:
                    continue
                other = score(a[sl][vis], b[shifted][vis])
                if other is not None:
                    alt.append(other)
            if len(alt) >= 2:
                out.append(
                    (good, int(x[j, i]), int(y[j, i]), float(np.median(alt)), max(alt))
                )
    return out


def front_edge(shots, parts, hinge, ex, width):
    ey = np.array([-ex[1], ex[0]])
    board_side = []
    samples = []
    for shot, (screen, keys, body) in zip(shots, parts):
        cam = shot[0]
        visible_keys = cam.mask_points_on_plane(keys, hinge[2])[:, :2] - hinge[:2]
        board_side.append(float(np.median(visible_keys @ ey)))
        pts = cam.mask_points_on_plane(body & ~screen, hinge[2])[:, :2] - hinge[:2]
        samples.append(pts[np.isfinite(pts).all(1)])
    if min(board_side) * max(board_side) <= 0:
        return None
    if np.mean(board_side) > 0:
        ey, ex = -ey, -ex
    # [src:measured] Compare the free boundary in corresponding strips. An occluding hand often hides only one end.
    edges = []
    for xy in samples:
        rows = []
        for offset in np.linspace(-0.40, 0.40, 11) * width:
            strip = xy[abs(xy @ ex - offset) < width / 24]
            rows.append(np.quantile(-strip @ ey, 0.99) if len(strip) >= 5 else np.nan)
        edges.append(np.asarray(rows))
    # [src:calib] Two views must see the same boundary within half a finger, across at least two strips.
    good = (np.abs(edges[0] - edges[1]) < calib.FINGER_THICK / 2) & (
        edges[0] > max(map(abs, board_side))
    )
    if good.sum() < 2:
        return None
    depths = (edges[0][good] + edges[1][good]) / 2
    d = float(np.median(depths))
    if np.sum(abs(depths - d) < calib.FINGER_THICK / 2) < max(2, len(depths) * 0.7):
        return None
    return ex, ey, d


def geometry(shots, parts, third=None):
    if any(p is None for p in parts):
        return None
    # [src:hand-set] Both the screen and keys belong to the named laptop instance, with little mutual overlap.
    for s, k, b in parts:
        if (
            (s & b).sum() < 0.7 * s.sum()
            or (k & b).sum() < 0.7 * k.sum()
            or (s & k).sum() > 0.15 * min(s.sum(), k.sum())
        ):
            return None
    views = [
        (cam, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), {"screen": p[0]})
        for (cam, rgb, _), p in zip(shots, parts)
    ]
    got = plane(*views, "screen")
    # [src:hand-set] Require multiple independent matches distributed over a substantial part of the display.
    if not got or got[2] is None or got[1] < 6 or got[2] < 0.15:
        return None
    _, _, _, c, n = got
    ex = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(ex) < 0.25:
        return None
    ex /= np.linalg.norm(ex)
    if ex[0] < 0:
        ex = -ex
    rise = np.cross(n, ex)
    if rise[2] < 0:
        rise = -rise
    span = extent(shots[0][0], parts[0][0], c, ex, rise)
    # [src:measured] The physical top is the termination of the whole body mask just above the display.
    width0 = float(np.ptp(np.quantile(span[:, 0], [0.01, 0.99])))
    rim = outer(shots, parts, c, ex, rise, {"half_w": width0 / 2})
    if rim is None:
        return None
    middle, width, high, _ = rim
    top = c + middle * ex + high * rise
    registration_result = registration(shots, parts, c, ex, rise)
    if registration_result is None:
        return None
    heights, scores, groups = registration_result
    enough = np.isfinite(scores).sum(0) > 5
    if not enough.any():
        return None
    scores, groups = scores[:, enough], groups[enough]
    # [src:hand-set] Independent tiles on keys and palmrest must agree on a height and span both image axes.
    matched = np.nanmax(scores, axis=0) > 0.65
    if matched.sum() < 4:
        return None
    peaks = heights[np.nanargmax(scores[:, matched], axis=0)]
    z = float(np.median(peaks))
    agree = np.abs(peaks - z) < calib.FINGER_THICK / 3
    if (
        agree.sum() < max(4, 0.6 * len(peaks))
        or np.min(np.ptp(groups[matched][agree], axis=0)) < 1
    ):
        return None
    hinge = top + (z - top[2]) * rise / rise[2]
    outline = front_edge(shots, parts, hinge, ex[:2], width)
    if outline is None:
        return None
    ex, ey, depth = outline
    front = hinge[:2] - ey * depth
    angle = math.atan2(rise[2], -rise[:2] @ ey)
    result = dict(
        hinge=hinge,
        top=top,
        front=front,
        ex=ex,
        ey=ey,
        depth=depth,
        deck_z=z,
        yaw=math.atan2(ex[1], ex[0]),
        half_w=width / 2,
        L=float(np.linalg.norm(top - hinge)),
        angle=angle,
        _fixed=True,
    )
    if not see.lid_fit_sane(result):
        return None
    # [src:measured] Scene identity is checked separately on the calibrated tabletop around the device.
    tiles = background(shots[0], shots[1], (parts[0][2], parts[1][2]))
    anchors = [
        (u, v) for score, u, v, _, shifted in tiles if score > 0.7 and score > shifted
    ]
    if len(anchors) < 3:
        return None
    centre = np.r_[(front + hinge[:2]) / 2, calib.TABLE_Z]
    u, v, _ = shots[0][0].project(centre)
    uv = (float(u), float(v))
    hull = cv2.convexHull(np.float32(anchors))
    extra = []
    if cv2.pointPolygonTest(hull, uv, False) < 0:
        if third is None or cv2.contourArea(hull) <= 0:
            return None
        # [src:measured] When one side of the table is occluded in the right wrist, separately register
        # the left wrist on the same head image and calibrated table. Each eye must contribute a triangle
        # of distinct tiles, and the combined observations must surround the measured notebook.
        other_shot, other_body = third
        other = background(shots[0], other_shot, (parts[0][2], other_body))
        extra = [(a, b) for score, a, b, _, shifted in other if score > 0.7 and score > shifted]
        if len(extra) < 3 or cv2.contourArea(cv2.convexHull(np.float32(extra))) <= 0:
            return None
        together = cv2.convexHull(np.float32(anchors + extra))
        if cv2.pointPolygonTest(together, uv, False) < 0:
            return None
    result["info"] = dict(
        hinge=hinge.round(3).tolist(),
        front=front.round(3).tolist(),
        top=top.round(3).tolist(),
        screen_points=got[1],
        key_tiles=int(agree.sum()),
        table_tiles=len(anchors),
        other_table_tiles=len(extra),
    )
    return result


def named(shot):
    cam, rgb, _ = shot
    words = ["laptop screen", "laptop keyboard", "laptop"]
    # [src:model] The distinct parts and body must each have a confident instance in the current image.
    predictions = see.SG.segmenter().many(rgb, words, 0.1, 30)
    masks = []
    for w in words:
        found = see._cands(predictions, [w], None, min_area=30, max_area=cam.H * cam.W)
        if not found or found[0][0] < 0.45:
            return None
        masks.append(found[0][1])
    return tuple(masks)


def measure(head, wrist):
    shots = (head, wrist)
    return geometry(shots, [named(s) for s in shots])
