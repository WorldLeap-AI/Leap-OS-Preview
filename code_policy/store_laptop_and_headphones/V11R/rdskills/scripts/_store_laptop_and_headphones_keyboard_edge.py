"""从展开的实名屏、独立量得的键面和两个视角可见的机身前边缘，测开机身的实际朝向。"""

import cv2
import numpy as np
from .. import calib
from . import _store_laptop_and_headphones_board as board
from . import _store_laptop_and_headphones_screen as screen


def axes(points, height, eyes):
    # [src:calib] The screen edges must be horizontal and agree in length to within physical finger clearance.
    order = np.argsort(points[:, 2])
    low, high = points[order[:2]], points[order[2:]]
    top = high.mean(0)
    delta = top - low.mean(0)
    if delta[2] <= calib.FINGER_THICK:
        return
    hinge = top + (height - top[2]) * delta / delta[2]
    low_edge = low[1] - low[0]
    span = np.linalg.norm(low_edge[:2])
    ex = low_edge[:2] / span
    if (
        abs(low_edge[2]) > calib.FINGER_THICK / 2
        or abs(np.linalg.norm(high[1] - high[0]) - span) > calib.FINGER_THICK
    ):
        return
    ey = np.array([-ex[1], ex[0]])
    ends = []
    for cam, _, _, keys in eyes:
        if keys is None:
            return
        points = cam.mask_points_on_plane(keys, height)
        distances = (points[:, :2] - hinge[:2]) @ ey
        if not len(distances):
            return
        ends.append(np.nanmedian(distances))
    if min(ends) * max(ends) <= 0:
        return
    if ends[0] > 0:
        ex, ey = -ex, -ey
    return hinge, top, ex, ey, span


def front_lines(shot, named, geometry):
    cam, rgb, hidden = shot
    _, _, body, keys = named
    hinge, top, ex, ey, width = geometry
    # [src:hand-set] Metric image sampling and edge detection tolerances. The image extent scales with the observed display.
    spacing = 0.001
    xx = np.arange(-0.75 * width, 0.75 * width, spacing)
    yy = np.arange(0, 1.35 * width, spacing)
    X, Y = np.meshgrid(xx, yy)
    world = np.zeros((*X.shape, 3))
    world[:, :, :2] = hinge[:2] + X[:, :, None] * ex - Y[:, :, None] * ey
    world[:, :, 2] = hinge[2]
    u, v, d = cam.project(world)
    uv = ((u - 0.5).astype("float32"), (v - 0.5).astype("float32"))

    def mask(m):
        return cv2.remap(m.astype("uint8"), *uv, cv2.INTER_NEAREST).astype(bool)

    valid = (
        (d > 0) & (u > 1) & (v > 1) & (u < cam.W - 1) & (v < cam.H - 1) & ~mask(hidden)
    )
    inside = mask(body)
    key = mask(keys)
    if not np.any(valid & key):
        return []
    key_end = np.percentile(Y[valid & key], 85)
    im = cv2.remap(rgb, *uv, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    rows = []
    # A front lip has named laptop pixels toward the keyboard and outside pixels on the other side.
    for line in [] if segments is None else segments[:, 0]:
        segment = line.reshape(2, 2)
        order = segment[:, 0].argsort()
        a, b = segment[order]
        dx, dy = b - a
        if dx * spacing < calib.FINGER_THICK or abs(dy) > 0.15 * dx:
            continue
        mid = (a + b) / 2
        y = int(np.rint(mid[1]))
        if yy[y] <= key_end:
            continue
        xy = np.rint(np.linspace(a, b, max(5, int(dx)))).astype(int)
        pad = max(2, round(calib.FINGER_THICK / 3 / spacing))
        pos = xy[:, 0].clip(0, len(xx) - 1)
        j = xy[:, 1].clip(pad, len(yy) - pad - 1)
        ok = valid[j - pad, pos] & valid[j + pad, pos] & (abs(xx[pos]) < width * 0.55)
        if ok.sum() * spacing < calib.FINGER_THICK:
            continue
        in0 = inside[j - pad, pos][ok].mean()
        out0 = (~inside[j + pad, pos])[ok].mean()
        if in0 < 0.7 or out0 < 0.7:
            continue
        rows.append(
            (
                yy[0] + np.median(j[ok]) * spacing,
                xx[pos[ok]].min(),
                xx[pos[ok]].max(),
                in0,
                out0,
                dy / dx,
            )
        )
    return rows


def matching_edges(head, side, left, right, geometry):
    hinge, _, ex, ey, _ = geometry
    forward = np.r_[-ey, 0.0]
    lateral = np.r_[ex, 0.0]
    up = np.array([0.0, 0.0, 1.0])

    def normal(cam, line):
        dist, lo, hi, _, _, slope = line
        ends = np.array([lo, hi])
        xy = (
            hinge
            + ends[:, None] * lateral
            + (dist + (ends - ends.mean()) * slope)[:, None] * forward
        )
        a, b = xy - cam.pos
        n = np.cross(a, b)
        return n / np.linalg.norm(n)

    # [src:hand-set] Reject nearly parallel rays and require substantial shared visible edge length.
    edges = []
    for a in left:
        for b in right:
            lo = max(a[1], b[1])
            hi = min(a[2], b[2])
            if hi - lo < calib.FINGER_THICK or abs(a[0] - b[0]) > calib.FINGER_THICK:
                continue
            cams = (head[0], side[0])
            ns = np.array([normal(c, l) for c, l in zip(cams, (a, b))])
            mat = ns @ np.column_stack((forward, up))
            if abs(np.linalg.det(mat)) < 0.05:
                continue
            points = []
            for offset in (lo, hi):
                base = hinge + offset * lateral
                rhs = np.array([n @ (c.pos - base) for n, c in zip(ns, cams)])
                depth, z = np.linalg.solve(mat, rhs)
                points.append((depth, z))
            depth, z = np.array(points).T
            if (
                max(abs(z)) > calib.FINGER_THICK / 2
                or np.ptp(depth) > calib.FINGER_THICK / 2
            ):
                continue
            edges.append((hi - lo, depth.mean(), z.mean(), lo, hi))
    if not edges:
        return None
    best = max(edges)
    if any(abs(e[1] - best[1]) > calib.FINGER_THICK / 2 for e in edges):
        return None
    return best


def extent(head, wrist, side, hint):
    region, height, initial_keys, _, initial_rgb, initial_body, prior = hint
    a, b, c = [board.masks(eye, region) for eye in (head, wrist, side)]
    if a is None or b is None or c is None:
        return
    # The fixed eye sees the keys in the same place as the separate side observation used to measure them.
    # [src:hand-set] Overlap, appearance and stationary tabletop checks follow the original two-view retry.
    if np.count_nonzero(a[-1] & initial_keys) < 0.8 * np.count_nonzero(
        a[-1] | initial_keys
    ):
        return
    keep = a[1] & initial_body
    if keep.sum() < 100:
        return
    before = initial_rgb[keep].astype(float)
    now = head[1][keep].astype(float)
    before -= before.mean(0)
    now -= now.mean(0)
    den = np.linalg.norm(before) * np.linalg.norm(now)
    if den == 0 or (before * now).sum() / den < 0.9:
        return
    anchors = board.background(prior, wrist, (np.zeros_like(prior[2]), b[1]))
    if (
        len(anchors) < 3
        or np.median([p[0] for p in anchors]) < 0.5
        or sum(p[0] > 0.5 and p[0] > p[-1] for p in anchors) < 3
    ):
        return
    eyes = [screen.primary_panel(x[:5]) for x in (a, b)]
    if any(e is None for e in eyes):
        return
    fitted = []
    for points in screen.corner_solutions([e[0] for e in eyes], [e[1] for e in eyes]):
        geometry = axes(points, height, eyes)
        if geometry is None:
            continue
        hinge, top, ex, ey, span = geometry
        if ey @ region[2] >= 0:
            continue
        rise = top - hinge
        length = np.linalg.norm(rise)
        observed = dict(hinge=hinge, top=top, ex=ex, ey=ey, half_w=span / 2, L=length)
        detail = board.appearance(head, wrist, a, b, observed)
        if detail is None or detail[2] < 0.5:
            continue
        left = front_lines(head, eyes[0], geometry)
        right = front_lines(side, (c[0], None, c[1], c[-1]), geometry)
        matched = matching_edges(head, side, left, right, geometry)
        if matched is None:
            continue
        depth = matched[1]
        front = hinge[:2] - depth * ey
        # The key field independently locates the interval between the physical front edge and hinge.
        compatible = True
        for cam, mask in ((a[0], a[-1]), (c[0], c[-1])):
            key_depth = (
                -(cam.mask_points_on_plane(mask, height)[:, :2] - hinge[:2]) @ ey
            )
            if not 0 < np.nanmedian(key_depth) < depth:
                compatible = False
        if not compatible:
            continue
        angle = np.arctan2(rise[2], -rise[:2] @ ey)
        observed.update(
            front=front,
            depth=depth,
            deck_z=height,
            yaw=float(np.arctan2(ex[1], ex[0])),
            angle=angle,
            _fixed=True,
        )
        if not screen.V.lid_fit_sane(observed):
            continue
        observed["info"] = {
            "by": "screen corners, keys and front edge",
            "front": front.round(3).tolist(),
            "hinge": hinge.round(3).tolist(),
            "depth": round(depth, 3),
            "angle": round(float(np.degrees(angle)), 1),
            "L": round(length, 3),
            "width": round(span, 3),
        }
        fitted.append(observed)
    if not fitted:
        return
    first = fitted[0]
    if any(
        np.linalg.norm(f["front"] - first["front"]) > calib.FINGER_THICK / 2
        or np.linalg.norm(f["top"] - first["top"]) > calib.FINGER_THICK / 2
        for f in fitted
    ):
        return
    return first
