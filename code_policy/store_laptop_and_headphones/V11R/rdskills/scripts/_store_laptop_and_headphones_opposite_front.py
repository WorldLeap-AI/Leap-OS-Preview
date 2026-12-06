"""Locate the front lip when a different camera sees each end of the closed cover."""
from itertools import product

import numpy as np

from .. import calib
from ..cameras import triangulate
from . import _store_laptop_and_headphones_printed as printed

panel = printed.panel
THICK = calib.FINGER_THICK


def colours(view, points):
    camera, rgb, robot = view
    u, v, depth = camera.project(points)
    x = np.clip(np.floor(u).astype(int), 0, camera.W - 1)
    y = np.clip(np.floor(v).astype(int), 0, camera.H - 1)
    visible = (depth > 0) & (u >= 1) & (u < camera.W - 1) & (v >= 1) & (v < camera.H - 1)
    return rgb[y, x].astype(float), visible & ~robot[y, x]


def front_contrast(view, mark, corner, across, forward, width):
    # [src:calib] Compare the colour of the plate around its mark with samples half a finger inside and outside the lip.
    # [src:hand-set] Sample the ring in 24 directions. Allow local colour variation or twelve digital levels.
    angles = np.arange(24) * np.pi / 12
    ring = mark + THICK * (np.cos(angles)[:, None] * across + np.sin(angles)[:, None] * forward)
    rgb, visible = colours(view, ring)
    if visible.sum() < 10:
        return None
    face = np.median(rgb[visible], axis=0)
    tolerance = np.maximum(12., 3 * np.median(abs(rgb[visible] - face), axis=0))

    # [src:hand-set] Require colour transitions on both halves of a short segment at this end of the proposed lip.
    line = corner + np.linspace(.6 * THICK, min(width / 3, 4 * THICK), 25)[:, None] * across
    inside, seen_inside = colours(view, line + .5 * THICK * forward)
    outside, seen_outside = colours(view, line - .5 * THICK * forward)
    change = np.linalg.norm(outside - face, axis=1) - np.linalg.norm(inside - face, axis=1)
    edges = seen_inside & seen_outside & (np.abs(inside - face) < tolerance).all(1) & (change > 12)
    if any(part.mean() <= .65 for part in np.array_split(edges, 2)):
        return None

    # [src:hand-set] Refine the edge using two rectified image cells on either side. At least eight comparisons must remain.
    inside, seen_inside = colours(view, line + 2 * panel.SCALE * forward)
    outside, seen_outside = colours(view, line - 2 * panel.SCALE * forward)
    usable = edges & seen_inside & seen_outside
    if usable.sum() < 8:
        return None
    contrast = np.linalg.norm(outside[usable] - face, axis=1) - np.linalg.norm(inside[usable] - face, axis=1)
    return float(np.median(contrast))


def two_ends(views, lap, mark):
    _, common = panel.edges(views, lap, mark)
    # [src:calib] Each long side must be observed by both cameras over two finger thicknesses.
    # [src:hand-set] Side normals must face opposite ways with at least .9 axial alignment.
    sides = [
        [edge for edge in common if sign * edge[0][0] > .9 and edge[2] * panel.SCALE > 2 * THICK]
        for sign in (1, -1)
    ]
    basis = np.stack((lap['ex'], lap['ey']))
    solutions = []
    for left, right in product(*sides):
        normals = np.stack((left[0] @ basis, right[0] @ basis))
        across = normals[0] - normals[1]
        across /= np.linalg.norm(across)
        ex = np.r_[across, 0.]
        ey = np.r_[-across[1], across[0], 0.]
        if ey[:2] @ lap['ey'] < 0:
            ey = -ey
        width = (left[1] + right[1]) * panel.SCALE
        # [src:hand-set] Bound the search by the earlier visible outline and reject strongly convergent sides.
        if not .6 * lap['width'] <= width <= 1.5 * lap['width'] or max(abs(normals @ ey[:2])) * width > THICK:
            continue
        # [src:hand-set] Search the nearer side of the printed face on the same spatial grid as the rectified images.
        depths = np.arange(.22 * lap['depth'], .80 * lap['depth'], panel.SCALE)
        if not depths.size:
            continue
        ends = []
        for edge, normal in zip((left, right), normals):
            constraints = np.stack((np.full(depths.shape, -edge[1] * panel.SCALE), -depths))
            xy = np.linalg.solve(np.stack((normal, ey[:2])), constraints).T
            ends.append(mark + np.column_stack((xy, np.zeros_like(depths))))
        for first, second in ((0, 1), (1, 0)):
            matched = []
            for distance, a, b in zip(depths, *ends):
                near = front_contrast(views[first], mark, a, ex, ey, width)
                if near is None or near <= 12:
                    continue
                far = front_contrast(views[second], mark, b, -ex, ey, width)
                if far is not None and far > 12:
                    matched.append((min(near, far), distance, a, b))
            # [src:calib] A competing edge a finger thickness away makes this assignment ambiguous.
            if matched and max(m[1] for m in matched) - min(m[1] for m in matched) <= THICK:
                best = max(matched, key=lambda m: m[0])
                solutions.append(best[2:])
    return solutions


def locate(views, lap):
    if lap.get('open') or lap.get('front') is None:
        return None
    head, wrist = views
    head_marks = panel.marks(head, lap)
    if not head_marks:
        return None
    wrist_marks = panel.marks(wrist, lap)
    solutions = []
    for a, b in product(head_marks, wrist_marks):
        if a[1] != b[1]:
            continue
        try:
            point, error = triangulate((head[0], wrist[0]), (a[0], b[0]))
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(point).all() or not np.isfinite(error):
            continue
        # [src:calib] The two viewing rays must agree to one eighth of a finger thickness.
        # [src:measured] Restrict this print to the neighbourhood of the previously observed deck.
        if error > THICK / 8 or abs(point[2] - lap['z_top']) > lap['depth'] / 2:
            continue
        if np.linalg.norm(point[:2] - lap['centre']) > lap['depth'] / 2:
            continue
        hit = printed.evidence(head, wrist, a, point[2])
        # [src:hand-set] Reuse the printed-cover overlap and visible-area tests. Require the unshifted print to win.
        if hit is None or not hit[0] or hit[1] <= 1 / 3 or min(hit[2:4]) <= .5:
            continue
        axes = (lap['ex'], -lap['ex'], lap['ey'], -lap['ey'])
        shifted = [printed.evidence(head, wrist, a, point[2], axis * THICK) for axis in axes]
        if any(other is None or other[1] >= hit[1] for other in shifted):
            continue
        solutions.extend(two_ends(views, lap, point))
    if not solutions:
        return None
    ends = np.asarray(solutions)
    # [src:calib] All visible pairs must agree within half a finger thickness at both ends.
    if np.max(np.linalg.norm(np.ptp(ends, axis=0), axis=1)) > THICK / 2:
        return None
    a, b = np.median(ends, axis=0)
    front = (a + b) / 2
    ex = (b[:2] - a[:2]) / np.linalg.norm(b[:2] - a[:2])
    ey = np.array([-ex[1], ex[0]])
    if ey @ lap['ey'] < 0:
        ey = -ey
    if ex @ lap['ex'] < 0:
        ex = -ex
    # [src:measured] The existing shallow approach aims twelve millimetres inside the previous front.
    # [src:calib] Keep that approach when it still enters the plate and its height is within a finger thickness.
    first_bite = lap['front'] + .012 * lap['ey']
    if (first_bite - front[:2]) @ ey >= 0 and abs(lap['z_top'] - front[2]) <= THICK:
        return None
    # [src:measured] Only the front and the two long sides were measured here. Carry the earlier measured depth forward.
    back = np.r_[ey * lap['depth'], 0.]
    region = np.stack((a, b, b + back, a + back))
    observed = dict(lap, front=front[:2], ex=ex, ey=ey, width=float(np.linalg.norm(b-a)),
                    centre=front[:2] + back[:2] / 2, z_top=float(front[2]), measured_cover_top=float(front[2]))
    return observed, region
