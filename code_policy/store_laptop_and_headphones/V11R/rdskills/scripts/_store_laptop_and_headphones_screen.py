"""Measure an open screen from its two named image masks and the calibrated cameras."""
import math

import cv2
import numpy as np

from .. import calib, objects, seg
from ..cameras import triangulate
from . import _store_laptop_and_headphones_see as V


def four_corners(mask, allow_occlusion=False):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    perimeter = cv2.arcLength(hull, True)
    # [src:hand-set] polygon simplification tolerances as fractions of the observed boundary
    for fraction in (.01, .02, .035):
        poly = cv2.approxPolyDP(hull, fraction * perimeter, True).reshape(-1, 2)
        if len(poly) != 4:
            continue
        covered = np.zeros(mask.shape, np.uint8)
        cv2.fillConvexPoly(covered, poly, 1)
        # [src:hand-set] reject an occluded or nonrectangular silhouette with little support for its corners
        filled = np.count_nonzero(covered & mask) >= .8 * np.count_nonzero(covered | mask)
        if filled or (allow_occlusion and three_sides_visible(mask, poly)):
            return poly.astype(float) + .5  # [src:calib] camera rays pass through pixel centres
    return None


def three_sides_visible(mask, polygon):
    # [src:hand-set] allow two pixels of simplification error when sampling each outline edge
    support = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    fractions = np.linspace(0., 1., 41)  # [src:hand-set] uniform sampling along each measured edge
    visible = 0
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        pixels = np.rint(start + fractions[:, None] * (end - start)).astype(int)
        # [src:hand-set] require direct pixel support along most of a side
        visible += int(support[pixels[:, 1], pixels[:, 0]].mean() >= .75)
    # [src:common-sense] three connected rectangle sides locate all four corners
    return visible >= 3


def corner_solutions(cams, quads):
    matches = []
    for order in (quads[1], quads[1][::-1]):
        for shift in range(4):
            second = np.roll(order, shift, axis=0)
            try:
                points = np.array([triangulate(cams, pair)[0] for pair in zip(quads[0], second)])
            except np.linalg.LinAlgError:
                continue
            error = 0.
            for cam, corners in zip(cams, (quads[0], second)):
                u, v, depth = cam.project(points)
                if not np.isfinite(points).all() or min(depth) <= 0.:
                    error = math.inf
                    break
                span = min(np.linalg.norm(np.roll(corners, 1, axis=0) - corners, axis=1))
                if span <= 0.:
                    error = math.inf
                    break
                error = max(error, max(np.linalg.norm(np.column_stack((u, v)) - corners, axis=1)) / span)
            # [src:hand-set] reject corner pairs that disagree by more than a small fraction of the shorter image edge
            if error <= .08:
                matches.append((error, points))
    return [points for _, points in sorted(matches, key=lambda entry: entry[0])]


def named_parts(shot, region_points, prompts, *, partial_region=False, close=False):
    cam, rgb, self_mask = shot
    # [src:common-sense] the screen and keyboard belong to the named laptop
    texts = list(dict.fromkeys([*prompts, "laptop screen", "laptop keyboard"]))
    predictions = seg.segmenter().many(rgb, texts)
    # [src:calib] a close wrist shot can fill the image with the named laptop.
    sizes = {"max_area": self_mask.size} if close else {}
    bodies = V._cands(predictions, prompts, self_mask, **sizes)
    region = objects.cone_region(cam, region_points, rgb.shape)
    index, _ = objects.associate(bodies, region)
    if index is None and partial_region:
        # [src:hand-set] if the current hull only covers part of the laptop, apply the usual majority containment in reverse
        index, _ = objects.associate(bodies, region, min_inside=0., min_cover=.7)
    if index is None:
        return None
    panels = V._cands(predictions, ["laptop screen"], self_mask, **sizes)
    keyboards = V._cands(predictions, ["laptop keyboard"], self_mask, **sizes)
    return cam, bodies[index][1], bodies, panels, keyboards


def distinct_parts(panel, keyboard):
    # [src:common-sense] the exposed keyboard and display occupy different faces of the laptop
    return keyboard is None or (panel & keyboard).sum() <= .5 * min(panel.sum(), keyboard.sum())


def primary_panel(parts):
    if parts is None:
        return None
    cam, body, _, panels, keyboards = parts
    i, _ = objects.associate(panels, body)
    if i is None:
        return None
    panel = panels[i][1]
    j, _ = objects.associate(keyboards, body)
    keyboard = keyboards[j][1] if j is not None else None
    corners = four_corners(panel)
    if corners is None or not distinct_parts(panel, keyboard):
        return None
    return cam, corners, body, keyboard


def alternate_panels(parts):
    if parts is None:
        return
    cam, anchor, bodies, panels, keyboards = parts
    # [src:hand-set] use the same majority-inside test as the object association in the normal view
    inside = .7
    for _, keyboard, _ in keyboards:
        if (keyboard & anchor).sum() < inside * keyboard.sum():
            continue
        for _, panel, _ in panels:
            if not distinct_parts(panel, keyboard):
                continue
            corners = four_corners(panel, allow_occlusion=True)
            if corners is None:
                continue
            compatible = [mask for _, mask, _ in bodies if (mask & panel).sum() >= inside * panel.sum()
                          and (mask & keyboard).sum() >= inside * keyboard.sum()]
            if compatible:
                # A whole laptop mask must contain these two distinct named parts in this image.
                body = min(compatible, key=np.count_nonzero)
                yield cam, corners, body, keyboard


def deck_front(observations, hinge, ex, ey, width):
    keyboard_y = []
    for cam, _, _, keyboard in observations:
        if keyboard is not None:
            pixels = cam.mask_points_on_plane(keyboard, hinge[2])
            along = (pixels[:, :2] - hinge[:2]) @ ey
            along = along[np.isfinite(along)]
            if len(along):
                keyboard_y.append(float(np.median(along)))
    if not keyboard_y or min(keyboard_y) * max(keyboard_y) <= 0.:
        return None
    if np.median(keyboard_y) > 0.:
        ex, ey = -ex, -ey
    depths = []
    for cam, _, body, _ in observations:
        xy = cam.mask_points_on_plane(body, hinge[2])[:, :2] - hinge[:2]
        xy = xy[np.isfinite(xy).all(1)]
        # [src:measured] read the deck front across the middle half of the observed hinge span
        strip = xy[abs(xy @ ex) < width / 4]
        ahead = -(strip @ ey)
        ahead = ahead[ahead > 0.]
        if not len(ahead):
            return None
        depths.append(float(np.percentile(ahead, 99)))  # [src:measured] robust silhouette extent
    depth = min(depths)
    # The key field must lie between the hinge and the agreed front edge. Two views must support that edge.
    if max(abs(v) for v in keyboard_y) >= depth or max(depths) - depth > .25 * depth:  # [src:hand-set] silhouette agreement within a quarter of the measured deck depth
        return None
    return ex, ey, depth


def lid_from_panel(points, observations):
    low = np.argsort(points[:, 2])[:2]
    if (low[0] - low[1]) % 4 == 2:
        return None  # the lower edge must join neighbouring corners
    high = np.argsort(points[:, 2])[2:]
    bottom, top = points[low], points[high]
    hinge = bottom.mean(axis=0)
    rise = top.mean(axis=0) - hinge
    edge = bottom[1] - bottom[0]
    width = np.linalg.norm(edge[:2])
    height = np.linalg.norm(rise)
    # [src:hand-set] reject a skew or tilted quadrilateral before treating its lower edge as a horizontal hinge
    if min(width, height) <= 0. or abs(edge[2]) > .15 * width or abs(np.linalg.norm(top[1]-top[0])-width) > .2 * width:
        return None
    ex = edge[:2] / width
    if abs(rise[:2] @ ex) > .15 * height:  # [src:hand-set] the side of a screen runs across its hinge
        return None
    ey = np.array([-ex[1], ex[0]])
    deck = deck_front(observations, hinge, ex, ey, width)
    if deck is None:
        return None
    ex, ey, depth = deck
    front = hinge[:2] - depth * ey
    angle = math.atan2(rise[2], -float(rise[:2] @ ey))
    yaw = math.atan2(ex[1], ex[0])
    lid = dict(yaw=yaw, ex=ex, ey=ey, deck_z=hinge[2], front=front, hinge=hinge,
               depth=depth, angle=angle, L=height, half_w=width/2, top=top.mean(axis=0))
    if not V.lid_fit_sane(lid):
        return None
    # The triangulated hinge and screen edge are metric. The original offsets were measured for hull-only profiles.
    lid["_fixed"] = True
    lid["info"] = dict(yaw=round(math.degrees(yaw),1), deck=round(hinge[2]-calib.TABLE_Z,3),
                       front=front.round(3).tolist(), hinge=hinge[:2].round(3).tolist(),
                       depth=round(depth,3), angle=round(math.degrees(angle),1), L=round(height,3),
                       w=round(width,3), top_z=round(top[:,2].mean()-calib.TABLE_Z,3))
    return lid


def fit_pair(first, other):
    if first is None or other is None:
        return None
    observations = (first, other)
    for points in corner_solutions([v[0] for v in observations], [v[1] for v in observations]):
        lid = lid_from_panel(points, observations)
        if lid is not None:
            return lid
    return None


def measure(wrist, other_shots, est, prompts, *, close=False):
    first_parts = named_parts(wrist, est.points, prompts, close=close)
    if first_parts is None:
        return None
    first = primary_panel(first_parts)
    references = []
    for shot in other_shots:
        parts = named_parts(shot, est.points, prompts, close=close)
        candidate = fit_pair(first, primary_panel(parts))
        if candidate is not None:
            return candidate
        if parts is not None:
            references.append(parts)
    alternatives = list(alternate_panels(first_parts))
    if alternatives:
        for parts in references:
            for other in alternate_panels(parts):
                for view in alternatives:
                    candidate = fit_pair(view, other)
                    if candidate is not None:
                        return candidate
    return None


def partial_rectangles(first, second):
    """Match three corners in stereo. The reconstructed fourth must be seen in at least one image."""
    cameras = (first[0], second[0])
    fits = []
    for winding in (second[1], second[1][::-1]):
        for shift in range(4):
            quads = (first[1], np.roll(winding, shift, axis=0))
            try:
                points = np.array([triangulate(cameras, pair)[0] for pair in zip(*quads)])
            except np.linalg.LinAlgError:
                continue
            for missing in range(4):
                rectangle = points.copy()
                rectangle[missing] = points[(missing - 1) % 4] + points[(missing + 1) % 4] - points[(missing + 2) % 4]
                if not np.isfinite(rectangle).all():
                    continue
                side = rectangle[1] - rectangle[0]
                end = rectangle[3] - rectangle[0]
                if abs(side @ end) > .18 * np.linalg.norm(side) * np.linalg.norm(end):  # [src:hand-set] near-perpendicular rectangle edges
                    continue
                strong = np.arange(4) != missing
                errors = []
                for cam, corners in zip(cameras, quads):
                    u, v, depth = cam.project(rectangle)
                    span = min(np.linalg.norm(np.roll(corners, 1, axis=0) - corners, axis=1))
                    if min(depth) <= 0. or span <= 0.:
                        break
                    errors.append(np.linalg.norm(np.column_stack((u, v)) - corners, axis=1) / span)
                if len(errors) == 2:
                    error = max(max(np.max(e[strong]) for e in errors), min(e[missing] for e in errors))
                    if error <= .08:  # [src:hand-set] same reprojection bound as a fully measured screen
                        fits.append((error, rectangle))
    return [rect for _, rect in sorted(fits, key=lambda item: item[0])]


def recover_current(wrist, head, est, prompts, *, close=False):
    """After a push, verify the current pair of named parts before planning any further movement."""
    parts = [named_parts(shot, est.points, prompts, partial_region=True, close=close) for shot in (wrist, head)]
    first, second = (list(alternate_panels(v)) for v in parts)
    pairs = [(a, b) for a in first for b in second]
    for a, b in pairs:
        lid = fit_pair(a, b)
        if lid is not None:
            return lid
    for a, b in pairs:
        for points in partial_rectangles(a, b):
            lid = lid_from_panel(points, (a, b))
            if lid is not None:
                return lid
    return None
