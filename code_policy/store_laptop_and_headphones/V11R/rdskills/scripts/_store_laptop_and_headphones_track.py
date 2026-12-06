"""Track the open laptop in the fixed head camera while the supporting gripper goes in."""
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from .. import calib
from . import _store_laptop_and_headphones_surround as surround


def image_pairs(old, new, mask, hidden):
    pairs = []
    # [src:hand-set] local corner tracking with a forward/backward check in pixels
    start = cv2.goodFeaturesToTrack(old, 160, .01, 3, mask=mask)
    if start is not None:
        flow = dict(winSize=(15, 15), maxLevel=3)
        end, ok, error = cv2.calcOpticalFlowPyrLK(old, new, start, None, **flow)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(new, old, end, None, **flow)
        good = (ok[:, 0] & ok_back[:, 0]).astype(bool)
        good &= (np.linalg.norm(start[:, 0] - back[:, 0], axis=1) < 1.) & (error[:, 0] < 20.)
        pairs.extend(zip(start[:, 0][good], end[:, 0][good]))

    # [src:hand-set] reciprocal SIFT matches cover larger moves and rotations within one observed object width
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    region = ((dist < math.sqrt(mask.sum())) & ~hidden).astype(np.uint8)
    sift = cv2.SIFT_create(nfeatures=800, contrastThreshold=.012)
    kp, desc = sift.detectAndCompute(old, mask)
    kq, other = sift.detectAndCompute(new, region)
    if desc is not None and other is not None and min(len(desc), len(other)) >= 2:
        matcher = cv2.BFMatcher()
        reverse = matcher.match(other, desc)
        for first, second in matcher.knnMatch(desc, other, k=2):
            if first.distance < .82 * second.distance and reverse[first.trainIdx].trainIdx == first.queryIdx:
                pairs.append((kp[first.queryIdx].pt, kq[first.trainIdx].pt))
    if not pairs:
        return None
    a, b = np.asarray(pairs).transpose(1, 0, 2)
    x, y = np.rint(b).astype(int).T
    h, w = mask.shape
    visible = (0 <= x) & (x < w) & (0 <= y) & (y < h) & ~hidden[y.clip(0, h-1), x.clip(0, w-1)]
    a, b = a[visible], b[visible]
    # [src:hand-set] count coincident features from the two matchers once
    _, unique = np.unique(np.rint(a / 2).astype(int), axis=0, return_index=True)
    return a[unique] + .5, b[unique] + .5  # [src:calib] pixel centres


def reference_points(cam, pixels, lid):
    hinge = np.asarray(lid["hinge"], float)
    ex, ey = np.r_[lid["ex"], 0.], np.r_[lid["ey"], 0.]
    along = -ey * math.cos(lid["angle"]) + np.array([0., 0., math.sin(lid["angle"])])
    rays = cam.rays(*pixels.T)
    points = np.full((len(pixels), 3), np.nan)
    nearest = np.full(len(pixels), np.inf)
    for direction, length in ((-ey, lid["depth"]), (along, lid["L"])):
        normal = np.cross(ex, direction)
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = ((hinge - cam.pos) @ normal) / (rays @ normal)
            hit = cam.pos + rays * distance[:, None]
            local = hit - hinge
            across, inward = local @ ex, local @ direction
        visible = (distance > 0.) & (distance < nearest)
        visible &= (np.abs(across) <= lid["half_w"]) & (inward >= 0.) & (inward <= length)
        points[visible], nearest[visible] = hit[visible], distance[visible]
    return points


def turn(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def track(cam, old_rgb, new_rgb, body, old_robot, new_robot, lid):
    old, new = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in (old_rgb, new_rgb))
    # [src:hand-set] avoid boundary pixels of the original whole-laptop recognition
    mask = cv2.erode((body & ~old_robot).astype(np.uint8), np.ones((3, 3), np.uint8))
    pairs = image_pairs(old, new, mask, new_robot)
    if pairs is None:
        return None
    points = reference_points(cam, pairs[0], lid)
    valid = np.isfinite(points).all(axis=1)
    points, uv = points[valid], pairs[1][valid]
    if len(points) < 8:  # [src:hand-set] support the four pose parameters with redundant point pairs
        return None
    hinge = np.asarray(lid["hinge"])

    def residual(params, xyz, target):
        moved = xyz.copy()
        moved[:, :2] = (xyz[:, :2] - hinge[:2]) @ turn(params[3]).T + hinge[:2]
        x, y, _ = cam.project(moved + params[:3])
        return (np.column_stack((x, y)) - target).ravel()

    # [src:hand-set] numerical scales in m and rad, robust loss in pixels
    options = dict(x_scale=[.03, .03, .015, .15], loss="soft_l1", f_scale=1., max_nfev=30)
    fit = least_squares(residual, np.zeros(4), args=(points, uv), **options)
    error = np.linalg.norm(residual(fit.x, points, uv).reshape(-1, 2), axis=1)
    inliers = error < 2.5  # [src:hand-set] maximum error in the second image, in pixels
    if inliers.sum() < 8 or inliers.mean() < .6:
        return None
    # [src:hand-set] the observations must span a quarter of the measured width of the base
    if np.ptp(points[inliers, :2] @ lid["ex"]) < .5 * lid["half_w"]:
        return None
    fit = least_squares(residual, fit.x, args=(points[inliers], uv[inliers]), **options)
    # [src:calib] This plan corrects horizontal rigid motion. A higher or tilted notebook needs a new
    # 3D profile. Verify independently supported features on the screen and on the keyboard away from the hinge.
    if abs(fit.x[2]) > calib.FINGER_THICK / 2:
        return None
    local = points[inliers] - hinge
    deck = np.isclose(local[:, 2], 0.) & (-(local[:, :2] @ lid["ey"]) > calib.FINGER_THICK)
    screen = local[:, 2] > calib.FINGER_THICK
    for surface in (deck, screen):
        # [src:model] Three non-collinear points witness a surface. Resolve extent wider than a physical finger.
        group = local[surface]
        if len(group) < 3 or np.linalg.matrix_rank(group - group.mean(axis=0)) < 2:
            return None
        if np.ptp(group[:, :2] @ lid["ex"]) <= calib.FINGER_THICK:
            return None
    shift, yaw = fit.x[:2], fit.x[3]
    # [src:calib] a shift below a finger thickness stays within the approach clearance; bound association to the observed base
    if not calib.FINGER_THICK < np.linalg.norm(shift) < lid["depth"]:
        return None
    rotation = turn(yaw)
    revised = dict(lid)
    for name in ("front", "hinge", "top"):
        if lid.get(name) is not None:
            p = np.array(lid[name], dtype=float, copy=True)
            p[:2] = rotation @ (p[:2] - hinge[:2]) + hinge[:2] + shift
            revised[name] = p
    for name in ("ex", "ey"):
        revised[name] = rotation @ lid[name]
    revised["yaw"] = math.atan2(revised["ex"][1], revised["ex"][0])
    revised["info"] = dict(lid.get("info", {}), front=revised["front"].round(3).tolist(),
                           hinge=revised["hinge"][:2].round(3).tolist(), yaw=round(math.degrees(revised["yaw"]), 1))
    return revised, dict(shift=shift.round(4).tolist(), yaw=round(math.degrees(yaw), 1), matches=int(inliers.sum()))



def checked(cam, opening, lap_mask, hidden, entering, held, lid):
    """Track to each actual settled image from the recognized opening image, in the fixed calibrated head."""
    first = track(cam, opening, entering[0], lap_mask, hidden, entering[1], lid)
    if first is None:
        return None
    second = track(cam, opening, held[0], lap_mask, hidden, held[1], lid)
    if second is None:
        return None
    # [src:calib] Repeat the position of the selected body's front edge, hinge, and screen edge
    # to within half a finger thickness after the supporting gripper closes.
    if any(np.linalg.norm(first[0][key] - second[0][key]) > calib.FINGER_THICK / 2
           for key in ("front", "hinge", "top")):
        return None
    for rgb, hidden_now in (entering, held):
        if not surround.same_scene(cam, opening, rgb, lap_mask, hidden, hidden_now, lid):
            return None
    return second
