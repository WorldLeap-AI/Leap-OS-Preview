"""Verify screen texture in a third eye, then verify that both independently visible faces stayed in place."""

import cv2
import numpy as np
from .. import calib
from . import _store_laptop_and_headphones_surface_stereo as stereo


def reference(shot, screen):
    rgb = shot[1]
    return stereo.features(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), screen)


def evidence(head, left, a, b, lid):
    match = stereo.matched(a, b)
    if match is None:
        return None
    u, v = match
    cam = head[0]
    wc = left[0]
    hinge = lid["hinge"]
    rise = (lid["top"] - hinge) / lid["L"]
    ex = np.r_[lid["ex"], 0]
    normal = np.cross(ex, rise)
    xyz = stereo.intersections(cam, u[:, 0], u[:, 1], hinge, normal)
    x, y, d = wc.project(xyz)
    error = np.linalg.norm(v - np.c_[x, y], axis=1)
    xy = xyz - hinge
    across = xy @ ex
    up = xy @ rise
    use = (d > 0) & (abs(across) <= lid["half_w"]) & (up >= 0) & (up <= lid["L"])
    # [src:hand-set] Reject sparse repeated matches. A correct measured plane must predict an independent pixel location to two pixels.
    good = use & (error < 2)
    if not good.any():
        return int(use.sum()), 0, None, None, None
    _, idx = np.unique(u[good].round().astype(int), axis=0, return_index=True)
    kept = np.flatnonzero(good)[idx]
    return (
        int(use.sum()),
        len(kept),
        float(np.ptp(across[kept]) / (2 * lid["half_w"])),
        float(np.ptp(up[kept]) / lid["L"]),
        float(np.median(error[use])),
    )


def visible(screen):
    return bool(
        screen
        and screen[1] >= 6
        and screen[2] > 0.25
        and screen[3] > 0.25
        and screen[4] < 2
    )


def stationary(before, current, old_mask, new_mask, c, n):
    cam, rgb, robot = before
    active = old_mask & ~robot & ~current[2]
    # [src:hand-set] Comparable named support in both images, with visible corners in separated image regions.
    if active.sum() < 40 or (active & new_mask).sum() < 0.8 * active.sum():
        return False
    mask = cv2.erode((active & new_mask).astype(np.uint8), np.ones((3, 3), np.uint8))
    x, y, w, h = cv2.boundingRect(mask)
    if w < 4 or h < 4:
        return False
    # Crop the same fixed-camera region, leaving space for the forward/backward test.
    x0 = max(0, x - 12)
    y0 = max(0, y - 12)
    roi = np.s_[y0 : y + h + 12, x0 : x + w + 12]
    a = cv2.cvtColor(rgb[roi], cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(current[1][roi], cv2.COLOR_RGB2GRAY)
    corners = cv2.goodFeaturesToTrack(a, 100, 0.01, 3, mask=mask[roi])
    if corners is None or len(corners) < 8:
        return False
    options = dict(winSize=(9, 9), maxLevel=2)
    later, ok, error = cv2.calcOpticalFlowPyrLK(a, b, corners, None, **options)
    if later is None or ok is None:
        return False
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, later, None, **options)
    if back is None or reverse is None:
        return False
    keep = (
        (ok[:, 0] & reverse[:, 0]).astype(bool)
        & (error[:, 0] < 18)
        & (np.linalg.norm(corners[:, 0] - back[:, 0], axis=1) < 0.7)
    )
    if keep.sum() < max(8, 0.45 * len(corners)):
        return False
    offset = np.array([x0 + 0.5, y0 + 0.5])
    uv0 = corners[:, 0] + offset
    uv = later[:, 0] + offset
    a0 = stereo.intersections(cam, uv0[:, 0], uv0[:, 1], c, n)
    a1 = stereo.intersections(cam, uv[:, 0], uv[:, 1], c, n)
    d = np.linalg.norm(a0 - a1, axis=1)
    # [src:calib] A current point must remain within a quarter of a finger of its old location on the measured plane.
    stable = keep & (d < calib.FINGER_THICK / 4)
    if stable.sum() < max(8, 0.8 * keep.sum()):
        return False
    mid = (uv0.max(0) + uv0.min(0)) / 2
    return len(np.unique(uv0[stable] > mid, axis=0)) >= 3


def checked(head, left, right, current, selected):
    masks = [stereo.named(s) for s in (head, left, right, current)]
    return with_masks(head, left, right, current, selected, masks)


def with_masks(head, left, right, current, selected, masks):
    if any(p is None for p in masks):
        return None
    hp, lp, rp, now = masks
    if (selected & hp[2]).sum() < 0.6 * (selected | hp[2]).sum():
        return None
    result = stereo.geometry((head, right), (hp, rp), third=(left, lp[2]))
    if result is None:
        return None
    independent = evidence(
        head, left, reference(head, hp[0]), reference(left, lp[0]), result
    )
    # [src:hand-set] Independent display matches predict visible points in both dimensions of the third camera.
    if not visible(independent):
        return None
    direction = (result["top"] - result["hinge"]) / result["L"]
    normal = np.cross(np.r_[result["ex"], 0.0], direction)
    for j, n in ((0, normal), (1, np.array([0.0, 0.0, 1.0]))):
        if not stationary(head, current, hp[j], now[j], result["hinge"], n):
            return None
    result["info"]["third_matches"] = independent[1]
    return result
