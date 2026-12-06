"""Locate the keyboard relative to the measured hinge, then measure both faces again if the deck direction is reversed."""

import itertools
import math
import cv2
import numpy as np

from .. import calib, seg
from . import _store_laptop_and_headphones_screen as screen
from . import _store_laptop_and_headphones_see as see


def masks(shot, lid, require_opposite=False):
    cam, rgb, _ = shot
    words = ["laptop", "laptop lid", "laptop screen", "laptop keyboard", "keyboard"]
    res = seg.segmenter().many(rgb, words, 0.1, 30)

    def instances(word):
        return [
            x
            for x in see._cands(res, [word], None, min_area=30, max_area=cam.W * cam.H)[
                :3
            ]
            if x[0] >= 0.5
        ]

    bodies = instances("laptop")
    boards = instances("laptop keyboard")
    panels = instances("laptop screen")
    possible = []
    hinge, ex, ey, width, depth = lid
    for bs, body, _ in bodies:
        for ks, board, _ in boards:
            # A separately named keyboard belongs to the named laptop. The hinge prior bounds both possible sides symmetrically.
            if (body & board).sum() < 0.7 * board.sum():
                continue
            v, u = np.nonzero(board)
            stride = max(1, len(u) // 1024)
            xy = []
            offsets = (
                (-1.0, 0.0, 1.0) if require_opposite else (-3.0, -1.0, 0.0, 1.0, 3.0)
            )
            for z in hinge[2] + np.array(offsets) * calib.FINGER_THICK:
                xyz = (
                    cam.to_plane(u[::stride] + 0.5, v[::stride] + 0.5, z)[:, :2]
                    - hinge[:2]
                )
                xyz = xyz[np.isfinite(xyz).all(1)]
                if len(xyz) < 30:
                    break
                xy.append(xyz)
            if len(xy) != len(offsets):
                continue
            bounded = [
                abs(np.median(a @ ex)) <= 0.5 * width
                and abs(np.median(a @ ey)) <= depth
                for a in xy
            ]
            if not any(bounded) or (require_opposite and not all(bounded)):
                continue
            if (
                require_opposite
                and min(np.quantile(a @ ey, 0.25) for a in xy) <= calib.FINGER_THICK
            ):
                continue
            possible.append((bs * ks, body, board))
    if not possible:
        return None
    possible.sort(key=lambda a: -a[0])
    _, body, board = possible[0]
    if any(
        (board & m).sum() < 0.5 * min(board.sum(), m.sum()) for _, _, m in possible[1:]
    ):
        return None
    return cam, body, bodies, panels, boards, board


def sample_grid(cam, mask, world):
    u, v, z = cam.project(world)
    valid = (z > 0) & (u >= 0) & (u < cam.W) & (v >= 0) & (v < cam.H)
    seen = np.zeros(valid.shape, bool)
    seen[valid] = mask[v[valid].astype(int), u[valid].astype(int)]
    return seen, valid


def mismatch(head, wrist, laptop, prior_wide):
    region = (
        np.asarray(laptop["hinge"]),
        np.asarray(laptop["ex"]),
        np.asarray(laptop["ey"]),
        2 * laptop["half_w"],
        laptop["depth"],
    )
    a = masks(head, region, True)
    if a is None:
        return None
    b = masks(wrist, region)
    if b is None:
        return None
    h, ex, ey, width, depth = region
    # [src:measured] A common horizontal keyboard plane seen by these two cameras. Search on both sides of the old hinge.
    across, along = np.meshgrid(
        np.linspace(-0.75 * width, 0.75 * width, 121),
        np.linspace(-1.25 * depth, 1.25 * depth, 141),
    )
    xy = h[:2] + across[..., None] * ex + along[..., None] * ey
    fits = []
    for z in h[2] + np.linspace(-3.0, 3.0, 49) * calib.FINGER_THICK:
        world = np.dstack((xy, np.full(across.shape, z)))
        left, lv = sample_grid(a[0], a[-1], world)
        right, rv = sample_grid(b[0], b[-1], world)
        both = left & right
        common = lv & rv
        if both.sum() < 150:
            continue
        if (
            min(
                (left & common).sum() / max(1, left.sum()),
                (right & common).sum() / max(1, right.sum()),
            )
            < 0.85
        ):
            continue
        iou = both.sum() / max(1, ((left | right) & common).sum())
        fits.append((iou, z, np.quantile(along[both], 0.25)))
    if not fits:
        return None
    fits.sort(reverse=True)
    score, height, side = fits[0]
    # The board must lie on the unexpected side by a finger even after accounting for its observed width.
    if score < 0.75 or side <= calib.FINGER_THICK:
        return None
    if np.ptp([z for s, z, _ in fits if score - s < 0.03]) > calib.FINGER_THICK:
        return None
    return region, float(height), a[-1], float(score), head[1], a[1], prior_wide


def current(head, wrist, hint):
    region, height, initial_keys, _, initial_rgb, initial_body, prior_wide = hint
    a = masks(head, region, True)
    b = masks(wrist, region, True)
    if a is None or b is None:
        return None
    # The fixed head camera independently checks that the keys have stayed put while the wrist moved.
    if (a[-1] & initial_keys).sum() < 0.80 * (a[-1] | initial_keys).sum():
        return None
    # Fixed head camera: verify that the measured laptop stayed in the same place and the display still has its earlier appearance.
    common = initial_body & a[1]
    if common.sum() < 100:
        return None
    p0 = initial_rgb[common].astype(float)
    p1 = head[1][common].astype(float)
    before = p0 - p0.mean(0)
    now = p1 - p1.mean(0)
    norm = np.sqrt(np.sum(before**2) * np.sum(now**2))
    if norm <= 0 or np.sum(before * now) / norm < 0.90:
        return None
    anchors = background(prior_wide, wrist, (np.zeros_like(prior_wide[2]), b[1]))
    if len(anchors) < 3 or np.median([v[0] for v in anchors]) < 0.5:
        return None
    if sum(c > 0.5 and c > shifted for c, _, _, _, shifted in anchors) < 3:
        return None
    primary = (screen.primary_panel(a[:5]), screen.primary_panel(b[:5]))
    options = [
        primary,
        *itertools.product(
            screen.alternate_panels(a[:5]), screen.alternate_panels(b[:5])
        ),
    ]

    def shapes():
        for x, y in options:
            if x is None or y is None:
                continue
            fit = screen.fit_pair(x, y)
            if fit is not None:
                yield fit, (x, y)
        for x, y in options[1:]:
            for points in screen.partial_rectangles(x, y):
                fit = screen.lid_from_panel(points, (x, y))
                if fit is not None:
                    yield fit, (x, y)

    for fit, faces in shapes():
        if fit["ey"] @ region[2] >= 0:
            continue
        rgb_fit = appearance(head, wrist, a, b, fit)
        if rgb_fit is None or rgb_fit[2] < 0.5:
            continue
        top = fit["top"]
        rise = top - fit["hinge"]
        if rise[2] <= calib.FINGER_THICK:
            continue
        # [src:measured] The upright display's plane intersects the earlier triangulated key surface at the hinge.
        hinge = top + (height - top[2]) * rise / rise[2]
        deck = screen.deck_front(
            faces, hinge, fit["ex"], fit["ey"], 2.0 * fit["half_w"]
        )
        if deck is None:
            continue
        ex, ey, depth = deck
        if ey @ region[2] >= 0:
            continue
        rise = top - hinge
        front = hinge[:2] - depth * ey
        result = dict(
            fit,
            front=front,
            ex=ex,
            ey=ey,
            hinge=hinge,
            depth=depth,
            deck_z=height,
            L=float(np.linalg.norm(rise)),
            yaw=math.atan2(ex[1], ex[0]),
            angle=math.atan2(rise[2], -rise[:2] @ ey),
            _fixed=True,
        )
        if see.lid_fit_sane(result):
            result["info"] = dict(
                fit["info"],
                front=np.round(front, 3).tolist(),
                hinge=np.round(hinge[:2], 3).tolist(),
                deck=round(height - calib.TABLE_Z, 3),
                depth=round(depth, 3),
                L=round(result["L"], 3),
                yaw=round(math.degrees(result["yaw"]), 1),
            )
            return result
    return None


def verify(head, left, masks, geometry):
    _, h, t, ex, width, length = geometry
    d = (t - h) / length
    xs, ys = np.meshgrid(np.linspace(-0.43, 0.43, 31), np.linspace(0.1, 0.9, 23))
    x, y = xs.ravel(), ys.ravel()
    world = h + width * x[:, None] * ex + length * y[:, None] * d
    valid = np.ones(len(x), bool)
    colors = []
    for (cam, rgb, hidden), names in ((head, masks["head"]), (left, masks["left"])):
        u, v, z = cam.project(world)
        ix = np.floor(u).astype(int)
        iy = np.floor(v).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < cam.W) & (iy < cam.H) & (z > 0)
        visible = np.flatnonzero(inside)
        if not len(visible) or not len(names):
            return
        active = names[np.argmax([m[iy[visible], ix[visible]].sum() for m in names])]
        inside[visible] &= (
            active[iy[visible], ix[visible]] & ~hidden[iy[visible], ix[visible]]
        )
        valid &= inside
        samples = cv2.remap(
            rgb,
            (u - 0.5).astype("float32")[None],
            (v - 0.5).astype("float32")[None],
            cv2.INTER_LINEAR,
        )[0]
        colors.append(samples.astype(float))
    if valid.sum() < 40:
        return
    # A few differently located textured regions must agree. Constant screens cannot verify a metric plane.
    tile = np.clip(((x + 0.5) * 4).astype(int), 0, 3) + 4 * np.clip(
        (y * 4).astype(int), 0, 3
    )
    scores = []
    for k in set(tile[valid]):
        choose = valid & (tile == k)
        if choose.sum() < 12:
            continue
        a, b = (col[choose] for col in colors)
        a -= a.mean(0)
        b -= b.mean(0)
        sa = np.linalg.norm(a, axis=0)
        sb = np.linalg.norm(b, axis=0)
        good = (sa > 5 * np.sqrt(len(a))) & (sb > 5 * np.sqrt(len(a)))
        if good.any():
            scores.append(
                float(np.mean(((a * b).sum(0) / (sa * sb).clip(1.0e-9))[good]))
            )
    if len(scores) >= 3:
        return len(scores), float(np.median(scores)), float(np.quantile(scores, 0.25))


def appearance(head, wrist, a, b, fit):
    h = fit["hinge"]
    t = fit["top"]
    ex = np.r_[fit["ex"], 0.0]
    # The rectangle is on the selected display, whose texture can independently verify a two-camera correspondence.
    geometry = (None, h, t, ex, 2 * fit["half_w"], fit["L"])
    return verify(
        head,
        wrist,
        {"head": [m for _, m, _ in a[3]], "left": [m for _, m, _ in b[3]]},
        geometry,
    )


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
