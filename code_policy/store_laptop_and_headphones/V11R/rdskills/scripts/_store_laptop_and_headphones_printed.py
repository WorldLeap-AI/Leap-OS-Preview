"""印记中心附近的可见油墨和材料对比；两眼标定同时核对有印记的平面和它周围的颜色。"""

import cv2
import numpy as np
from .. import calib
from . import _store_laptop_and_headphones_panel as panel


def project(shot, pts):
    cam, rgb, hidden = shot
    u, v, d = cam.project(pts)
    uv = ((u - 0.5).astype("float32"), (v - 0.5).astype("float32"))
    return cv2.remap(rgb, *uv, cv2.INTER_LINEAR).astype(float), (
        (d > 0)
        & (u > 1)
        & (v > 1)
        & (u < cam.W - 1)
        & (v < cam.H - 1)
        & ~cv2.remap(hidden.astype("uint8"), *uv, cv2.INTER_NEAREST).astype(bool)
    )


def evidence(head, wrist, mark, z, shift=(0.0, 0.0)):
    cam = head[0]
    pix, sign, (w, h), signal = mark
    # [src:hand-set] Sample the measured mark and its surround on a fine pixel grid.
    vert, horiz = np.mgrid[-24:25, -24:25] / 12
    # Pixel axes match the printed mark's measured image bounds. The same region is projected through the plane.
    P = cam.to_plane(pix[0] + horiz * w / 2, pix[1] + vert * h / 2, z)
    a, sa = project(head, P)
    b, sb = project(wrist, P + np.r_[shift, 0.0])
    rad = np.maximum(abs(vert), abs(horiz))
    outside = (rad > 1.25) & (rad < 2.0)
    inner = rad <= 1.45
    ok = sa & sb
    if min((outside & sa).sum(), (outside & sb).sum()) < outside.sum() / 3:
        return
    ca = np.median(a[outside & sa], axis=0)
    cb = np.median(b[outside & sb], axis=0)
    disp = [
        np.median(np.abs(im[outside & seen] - col), axis=0)
        for im, seen, col in [(a, sa, ca), (b, sb, cb)]
    ]
    # [src:hand-set] Colour agreement includes both cameras' measured local variability and 8 digital levels of sensor tolerance.
    delta = np.abs(ca - cb)
    colok = (delta <= np.maximum(8.0, 3 * (disp[0] + disp[1]))).all()
    ink_a = sign * (a - ca).mean(-1) > 0.5 * signal
    ink_b = sign * (b - cb).mean(-1) > 0.5 * signal
    active = inner & ok
    union = (ink_a | ink_b) & active
    both = (ink_a & ink_b) & active
    if not union.any() or not (ink_a & active).any():
        return
    return (
        bool(colok),
        float(both.sum() / union.sum()),
        float(both.sum() / (ink_a & active).sum()),
        float(active.sum() / inner.sum()),
        delta.round(1).tolist(),
    )


def locate(views, lap):
    if lap is None or not all(
        k in lap for k in ("centre", "ex", "ey", "depth", "width", "front", "z_top")
    ):
        return None
    head, wrist = views
    solutions = []
    for mark in panel.marks(head, lap):
        # [src:calib] Search three finger thicknesses around the earlier deck height.
        # [src:hand-set] Resolve the two independent boundary offsets on a 2 mm grid.
        options = []
        for delta in np.arange(
            -3 * calib.FINGER_THICK, 3 * calib.FINGER_THICK + 0.0005, 0.002
        ):
            z = lap["z_top"] + delta
            match = evidence(head, wrist, mark, z)
            # [src:hand-set] Require a majority of visible head ink to survive and a substantial common ink footprint.
            if (
                match is None
                or not match[0]
                or match[1] <= 1 / 3
                or match[2] <= 0.5
                or match[3] <= 0.5
            ):
                continue
            # A shifted print on the arm or another object cannot be used as a depth correspondence.
            displaced = [
                evidence(head, wrist, mark, z, vec * calib.FINGER_THICK)
                for vec in (lap["ex"], -lap["ex"], lap["ey"], -lap["ey"])
            ]
            if any(alt is None or alt[1] >= match[1] for alt in displaced):
                continue
            P = head[0].to_plane(mark[0][0], mark[0][1], z)
            rect = panel.rectangles(views, lap, P)
            if rect is None:
                continue
            _, pairs = panel.edges(views, lap, P)
            scores = [[], []]
            for normal, _, span, a, b in pairs:
                if span * panel.SCALE <= calib.FINGER_THICK:
                    continue
                err = np.mean(abs((b - a.mean(0)) @ normal)) * panel.SCALE
                scores[int(abs(normal[1]) > abs(normal[0]))].append(err)
            if all(scores):
                err = max(min(p) for p in scores)
                options.append((err, rect, match[1]))
        if not options:
            continue
        options.sort(key=lambda o: o[0])
        error, rect, overlap = options[0]
        if error > panel.SCALE:
            continue
        # Reject an equally well-aligned distant surface. Use the grid spacing as the image-space resolution.
        for alternate, other, match in options[1:]:
            if (
                alternate <= error + panel.SCALE / 2
                and np.linalg.norm(other - rect, axis=1).max() > calib.FINGER_THICK
            ):
                return None
        solutions.append((error, rect))
    if not solutions:
        return None
    _, best = min(solutions, key=lambda s: s[0])
    if any(
        np.linalg.norm(rect - best, axis=1).max() > calib.FINGER_THICK / 2
        for _, rect in solutions
    ):
        return None
    return best


def surface(lap, rect):
    front = rect[:2].mean(0)
    rear = rect[2:].mean(0)
    vec = rear[:2] - front[:2]
    depth = np.linalg.norm(vec)
    ey = vec / depth
    ex = np.array([ey[1], -ey[0]])
    if ex @ lap["ex"] < 0:
        ex = -ex
    width = (np.linalg.norm(rect[1] - rect[0]) + np.linalg.norm(rect[2] - rect[3])) / 2
    return dict(
        lap,
        front=front[:2],
        ey=ey,
        ex=ex,
        depth=depth,
        width=width,
        centre=rect[:, :2].mean(0),
        z_top=float(front[2]),
        open=False,
    )
