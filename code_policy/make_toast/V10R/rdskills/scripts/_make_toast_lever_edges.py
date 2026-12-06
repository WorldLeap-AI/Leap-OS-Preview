"""两张已标定腕图。独立寻找位于水平面上的矩形压面，以另一视图的尺寸、方向及窄导轨复核。"""

from itertools import combinations

import cv2
import numpy as np
from .. import calib
from ..cameras import triangulate


def project(cam, xy, z):
    points = np.column_stack((xy, np.full(len(xy), z)))
    return np.stack(cam.project(points)[:2], axis=-1)


def faces(cam, rgb, robot, housing, ax, z):
    base = np.stack((ax, [-ax[1], ax[0]]))
    # [src:hand-set] 5 px kernel, sigma 1.15 smooth high-frequency edges before line extraction.
    img = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.15)
    # [src:calib] Dilate by one projected finger-pad height; 3 px and .05 m bound raster size and projection depth.
    reach = max(3, 2 * round(cam.K[0] * calib.PAD_H / max(0.05, cam.pos[2] - z)) + 1)
    mask = (
        cv2.dilate(
            housing.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)),
        ).astype(bool)
        & ~robot
    )
    lines = cv2.createLineSegmentDetector().detect(img)[0]
    if lines is None:
        return []
    # [src:model] OpenCV detects lines in pixel-index coordinates; camera rays use pixel centres.
    pixel = lines.reshape(-1, 2, 2) + 0.5
    leg = np.linalg.norm(pixel[:, 1] - pixel[:, 0], axis=1)
    mid = np.clip(pixel.mean(axis=1).astype(int), [0, 0], [cam.W - 1, cam.H - 1])
    # [src:hand-set] Require an 8 px line segment to estimate its direction.
    pixel = pixel[(leg >= 8) & mask[mid[:, 1], mid[:, 0]]]
    plane = cam.to_plane(pixel[:, :, 0], pixel[:, :, 1], z)[:, :, :2] @ base.T
    delta = plane[:, 1] - plane[:, 0]
    length = np.linalg.norm(delta, axis=1)
    directions = np.abs(delta) / np.maximum(length[:, None], 1e-9)
    # Shadows and surface texture can break one side into several segments.
    # [src:hand-set] Canny hysteresis 15/45 on the grey image and a 3 px distance-transform stencil.
    edges = cv2.Canny(img, 15, 45)
    distances = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    # [src:hand-set] Pixel edge support, angular tolerance and length ratios reject broken texture edges.
    candidates = []
    for dim in (0, 1):
        segments = plane[
            # [src:hand-set] Within 12 degrees of projected face axes; metric segment lengths 3–180 mm.
            (directions[:, dim] > np.cos(np.radians(12)))
            & (length > 0.003)
            & (length < 0.18)
        ]
        for idx, a in enumerate(segments):
            for b in segments[idx + 1 :]:
                alo, ahi = np.sort(a[:, dim])
                blo, bhi = np.sort(b[:, dim])
                along = min(ahi, bhi) - max(alo, blo)
                # [src:hand-set] Paired edges overlap at least .65 of the longer observed span.
                if along <= 0 or along < 0.65 * max(ahi - alo, bhi - blo):
                    continue
                other = 1 - dim
                ll, rr = sorted((a[:, other].mean(), b[:, other].mean()))
                width = rr - ll
                # [src:hand-set] Retain broad width / length ratios .2–4.5 before checking the other two edges.
                if not 0.2 * along < width < 4.5 * along:
                    continue
                lo, hi = (alo + blo) / 2, (ahi + bhi) / 2
                q = np.array([[lo, ll], [hi, ll], [hi, rr], [lo, rr]])
                if dim:
                    q = q[:, ::-1]
                uv = project(cam, q @ base, z)
                # [src:hand-set] All four projected sides must resolve to at least 6 pixels.
                if min(np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1)) < 6:
                    continue
                # [src:hand-set] 19 samples per side over the middle 8–92 percent exclude unreliable corners.
                samples = (
                    uv[:, None, :]
                    + (np.roll(uv, -1, axis=0) - uv)[:, None, :]
                    * np.linspace(0.08, 0.92, 19)[None, :, None]
                )
                p = np.floor(samples).astype(int)
                if np.any(p < 0) or np.any(p >= [cam.W, cam.H]):
                    continue
                # [src:hand-set] Within 2 px of an edge on .45 of three sides and .58 on average.
                fractions = np.mean(distances[p[:, :, 1], p[:, :, 0]] <= 2.0, axis=1)
                if np.sort(fractions)[1] < 0.45 or np.mean(fractions) < 0.58:
                    continue
                xy = q.mean(axis=0) @ base
                uv0 = project(cam, xy[None], z)[0]
                if not mask[int(uv0[1]), int(uv0[0])]:
                    continue
                candidates.append(
                    dict(
                        uv=uv0,
                        size=np.ptp(q, axis=0),
                        score=float(np.mean(fractions)),
                        quad=uv,
                    )
                )
    unique = []
    for c in sorted(candidates, key=lambda c: -c["score"]):
        # [src:hand-set] Suppress duplicate centres within 3 image pixels.
        if all(np.linalg.norm(c["uv"] - v["uv"]) > 3 for v in unique):
            unique.append(c)
    return unique


def observed_pairs(cams, views, end, ax, side_width, top, z):
    sd = np.array([-ax[1], ax[0]])
    paired = []
    for a in views[0]:
        for b in views[1]:
            p, r = triangulate(cams, [a["uv"], b["uv"]])
            # [src:hand-set] Same end-height band as lever_point: above .35 of the measured housing rise; reserve one fingertip below the top.
            if (
                not calib.TABLE_Z + 0.35 * (top - calib.TABLE_Z)
                < p[2]
                < top - calib.TIP
            ):
                continue
            if min(cam.project(p)[2] for cam in cams) <= 0:
                continue
            delta = p[:2] - end
            # [src:hand-set] Same end band and lateral centering test as the existing two-view knob detector.
            if abs(delta @ ax) > 0.05 or abs(delta @ sd) > 0.3 * side_width + 0.005:
                continue
            sizes = [
                c["size"] * (cam.pos[2] - p[2]) / (cam.pos[2] - z)
                for c, cam in zip((a, b), cams)
            ]
            # [src:calib] A resolved face spans at least half a fingertip and fits within the imaged housing width.
            if (
                min(np.min(s) for s in sizes) < 0.5 * calib.TIP
                or max(np.max(s) for s in sizes) > side_width
            ):
                continue
            # [src:hand-set] Between-view size error bounded by a quarter of face size or a quarter fingertip.
            if np.max(abs(sizes[0] - sizes[1])) > max(
                0.25 * min(np.max(s) for s in sizes), 0.25 * calib.TIP
            ):
                continue
            # [src:hand-set] Ray miss is below both one tenth of face size and one quarter fingertip.
            if r > min(0.25 * calib.TIP, 0.1 * min(np.max(s) for s in sizes)):
                continue
            paired.append((p, r, a, b, sizes))
    return paired


def at(rgb, points):
    pts = np.rint(points - 0.5).astype(np.int32)
    return rgb[pts[..., 1], pts[..., 0]].astype(float)


def narrow_strips(cam, rgb, robot, knob, out):
    side = np.cross([0.0, 0.0, 1.0], out)
    vertices = []
    # [src:calib] Search two pad heights laterally, one finger length inward, one tip outward; extend one pad above the knob.
    for x in (-2 * calib.PAD_H, 2 * calib.PAD_H):
        for y in (-calib.FINGER_LEN, calib.TIP):
            for z in (calib.TABLE_Z, knob[2] + calib.PAD_H):
                p = knob + x * side + y * out
                p[2] = z
                u, v, d = cam.project(p)
                if d > 0:
                    vertices.append([u, v])
    if not vertices:
        return []
    # [src:hand-set] Add 4 px raster margin and require a search patch at least 10 px wide/high.
    lo = np.maximum(np.floor(np.min(vertices, axis=0)).astype(int) - 4, 0)
    hi = np.minimum(np.ceil(np.max(vertices, axis=0)).astype(int) + 4, [cam.W, cam.H])
    if min(hi - lo) < 10:
        return []
    crop = rgb[lo[1] : hi[1], lo[0] : hi[0]]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return []
    seg = []
    for l in detected.reshape(-1, 2, 2):
        uv = l + lo + 0.5
        rays = cam.rays(uv[:, 0], uv[:, 1])
        n = np.cross(*rays)
        norm = np.linalg.norm(n)
        length = np.linalg.norm(uv[1] - uv[0])
        # [src:hand-set] For vertical lines the ray plane is near vertical: tolerate .12 vertical normal component, minimum 7 px.
        if norm <= 0 or abs(n[2]) / norm > 0.12 or length < 7:
            continue
        seg.append((uv, (uv[1] - uv[0]) / length))
    strips = []
    for (a, d), (b, f) in combinations(seg, 2):
        # [src:hand-set] Guide edges nearly parallel in the image (absolute direction cosine .985).
        if abs(d @ f) < 0.985:
            continue
        n = np.array([-d[1], d[0]])
        width = abs((b.mean(0) - a.mean(0)) @ n)
        # [src:hand-set] Resolve separate sides: width between 1.1 and 16 image pixels.
        if not 1.1 < width < 16:
            continue
        amin, amax = sorted(a @ d)
        bmin, bmax = sorted(b @ d)
        start, end = max(amin, bmin), min(amax, bmax)
        # [src:hand-set] Shared span exceeds 6 px and 2.5 widths; ends agree within .6 of that span.
        if end - start < max(6, 2.5 * width):
            continue
        if max(abs(amin - bmin), abs(amax - bmax)) > (end - start) * 0.6:
            continue
        offset = (a.mean(0) + b.mean(0)) @ n / 2
        # [src:hand-set] Sample 8 positions, excluding the outermost pixel at each end.
        mid = np.linspace(start + 1, end - 1, 8)[:, None] * d + offset * n
        plus = mid + n * width
        minus = mid - n * width
        pts = np.stack((mid, plus, minus))
        if np.any(pts < 1) or np.any(pts > np.array([cam.W, cam.H]) - 1):
            continue
        pixels = np.rint(pts - 0.5).astype(np.int32)
        if robot[pixels[..., 1], pixels[..., 0]].any():
            continue
        m, p, q = (at(rgb, x) for x in pts)
        separation = np.median(
            np.minimum(np.linalg.norm(p - m, axis=1), np.linalg.norm(q - m, axis=1))
        )
        background = np.median(np.linalg.norm(p - q, axis=1))
        if separation < 15 or separation < 1.5 * background:
            # [src:hand-set] Strip-to-side RGB distance at least 15 and 1.5 times the difference between its two sides.
            continue
        ends = np.array([start, end])[:, None] * d + offset * n
        strips.append((ends, separation, width))
    return strips


def z_at_xy(cam, pixels, xy):
    rays = cam.rays(pixels[:, 0], pixels[:, 1])
    t = (rays[:, :2] @ (xy - cam.pos[:2])) / np.maximum(
        1e-12, np.sum(rays[:, :2] ** 2, axis=1)
    )
    if min(t) <= 0:
        return None
    pos = cam.pos + t[:, None] * rays
    return min(pos[:, 2]), max(pos[:, 2]), max(np.linalg.norm(pos[:, :2] - xy, axis=1))


def guided_face(images, regions, end, ax, width, top, z):
    cams = [entry[0] for entry in images]
    views = [
        faces(cam, rgb, robot, mask, ax, z)
        for (cam, rgb, robot, *_), mask in zip(images, regions)
    ]
    matches = observed_pairs(cams, views, end, ax, width, top, z)
    candidates = []
    for point, rms, a, b, sizes in matches:
        size = np.mean(sizes, axis=0)
        # [src:common-sense] Test a vertical guide at the housing-side edge of the measured pressing face.
        rear = point[:2] - 0.5 * size[0] * ax
        confirmed = False
        for cam, rgb, robot, *_ in images:
            for segment, contrast, pixel_width in narrow_strips(
                cam, rgb, robot, point, np.r_[ax, 0.0]
            ):
                level = z_at_xy(cam, segment, rear)
                if level is None:
                    continue
                low, high, error = level
                if (
                    # [src:calib] Tolerate a quarter-tip transverse ray miss, require a tip of vertical guide, and an endpoint within half the face depth.
                    error <= 0.25 * calib.TIP
                    and high - low > calib.TIP
                    and min(abs(low - point[2]), abs(high - point[2])) <= 0.5 * size[0]
                ):
                    confirmed = True
                    break
            if confirmed:
                break
        if confirmed:
            candidates.append((point, rms, size))
    info = dict(
        rectangles=[len(v) for v in views], paired=len(matches), guided=len(candidates)
    )
    if not candidates:
        return None, info
    point, rms, size = min(candidates, key=lambda item: item[1])
    # [src:calib] If plausible centres differ by half a fingertip, this view is ambiguous.
    if any(
        np.linalg.norm(other - point) > 0.5 * calib.TIP for other, _, _ in candidates
    ):
        return None, info
    info.update(
        how="two pressing faces and vertical guide",
        on_slit=1,
        rms_mm=round(1000 * rms, 1),
        size_mm=np.round(size * 1000, 1).tolist(),
    )
    return point, info
