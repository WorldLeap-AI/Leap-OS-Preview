"""Seeing for scripts/insert_key.py (its private helper): the key lying on the table and the keyhole, from calibrated wrist views
straight down, and the key's tip while the other hand holds it over the keyhole. Pure functions (they run in the policy's worker
threads). Inputs: RGB images, SAM 3 masks, the camera models (FK x hand-eye), the calibrated table. Nothing from assets or layouts.

Common-sense priors used (written where they are used): a key is a flat bow (round head) with a straight shaft that carries its
bits on one side; a keyhole is a dark opening a few millimetres wide in a flat face, a round part where the shaft turns and a slit
the bits pass through.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import calib, seg as SG
from ..cameras import topview

TZ = calib.TABLE_Z
RES = 0.0002  # metric top views: 0.2 mm per pixel


def _plane_mask(cam, mask, centre, z, span, res=RES):
    """A wrist-image mask warped onto the horizontal plane z around centre (x, y): (metric mask (H, W) bool, x of columns, y of rows)."""
    m = mask.astype(np.uint8) * 255
    img, valid = topview(np.dstack([m, m, m]), cam, centre, 0.0, z, (span, span), res=res)
    w = img.shape[1]
    xs = centre[0] + (np.arange(w) + 0.5) * res - w * res / 2
    ys = centre[1] + (np.arange(img.shape[0]) + 0.5) * res - img.shape[0] * res / 2
    return (img[..., 0] > 127) & valid, xs, ys


def _largest(m):
    nl, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if nl <= 1:
        return m.astype(bool)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def _fill(m):
    m = m.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool)


# ============================================================================================================== the key on the table
def key_mask(rgb, prompts, self_mask, cam, prior_xy, z, max_dist=0.05):
    """SAM 3 on a wrist image: the key-prompt mask whose centre (on the plane z) is nearest the prior. -> (mask, score, prompt) or None."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.08, 20)
    best = None
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            m = m & ~self_mask if self_mask is not None else m
            if m.sum() < 60:
                continue
            vs, us = np.nonzero(m)
            c = cam.to_plane(us.mean() + 0.5, vs.mean() + 0.5, z)
            d = float(np.hypot(c[0] - prior_xy[0], c[1] - prior_xy[1]))
            if d > max_dist:
                continue
            key = (round(float(s), 2), -d)
            if best is None or key > best[0]:
                best = (key, m, float(s), text)
    if best is None:
        return None
    return best[1], best[2], best[3]


def key_shape(mm, xs, ys, res=RES):
    """The key's geometry from its metric top-view mask: bow centre and radius (largest inscribed circle of the filled mask: the bow
    is the widest part), the shaft's axis (straight line through the slices' mid points on the side without bits), the tip (the
    farthest point along the axis), the shaft width, the side that carries the bits. -> dict or None."""
    m = _fill(_largest(mm))
    if m.sum() < 400:
        return None
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    r0, c0 = np.unravel_index(int(np.argmax(dt)), dt.shape)
    R = float(dt[r0, c0]) * res
    O = np.array([xs[c0], ys[r0]])
    rr, cc = np.nonzero(m)
    P = np.stack([xs[cc], ys[rr]], 1)
    far = np.linalg.norm(P - O, axis=1) > R + 0.002
    if far.sum() < 50:
        return None
    S = P[far]
    # first axis guess: from the bow centre to the mean of the shaft part
    u = S.mean(0) - O
    u /= np.linalg.norm(u)
    for _ in range(3):
        n = np.array([-u[1], u[0]])
        s = (S - O) @ u
        t = (S - O) @ n
        edges = np.arange(s.min(), s.max() + 1e-9, 0.001)
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            k = (s >= a) & (s < b)
            if k.sum() < 4:
                continue
            rows.append((0.5 * (a + b), float(t[k].min()), float(t[k].max())))
        if len(rows) < 8:
            return None
        rows = np.array(rows)
        wid = rows[:, 2] - rows[:, 1]
        w = float(np.median(wid))
        plain = wid < w + 0.0012  # slices without a bit
        if plain.sum() < 5:
            return None
        mid = 0.5 * (rows[plain, 1] + rows[plain, 2])
        A = np.stack([rows[plain, 0], np.ones(plain.sum())], 1)
        slope, icpt = np.linalg.lstsq(A, mid, rcond=None)[0]
        u = u + slope * n
        u /= np.linalg.norm(u)
        O = O + icpt * n * 0.0  # the bow centre stays where the inscribed circle put it (the shaft points through it)
    n = np.array([-u[1], u[0]])
    s = (S - O) @ u
    t = (S - O) @ n
    L = float(np.percentile(s, 99.7))
    lo_side = float(np.median(rows[plain, 1]))
    hi_side = float(np.median(rows[plain, 2]))
    bits_hi = float(rows[:, 2].max() - hi_side)
    bits_lo = float(lo_side - rows[:, 1].min())
    x_side = n if bits_hi > bits_lo else -n
    axis_off = 0.5 * (lo_side + hi_side)  # the shaft's centre line beside the bow centre (should be ~0)
    return {"O": O, "R": R, "u_tip": u, "x_k": x_side, "L": L, "w": w, "bits": max(bits_hi, bits_lo), "bits_other": min(bits_hi, bits_lo),
            "axis_off": axis_off, "area": float(m.sum() * res * res)}


def key_top_job(cam, rgb, prompts, self_mask, prior_xy, z):
    """The key from a wrist view straight down. -> (shape dict or None, info)."""
    got = key_mask(rgb, prompts, self_mask, cam, prior_xy, z)
    info = {}
    if got is None:
        return None, {"why": "no mask"}
    mask, score, text = got
    vs, us = np.nonzero(mask)
    c = cam.to_plane(us.mean() + 0.5, vs.mean() + 0.5, z)[:2]
    mm, xs, ys = _plane_mask(cam, mask, c, z, 0.11)
    sh = key_shape(mm, xs, ys)
    info.update(score=round(score, 3), prompt=text, px=int(mask.sum()))
    if sh is None:
        info["why"] = "shape"
        return None, info
    sh["mask"] = mask
    return sh, info


# ============================================================================================================== the keyhole
def dark_blobs(rgb, self_mask, min_px=12, max_px=6000, drop=28.0, k=41):
    """Dark openings in a lit face: pixels much darker than the local background (a large median), as connected parts.
    -> [(mask, area, mean darkness)]."""
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    bg = cv2.medianBlur(lab[..., 0], k).astype(np.float32)
    dark = (bg - L > drop)
    if self_mask is not None:
        dark &= ~cv2.dilate(self_mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    nl, lab_img, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    out = []
    H, W = dark.shape
    for i in range(1, nl):
        a = int(st[i, cv2.CC_STAT_AREA])
        x, y, w, h = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        if a < min_px or a > max_px or x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        m = lab_img == i
        out.append((m, a, float((bg - L)[m].mean())))
    return out


def pick_blob(blobs, cam, prior_xy, z, max_dist=0.04):
    best = None
    for m, a, dk in blobs:
        vs, us = np.nonzero(m)
        c = cam.to_plane(us.mean() + 0.5, vs.mean() + 0.5, z)
        d = float(np.hypot(c[0] - prior_xy[0], c[1] - prior_xy[1]))
        if d > max_dist:
            continue
        sc = dk - 400.0 * d
        if best is None or sc > best[0]:
            best = (sc, m, d)
    return None if best is None else best[1]


def hole_shape(mm, xs, ys, res=RES):
    """A keyhole's metric top-view mask -> round part (largest inscribed circle: centre, radius) and the slit's heading (from the
    round part towards the far end of the opening) and length. -> dict or None."""
    m = _fill(_largest(mm))
    if m.sum() < 100:
        return None
    dt = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    r0, c0 = np.unravel_index(int(np.argmax(dt)), dt.shape)
    r = float(dt[r0, c0]) * res
    # sub-pixel: centroid of the near-maximal distance values
    near = dt > dt[r0, c0] - 1.0
    rr, cc = np.nonzero(near)
    C = np.array([xs[cc].mean(), ys[rr].mean()])
    rr, cc = np.nonzero(m)
    P = np.stack([xs[cc], ys[rr]], 1)
    D = P - C
    dist = np.linalg.norm(D, axis=1)
    out = dist > r + 0.0008
    if out.sum() < 10:
        return {"c": C, "r": r, "yaw": None, "slit": 0.0, "area": float(m.sum() * res * res)}
    v = D[out].mean(0)
    yaw = math.atan2(v[1], v[0])
    e = np.array([math.cos(yaw), math.sin(yaw)])
    slit = float(np.percentile(D[out] @ e, 99))
    side = D[out] @ np.array([-e[1], e[0]])
    width = float(np.percentile(side, 97) - np.percentile(side, 3))
    return {"c": C, "r": r, "yaw": yaw, "slit": slit, "width": width, "area": float(m.sum() * res * res)}


def keyhole_job(views, prompts, prior_xy, z_guess, z_lo=TZ + 0.01, z_hi=TZ + 0.16):
    """The keyhole from two wrist views from above [(cam, rgb, self_mask)]: SAM 3 masks of the opening (the instruction's word for
    it), the height of the face it is in (plane sweep: where the two masks coincide on a horizontal plane), then its shape in each
    view on that plane (round part: largest inscribed circle; slit: towards the far end), averaged. -> (dict or None, info)."""
    from ..insertion import plate_height

    info = {}
    masks, scores = [], []
    for cam, rgb, sm in views:
        got = key_mask(rgb, prompts, sm, cam, prior_xy, z_guess, max_dist=0.04)
        masks.append(None if got is None else got[0])
        scores.append(None if got is None else round(got[1], 2))
    info["sam"] = scores
    if all(m is None for m in masks):
        return None, info
    z = z_guess
    if len(views) > 1 and masks[0] is not None and masks[1] is not None:
        zb, iou, _ = plate_height([(views[0][0], masks[0]), (views[1][0], masks[1])], z_lo=z_lo, z_hi=z_hi, res=0.0004, pad=0.008)
        info["sweep"] = (None if zb is None else round(zb - TZ, 4), round(iou, 3))
        if zb is not None and iou > 0.3:
            z = zb
        else:
            info["z_guess"] = True
    else:
        info["z_guess"] = True
    shapes = []
    for (cam, rgb, sm), m in zip(views, masks):
        if m is None:
            continue
        vs, us = np.nonzero(m)
        c = cam.to_plane(us.mean() + 0.5, vs.mean() + 0.5, z)[:2]
        mm, xs, ys = _plane_mask(cam, m, c, z, 0.04)
        sh = hole_shape(mm, xs, ys)
        if sh is not None and sh["yaw"] is not None:
            shapes.append(sh)
    if not shapes:
        info["why"] = "shape"
        return None, info
    C = np.mean([s["c"] for s in shapes], 0)
    yaw = math.atan2(np.mean([math.sin(s["yaw"]) for s in shapes]), np.mean([math.cos(s["yaw"]) for s in shapes]))
    out = {"c": C, "yaw": yaw, "r": float(np.mean([s["r"] for s in shapes])), "slit": float(np.mean([s["slit"] for s in shapes])), "z": z,
           "masks": masks, "spread_mm": round(1e3 * float(np.linalg.norm(shapes[0]["c"] - shapes[-1]["c"])), 2),
           "yaw_spread": round(math.degrees(abs((shapes[0]["yaw"] - shapes[-1]["yaw"] + math.pi) % (2 * math.pi) - math.pi)), 1)}
    info.update(r=round(out["r"] * 1e3, 2), slit=round(out["slit"] * 1e3, 2), z=round(z - TZ, 4), spread_mm=out["spread_mm"], yaw_spread=out["yaw_spread"])
    return out, info


# ============================================================================================================== the tip in the hand
def _rot(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def tip_job(cam, rgb, K, L, w, self_mask=None, th_max=math.radians(18.0), thr_min=9.0):
    """Where the key's tip really is while a hand holds it by the bow, bow up, over the keyhole. K: the key's pose (4x4) as planned
    from the grasp (bow centre, z_k up, y_k = the holding fingers' closing axis). The two fingers hold the bow's faces, so the key can
    only swing about y_k; the wrist camera sits in the key's x_k z_k plane, so the shaft is one line in the image whatever the swing,
    and the swing shows as how far along that line the shaft reaches. The shaft is followed as a band of its own colour from its middle
    outwards; the end of the band, against a box model of the shaft (the width and length measured on the table), gives the swing.
    -> dict(tip (3,), theta rad, reach px, ...) or None."""
    O, xk, yk, zk = K[:3, 3], K[:3, 0], K[:3, 1], K[:3, 2]

    def tip_at(th, s=L):
        R = _rot(yk, th)
        return O + R @ (-s * zk)

    u0, v0, _ = cam.project(O[None])
    uT, vT, _ = cam.project(tip_at(0.0)[None])
    p0, pT = np.array([u0[0], v0[0]]), np.array([uT[0], vT[0]])
    e = pT - p0
    if np.linalg.norm(e) < 10:
        return None
    e /= np.linalg.norm(e)
    nrm = np.array([-e[1], e[0]])
    # the reach along the line of the shaft's end (its farthest corner) for each swing
    ths = np.linspace(-th_max, th_max, 181)
    reach = []
    for th in ths:
        R = _rot(yk, th)
        C = np.array([O + R @ (-L * zk + a * 0.5 * w * xk + b * 0.5 * w * yk) for a in (-1, 1) for b in (-1, 1)])
        u, v, _ = cam.project(C)
        reach.append(float(np.max((np.stack([u, v], 1) - p0) @ e)))
    reach = np.array(reach)
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    H, W = rgb.shape[:2]
    # the band: 5 px wide along the line, from the shaft's middle outwards past the largest reach
    s_mid0 = float((np.stack(cam.project(tip_at(0.0, 0.5 * L)[None])[:2], 1)[0] - p0) @ e)
    s_end = float(reach.max() + 25)
    ss = np.arange(s_mid0, s_end, 0.5)
    cols = []
    for s in ss:
        pts = p0 + s * e + np.outer(np.arange(-2, 3), nrm)
        uu = np.clip(pts[:, 0].astype(int), 0, W - 1)
        vv = np.clip(pts[:, 1].astype(int), 0, H - 1)
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
        if self_mask is not None:
            ok &= ~self_mask[vv, uu]
        cols.append(np.median(lab[vv[ok], uu[ok]], 0) if ok.any() else np.full(3, np.nan))
    cols = np.array(cols)
    ref_k = (ss >= s_mid0) & (ss <= s_mid0 + 0.25 * (reach[len(reach) // 2] - s_mid0))
    if ref_k.sum() < 4 or np.isnan(cols[ref_k]).any():
        return None
    ref = np.median(cols[ref_k], 0)
    dist = np.sqrt((((cols - ref) * np.array([1 / 2.0, 1.0, 1.0])) ** 2).sum(1))
    # the shaft's own colour varies (shading along it); its end is where the band leaves that range for good: the threshold comes
    # from the variation over the first half of the band (the shaft for sure), not from a fixed number
    half = ss <= s_mid0 + 0.5 * (reach.min() - s_mid0)
    noise = float(np.nanpercentile(dist[half], 95)) if half.sum() > 4 else 4.0
    thr = max(thr_min, 2.0 * noise + 3.0)
    off = np.nan_to_num(dist, nan=999.0) > thr
    run = 0
    end = None
    for i in range(len(ss)):
        run = run + 1 if off[i] else 0
        if run >= 6:  # 3 px past the end
            end = float(ss[i - 5])
            break
    if end is None:
        return {"why": "no end", "dist_max": float(np.nanmax(dist)), "thr": thr}
    # the swing whose shaft end reaches there (the reach changes monotonically over the swings a hand can leave)
    order = np.argsort(reach)
    if end < reach.min() - 3 or end > reach.max() + 3:
        return {"why": "end outside", "end": end, "reach": (float(reach.min()), float(reach.max()))}
    th = float(np.interp(end, reach[order], ths[order]))
    tip = tip_at(th)
    return {"tip": tip, "theta": th, "end_px": end, "reach0": float(reach[len(reach) // 2]), "ref": ref.tolist(), "thr": thr,
            "line": (p0.tolist(), e.tolist())}
