"""Perception of a thin disc standing in a holder, of a narrow slot in the top of a thing, and of whether the disc is still in the hand.

Inputs: RGB images, camera poses (head calibration; wrist = FK x hand-eye), SAM 3 masks. No asset, mesh, layout or simulator quantity:
sizes, heights and headings are measured; the only priors are generic ones written next to where they are used (a coin is a thin round
disc standing in a block-shaped holder; a slot is a narrow dark opening in a surface, long enough for the coin; colours are measured
in the episode). Jobs here run in the policy's worker threads (no agent state inside).

  slots:  surface_region, slot_candidates   pixels of a surface (SAM 3 mask, holes filled) that are much darker than it and long and thin
          slot_view_job(cam, rgb, prompts, self_mask, z, ...)   one wrist image -> the slot's pixels and line in that view
          fit_slot(views, z0)               plane sweep over several views -> the slot's middle, heading, half length and height
                                            (held-out against truth: across <= 0.4 mm, along <= 0.6 mm, height <= 1.2 mm)
          slot_relative(cam, uv, z, T_tcp)  how far the slot lies off the plane a held disc hangs in, and its turn: the wrist camera is
                                            in that plane, so this is the misalignment itself, not a difference of two calibrated positions
          tip_vs_slot                       the same from the disc's own lowest pixels against the slot's line in one image
  disc:   coin_view_job, fit_model / render_model / disc_points / holder_points   a disc-in-holder model fitted to several views
          coin_in_hand_job / coin_in_hand_from_mask   where a held disc sits in the hand, from the wrist image
          head_analysis, coin_moved         the first look from the head camera; whether the disc has left its holder

Merged 2026-11-11 from acct2-deposit_coin's `_deposit_coin_vision.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: held-out s102 layouts 0-19, three rounds: the slot located
to <= 0.4 mm across, <= 0.6 mm along, <= 1.2 mm in height against development truth; the disc's centre brought to 0.0-0.8 mm of the
slot's line at release by tip_vs_slot.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import calib, seg as SG

TZ = calib.TABLE_Z


# ---------------------------------------------------------------------- small helpers


def lab_image(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)


def lab_median(rgb, mask):
    if mask is None or mask.sum() < 5:
        return None
    return np.median(lab_image(rgb)[mask], 0)


def pixels(mask):
    vs, us = np.nonzero(mask)
    return us.astype(np.float64) + 0.5, vs.astype(np.float64) + 0.5


def line2d(P, w=None):
    """PCA line of 2-D points -> (centre, unit direction, (var_along, var_across))."""
    P = np.asarray(P, dtype=np.float64)
    w = np.ones(len(P)) if w is None else np.asarray(w, dtype=np.float64)
    c = (P * w[:, None]).sum(0) / w.sum()
    C = ((P - c).T * w) @ (P - c) / w.sum()
    ev, V = np.linalg.eigh(C)
    return c, V[:, 1], (float(ev[1]), float(ev[0]))


def heading(d):
    return math.atan2(float(d[1]), float(d[0]))


def wrap_half(a):
    a = (a + math.pi) % (2 * math.pi) - math.pi
    if a > math.pi / 2:
        a -= math.pi
    elif a <= -math.pi / 2:
        a += math.pi
    return a


def components(mask, min_px=3):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [(lab == k, int(st[k, cv2.CC_STAT_AREA])) for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_px]


def fill_holes(mask):
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool)


def surface_region(mask, close_px):
    """The region a surface covers in the image, openings in it included: SAM often leaves a slot out of the surface's mask and
    joins it to the outside where something in front cuts the outline, so close the mask first, then fill what is enclosed."""
    k = int(close_px) | 1
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return fill_holes(m)


# ---------------------------------------------------------------------- slots (dark narrow lines on a surface)


def slot_candidates(cam, lab, region, z, self_mask=None, min_len=0.012, max_len=0.08, max_width=0.012, rel_dark=0.5, min_px=6, edge_px=3):
    """Narrow dark lines inside a surface's image region: pixels much darker than the surface (a slot opens into a dark inside),
    connected, elongated, of a plausible metric size on the plane z (long enough for what goes in, narrow), and not along the
    region's outline (where the surface meets its own shadow on the table). -> [dict] best first."""
    if region.sum() < 50:
        return []
    Ls = float(np.median(lab[region][:, 0]))
    k = 2 * int(edge_px) + 1
    inner = cv2.erode(region.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    dark = inner & (lab[..., 0] < rel_dark * Ls)
    if self_mask is not None:
        dark &= ~cv2.dilate(self_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    out = []
    for comp, a in components(dark, min_px):
        us, vs = pixels(comp)
        P = cam.to_plane(us, vs, z)
        ok = np.isfinite(P).all(1)
        if ok.sum() < min_px:
            continue
        c, d, var = line2d(P[ok, :2])
        along = (P[ok, :2] - c) @ d
        length = float(np.percentile(along, 99) - np.percentile(along, 1))
        width = 4.0 * math.sqrt(max(var[1], 0.0))  # +-2 sigma across
        el = math.sqrt(var[0] / max(var[1], 1e-12))
        border = bool(comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any())
        if el < 3.0 or not (min_len <= length <= max_len) or width > max_width:
            continue
        out.append(dict(uv=(us, vs), length=length, width=width, elong=el, px=a, border=border, centre=c, dir=d))
    out.sort(key=lambda s: -(s["length"] * min(s["elong"], 10.0)) * (0.5 if s["border"] else 1.0))
    return out


# ---------------------------------------------------------------------- head image


def head_analysis(cam, rgb, coin_mask, bank_mask, depth=None, z_guess=TZ + 0.015, coin_len=0.02):
    """From the head image at the observation pose: the disc's coarse place and heading, colours, the container's coarse top and
    middle, and the slot on it if one passes the shape test. z_guess: a small thing standing on the table has its middle ~1-2 cm up
    (generic start value for the wrist looks). coin_len: what must fit into the slot, at least (the disc is measured only later)."""
    out = {}
    lab = lab_image(rgb)
    if coin_mask is not None and coin_mask.sum() >= 3:
        P = cam.mask_points_on_plane(coin_mask, z_guess)
        P = P[np.isfinite(P).all(1)]
        c, d, var = line2d(P[:, :2])
        out.update(coin_xy=c, coin_psi=wrap_half(heading(d)), coin_elong=math.sqrt(var[0] / max(var[1], 1e-12)), coin_px=int(coin_mask.sum()))
    if bank_mask is not None and bank_mask.sum() > 50:
        out.update(bank_px=int(bank_mask.sum()))
        top = None
        if depth is not None:
            us, vs = pixels(bank_mask)
            Q = cam.backproject(depth[vs.astype(int), us.astype(int)], us, vs)
            top = float(np.percentile(Q[:, 2], 97))
            out["bank_top_z"] = top
        z = top if top is not None else TZ + 0.10
        P = cam.mask_points_on_plane(bank_mask, z)
        P = P[np.isfinite(P).all(1)][:, :2]
        c, d, _ = line2d(P)
        out.update(bank_xy=c, bank_axis=wrap_half(heading(d)), bank_lab=np.median(lab[bank_mask], 0))
        region = surface_region(bank_mask, 9)
        cands = slot_candidates(cam, lab, region, z, None, min_len=max(0.012, 0.7 * coin_len), max_len=0.09, max_width=0.015, rel_dark=0.55, min_px=4,
                                edge_px=5)
        if cands:
            s = cands[0]
            out.update(slot_uv=s["uv"], slot_len=round(s["length"], 4), slot_elong=round(s["elong"], 1))
    return out


def coin_moved(rgb0, rgb1, mask0, robot1, min_visible=0.35):
    """Has the disc left the place where the head camera saw it? Compare the head image at the start with the one now on the disc's
    first mask (pixels the robot covers now left out), on the colour channels only (a hand's shadow changes lightness, not colour);
    the most colourful half of the mask is the disc itself, not its holder. -> (moved: True / False / None if too little is visible,
    median colour change)."""
    if mask0 is None or mask0.sum() < 4:
        return None, None
    vis = mask0 & ~robot1
    if vis.sum() < max(3, min_visible * mask0.sum()):
        return None, None
    l0, l1 = lab_image(rgb0), lab_image(rgb1)
    ch0 = np.hypot(l0[..., 1] - 128.0, l0[..., 2] - 128.0)
    sel = vis & (ch0 >= np.median(ch0[vis]))
    if sel.sum() < 2:
        sel = vis
    dab = np.hypot(l1[..., 1] - l0[..., 1], l1[..., 2] - l0[..., 2])[sel]
    med = float(np.median(dab))
    return med > 10.0, med


# ---------------------------------------------------------------------- wrist: the disc (and its holder)


def wrist_masks(rgb, prompts, self_mask, threshold=0.1, min_area=20, max_area=60000):
    """SAM 3 masks for the prompts in a wrist image, the hand's own fingers removed. -> [(score, mask, prompt)] best first."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), threshold, min_area)
    out = []
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            a = int(m.sum())
            if min_area <= a <= max_area:
                out.append((float(s), m, text))
    out.sort(key=lambda c: -c[0])
    return SG.dedup(out, 0.7)


def coin_view_job(cam, rgb, prompts, self_mask, pred_xyz, search_px=170):
    """The disc's mask in a wrist image (SAM 3 tends to take the holder with it: the model below has both): the candidate near where
    the disc should be (pred_xyz projected), scored by SAM and by distance. -> (mask or None, info)."""
    cands = wrist_masks(rgb, prompts, self_mask, min_area=20, max_area=40000)
    u0, v0, d0 = cam.project(np.asarray(pred_xyz, dtype=np.float64)[None])
    u0, v0 = float(u0[0]), float(v0[0])
    best, info = None, {"n_cands": len(cands), "pred_uv": [round(u0), round(v0)]}
    for s, m, text in cands:
        us, vs = pixels(m)
        dpx = math.hypot(float(us.mean()) - u0, float(vs.mean()) - v0)
        if dpx > search_px:
            continue
        val = s - dpx / search_px * 0.5
        if best is None or val > best[0]:
            best = (val, m, s, text, dpx)
    if best is None:
        return None, info
    _, m, s, text, dpx = best
    border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    info.update(sam=round(s, 3), prompt=text, px=int(m.sum()), dpx=round(dpx), border=border)
    return m, info


# model: p = (x, y, psi, zc, r, zl, ah, bh): a vertical thin disc (centre x, y, zc; plane along heading psi; radius r) standing in a
# block-shaped holder centred under it (from the table up to zl, half sizes ah along the disc's plane, bh across); the disc is hidden
# below zl. A coin in a coin holder, generically; every number is fitted.
NP = 8


def disc_points(p, n_ang=48, thick=0.002):
    """Outline points of the visible part of the disc (both faces, `thick` apart): the projection of their convex hull is its
    silhouette."""
    x, y, psi, zc, r, zl = (float(v) for v in p[:6])
    t = np.array([math.cos(psi), math.sin(psi), 0.0])
    n = np.array([-math.sin(psi), math.cos(psi), 0.0])
    ang = np.linspace(0, 2 * math.pi, n_ang, endpoint=False)
    s, h = r * np.cos(ang), r * np.sin(ang)
    keep = zc + h >= zl
    s, h = s[keep], h[keep]
    if zc - r < zl < zc + r:  # the chord where the holder cuts it
        a = math.sqrt(max(r * r - (zl - zc) ** 2, 0.0))
        s = np.concatenate((s, np.linspace(-a, a, 9)))
        h = np.concatenate((h, np.full(9, zl - zc)))
    if len(s) < 3:
        return np.zeros((0, 3))
    base = np.array([x, y, zc])
    return np.concatenate([base + s[:, None] * t + h[:, None] * np.array([0.0, 0.0, 1.0]) + side * thick * n for side in (-0.5, 0.5)])


def holder_points(p):
    """Corners of the holder block."""
    x, y, psi, zc, r, zl, ah, bh = (float(v) for v in p[:8])
    t = np.array([math.cos(psi), math.sin(psi), 0.0])
    n = np.array([-math.sin(psi), math.cos(psi), 0.0])
    return np.array([[x, y, z] + sa * ah * t + sb * bh * n for sa in (-1, 1) for sb in (-1, 1) for z in (TZ, zl)])


def coin_part(cam, rgb, mask, p, top_frac=0.15, min_px=40):
    """The disc's own pixels in a side view of disc + holder (SAM 3 returns both as one mask): every mask pixel gets its height on the
    disc's plane (from the fitted model p); the topmost part of the mask is surely disc (it stands out above its holder) and the
    bottom part surely holder, so pixels nearer the top part's colour than the bottom part's, connected to the top, are the disc.
    -> (mask of the disc, info) or (None, info)."""
    x, y, psi = (float(v) for v in p[:3])
    us, vs = pixels(mask)
    if len(us) < min_px:
        return None, {"px": int(len(us))}
    d = cam.rays(us, vs)
    n = np.array([-math.sin(psi), math.cos(psi), 0.0])
    den = d @ n
    face = float(np.median(np.abs(den)))
    if face < 0.25:  # seen too nearly edge-on: heights on the plane are unreliable
        return None, {"face": round(face, 2)}
    t = ((np.array([x, y, 0.0]) - cam.pos) @ n) / np.where(np.abs(den) > 1e-6, den, np.nan)
    h = cam.pos[2] + d[:, 2] * t
    ok = np.isfinite(h)
    lab = lab_image(rgb)[vs.astype(int), us.astype(int)]
    hi, lo = np.percentile(h[ok], 100 * (1 - top_frac)), np.percentile(h[ok], 100 * top_frac)
    ref_t, ref_b = np.median(lab[ok & (h >= hi)], 0), np.median(lab[ok & (h <= lo)], 0)
    w = np.array([1 / 3.0, 1.0, 1.0])
    dt, db = np.linalg.norm((lab - ref_t) * w, axis=1), np.linalg.norm((lab - ref_b) * w, axis=1)
    sep = float(np.linalg.norm((ref_t - ref_b) * w))
    info = {"face": round(face, 2), "sep": round(sep, 1)}
    if sep < 8.0:  # top and bottom look alike: cannot tell disc from holder by colour
        return None, info
    sel = ok & (dt < db)
    part = np.zeros(mask.shape, np.uint8)
    part[vs[sel].astype(int), us[sel].astype(int)] = 1
    part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    top = np.zeros(mask.shape, bool)
    top[vs[ok & (h >= hi)].astype(int), us[ok & (h >= hi)].astype(int)] = True
    keep = np.zeros(mask.shape, bool)
    for comp, a in components(part.astype(bool), 5):
        if (comp & top).any():
            keep |= comp
    if keep.sum() < min_px:
        return None, info
    hk = h[keep[vs.astype(int), us.astype(int)] & ok]
    info.update(px=int(keep.sum()), top=round(float(np.percentile(hk, 99)), 4), low=round(float(np.percentile(hk, 2)), 4))
    return keep, info


def _fill(cam, P, out, x0, y0):
    if len(P) < 3:
        return
    u, v, d = cam.project(P)
    if (d < 0.01).any():
        return
    pts = np.stack((u - 0.5 - x0, v - 0.5 - y0), 1).astype(np.float32)
    cv2.fillConvexPoly(out, np.round(cv2.convexHull(pts)).astype(np.int32), 1)


def render_model(cam, p, roi, kind="union"):
    """Filled silhouette of disc + holder ('union') or of the disc alone ('disc') in the ROI (y0, y1, x0, x1) of cam's image."""
    y0, y1, x0, x1 = roi
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    _fill(cam, disc_points(p), out, x0, y0)
    if kind == "union" and len(p) >= 8 and p[5] > TZ + 0.001:
        _fill(cam, holder_points(p), out, x0, y0)
    return out.astype(bool)


def fit_model(views, init, weights=None, starts=((0, 0), (0.004, -0.004), (-0.004, 0.004), (0.006, 0.006), (-0.006, -0.006))):
    """Fit disc + holder to the masks in several views (cam, mask, ignore): minimise the weighted sum over the views of the symmetric
    chamfer distance in pixels between the rendered silhouette and the mask (pixels in `ignore` - the hand's own fingers - do not
    count; finer views move more pixels per millimetre and so count more). Nelder-Mead from init and from starts with the heights
    shifted. -> (params, mean IoU, per-view IoU + [loss])."""
    from scipy.optimize import minimize

    prep = []
    for k, view in enumerate(views):
        cam, mask, ignore = view[:3]
        kind = view[3] if len(view) > 3 else "union"
        vs, us = np.nonzero(mask)
        if len(vs) < 3:
            continue
        pad = 50
        roi = (max(int(vs.min()) - pad, 0), min(int(vs.max()) + pad, mask.shape[0]), max(int(us.min()) - pad, 0), min(int(us.max()) + pad, mask.shape[1]))
        m = mask[roi[0]:roi[1], roi[2]:roi[3]]
        known = np.ones_like(m) if ignore is None else ~ignore[roi[0]:roi[1], roi[2]:roi[3]]
        m = m & known
        dt_obs = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
        w = 1.0 if weights is None else weights[k]
        prep.append((cam, m, known, roi, dt_obs, kind, w))

    def loss(p):
        if not (0.004 < p[4] < 0.06) or p[6] < 0.002 or p[7] < 0.001 or p[5] > p[3] + p[4]:
            return 1e3
        tot = 0.0
        for cam, m, known, roi, dt_obs, kind, w in prep:
            r = render_model(cam, p, roi, kind) & known
            if r.sum() < 3:
                tot += w * 50.0
                continue
            dt_r = cv2.distanceTransform((~r).astype(np.uint8), cv2.DIST_L2, 3)
            tot += w * (float(dt_obs[r].mean()) + (float(dt_r[m].mean()) if m.any() else 0.0))
        return tot / max(sum(x[-1] for x in prep), 1e-9)

    scale = np.array([0.003, 0.003, math.radians(6), 0.003, 0.002, 0.003, 0.002, 0.0015])
    best = None
    for dz_c, dz_l in starts:
        x0 = np.array(init, dtype=np.float64) + np.array([0, 0, 0, dz_c, 0, dz_l, 0, 0])
        simplex = np.vstack((np.zeros(NP), 1.5 * np.eye(NP)))
        res = minimize(lambda z: loss(x0 + z * scale), np.zeros(NP), method="Nelder-Mead",
                       options={"xatol": 0.03, "fatol": 0.002, "maxiter": 900, "initial_simplex": simplex})
        p = x0 + res.x * scale
        if best is None or res.fun < best[0]:
            best = (float(res.fun), p)
    p = best[1]
    ious = []
    for cam, m, known, roi, dt_obs, kind, w in prep:
        r = render_model(cam, p, roi, kind) & known
        ious.append(float((r & m).sum()) / max(float((r | m).sum()), 1.0))
    p[2] = wrap_half(p[2])
    return p, float(np.mean(ious)), ious + [round(best[0], 3)]


# ---------------------------------------------------------------------- the disc in a hand


def _tangent_angles(C, c, r):
    """In a plane: from the point C, the two rays tangent to the circle (centre c, radius r) -> their angles (atan2(y, x)), or None."""
    v = np.asarray(c, dtype=np.float64) - np.asarray(C, dtype=np.float64)
    dist = float(np.linalg.norm(v))
    if dist <= r:
        return None
    th, half = math.atan2(v[1], v[0]), math.asin(r / dist)
    return th - half, th + half


def coin_in_hand_job(cam, rgb, T_tcp, prompts, self_mask, c_hand, r, search_px=200):
    """Where the held disc is in the hand, from the hand's own wrist camera. The camera sits in the hand's approach-z6 plane, so a disc
    held flat between the pads is seen edge-on as a thin line hanging below the fingertips:
      - across (closing axis): the line's offset from that plane at the disc's distance;
      - along the approach: the steepest ray that still touches the disc is tangent to its lower rim, which fixes how deep the disc
        hangs (its radius r and its centre along z6 from c_hand known).
    c_hand: the expected centre in the TCP frame (approach, closing, z6). -> (dict(c_hand=measured, ...) or None, info)."""
    R, p = T_tcp[:3, :3], T_tcp[:3, 3]
    c0 = np.asarray(c_hand, dtype=np.float64)
    pred = p + R @ c0
    cands = wrist_masks(rgb, prompts, self_mask, threshold=0.08, min_area=15, max_area=40000)
    u0, v0, dpred = cam.project(pred[None])
    u0, v0 = float(u0[0]), float(v0[0])
    info = {"n_cands": len(cands), "pred_uv": [round(u0), round(v0)]}
    best = None
    for s, m, text in cands:
        us, vs = pixels(m)
        dpx = float(np.min(np.hypot(us - u0, vs - v0)))
        if dpx > search_px:
            continue
        val = s - dpx / search_px * 0.5
        if best is None or val > best[0]:
            best = (val, m, s, text, dpx)
    if best is None:
        return None, info
    _, m, s, text, dpx = best
    info.update(sam=round(s, 3), prompt=text, px=int(m.sum()), dpx=round(dpx))
    got, inf2 = coin_in_hand_from_mask(cam, m, T_tcp, c_hand, r)
    info.update(inf2)
    if got is not None:
        got["mask"] = m
    return got, info


def coin_in_hand_from_mask(cam, m, T_tcp, c_hand, r):
    """coin_in_hand_job's geometry on a given mask of the held disc. In the TCP frame the disc is a circle in the (z6, approach)
    plane at closing-axis offset c_u; every pixel's ray, seen in that plane, crosses the circle over a stretch, and the ray's
    closing-axis coordinate in the middle of that stretch is where it meets the disc."""
    R, p = T_tcp[:3, :3], T_tcp[:3, 3]
    c0 = np.asarray(c_hand, dtype=np.float64)
    info = {}
    us, vs = pixels(m)
    D = cam.rays(us, vs) @ R  # ray directions in the TCP frame: (approach, closing, z6)
    Ch = R.T @ (cam.pos - p)  # camera centre in the TCP frame
    Cp = np.array([Ch[2], Ch[0]])  # in the (z6, approach) plane
    ang = np.arctan2(D[:, 0], D[:, 2])
    pr = _tangent_angles(Cp, np.array([c0[2], c0[0]]), r)
    if pr is None or len(us) < 10:
        return None, info

    def tpoint(th, centre):
        d = np.array([math.cos(th), math.sin(th)])
        return Cp + d * float((centre - Cp) @ d)

    cc = np.array([c0[2], c0[0]])
    lower_first = tpoint(pr[0], cc)[1] > tpoint(pr[1], cc)[1]
    obs = float(np.percentile(ang, 1)) if lower_first else float(np.percentile(ang, 99))

    def f(ca):
        tt = _tangent_angles(Cp, np.array([c0[2], ca]), r)
        return (tt[0] if lower_first else tt[1]) - obs

    lo, hi = c0[0] - 0.02, c0[0] + 0.03
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return None, dict(info, why="depth out of range")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm * flo > 0:
            lo, flo = mid, fm
        else:
            hi = mid
    c_a = 0.5 * (lo + hi)
    # across: the middle of each ray's stretch inside the circle (centre (c_z, c_a), radius r) in the (z6, approach) plane
    d2 = np.stack((D[:, 2], D[:, 0]), 1)
    n2 = np.linalg.norm(d2, axis=1)
    d2u = d2 / n2[:, None]
    w = np.array([c0[2], c_a]) - Cp
    tm = d2u @ w  # along the 2-D ray to the circle centre's foot point = the middle of the chord
    perp2 = float(w @ w) - tm ** 2
    inside = perp2 < r * r
    t3 = tm / n2  # the same point as a parameter of the 3-D ray
    cu = Ch[1] + t3 * D[:, 1]
    sel = inside & (t3 > 0)
    if sel.sum() < 10:
        return None, dict(info, few=int(sel.sum()))
    c_u = float(np.median(cu[sel]))
    info.update(c_u_mm=round(1000 * c_u, 2), c_a_mm=round(1000 * c_a, 2), prior_a_mm=round(1000 * c0[0], 2))
    return {"c_hand": np.array([c_a, c_u, c0[2]])}, info


# ---------------------------------------------------------------------- the slot


def slot_view_job(cam, rgb, bank_prompts, self_mask, z, pred_xyz=None, coin_len=0.02, search_px=330):
    """The slot's pixels in a wrist image: the container's region (SAM 3 mask nearest the prediction, closed and filled - the slot
    is a gap in it), and in it the narrow dark line that passes the shape test on the plane z (slot_candidates; at least most of the
    coin's length long, which also rules out eyes, nostrils and seams). -> (dict(uv, ...) or None, info)."""
    cands = wrist_masks(rgb, bank_prompts, self_mask, threshold=0.1, min_area=400, max_area=300000)
    lab = lab_image(rgb)
    info = {"n_cands": len(cands)}
    if pred_xyz is not None:
        u0, v0, _ = cam.project(np.asarray(pred_xyz, dtype=np.float64)[None])
        u0, v0 = float(u0[0]), float(v0[0])
    else:
        u0, v0 = rgb.shape[1] / 2, rgb.shape[0] / 2
    region, picked = np.zeros(rgb.shape[:2], bool), []
    for s, m, text in cands[:3]:
        if s < 0.3 and picked:
            continue
        region |= m
        picked.append((round(s, 3), text, int(m.sum())))
    if not picked:
        return None, info
    # close gaps up to ~4 cm wide at this distance (a slot is narrower; SAM cuts it out of the surface)
    dist = float(np.linalg.norm(np.asarray(pred_xyz if pred_xyz is not None else (0, 0, z), dtype=np.float64) - cam.pos))
    close_px = min(61, max(15, 0.012 * cam.K[0] / max(dist, 0.05) * 2))
    region = surface_region(region, close_px)
    slots = slot_candidates(cam, lab, region, z, self_mask, min_len=max(0.010, 0.5 * coin_len), max_len=0.09, max_width=0.012, edge_px=5)
    best = None
    for sl in slots:
        us, vs = sl["uv"]
        dpx = math.hypot(float(us.mean()) - u0, float(vs.mean()) - v0)
        if dpx > search_px:
            continue
        val = sl["length"] * min(sl["elong"], 10.0) / (1.0 + dpx / 200.0) * (0.5 if sl["border"] else 1.0)
        if best is None or val > best[0]:
            best = (val, sl, dpx)
    info.update(bank=picked, close_px=int(close_px), n_slots=len(slots))
    if best is None:
        return None, info
    _, sl, dpx = best
    info.update(slot_px=sl["px"], len_mm=round(1000 * sl["length"], 1), width_mm=round(1000 * sl["width"], 1), elong=round(sl["elong"], 1),
                border=sl["border"], dpx=round(dpx))
    return {"uv": sl["uv"], "border": sl["border"]}, info


def slot_on_plane(cam, uv, z):
    """Slot pixels -> points on the plane z -> (middle, unit direction, half length, points)."""
    us, vs = uv
    P = cam.to_plane(us, vs, z)
    P = P[np.isfinite(P).all(1)][:, :2]
    c, d, _ = line2d(P)
    along = (P - c) @ d
    lo, hi = float(np.percentile(along, 1)), float(np.percentile(along, 99))
    return c + 0.5 * (lo + hi) * d, d, 0.5 * (hi - lo), P


HEAD_W = 0.15


def fit_slot(views, z0, span=0.04, step=0.0005):
    """The slot's height, middle and heading from its pixels in several views [(cam, uv, kind)], kind 'full' (whole slot seen),
    'partial' (a held disc hides its near end) or 'head': the height at which the views' back-projected slot lines coincide (plane
    sweep). Across the slot every view counts; along it only full views. With two or more full wrist views the coarse head view is
    left out; a view that disagrees across by more than 3 mm at the best height is dropped once.
    -> dict(c=(x, y, z), sigma, half, rms_mm, n, used)."""
    use = [v for v in views if v[2] != "head"] if sum(v[2] == "full" for v in views) >= 2 else list(views)

    def wts(vs):
        return np.array([HEAD_W if v[2] == "head" else 1.0 for v in vs])  # the head sees the slot at ~2 mm per pixel, a close wrist look at ~0.3

    def sweep(vs):
        best = None
        w = wts(vs)
        for z in np.arange(z0 - span, z0 + span + 1e-9, step):
            lines = [slot_on_plane(cam, uv, z) for cam, uv, _ in vs]
            ds = np.array([l[1] for l in lines])
            ds = ds * np.sign(ds @ ds[0])[:, None]
            d = (ds * w[:, None]).sum(0)
            d /= np.linalg.norm(d)
            nrm = np.array([-d[1], d[0]])
            cs = np.array([l[0] for l in lines])
            cw = (cs * w[:, None]).sum(0) / w.sum()
            err = (cs - cw) @ nrm
            full = [k for k, v in enumerate(vs) if v[2] == "full"]
            cost = float((w * err ** 2).sum())
            if len(full) >= 2:
                cost += 0.3 * float((((cs[full] - cs[full].mean(0)) @ d) ** 2).sum())
            if best is None or cost < best[0]:
                best = (cost, z, d, cs, lines, err)
        return best

    best = sweep(use)
    if len(use) >= 3:
        k = int(np.argmax(np.abs(best[5])))
        if abs(best[5][k]) > 0.003:
            use = use[:k] + use[k + 1:]
            best = sweep(use)
    cost, z, d, cs, lines, err = best
    nrm = np.array([-d[1], d[0]])
    w = wts(use)
    # along the slot: views that saw all of it; else the head's (it sees all of it, coarsely); a held disc hides the near end in the rest
    full = [k for k, v in enumerate(use) if v[2] == "full"] or [k for k, v in enumerate(use) if v[2] == "head"] or list(range(len(use)))
    along_c = float(cs[full].mean(0) @ d)
    c = d * along_c + nrm * float(((cs @ nrm) * w).sum() / w.sum())
    half = float(np.mean([lines[k][2] for k in full]))
    return dict(c=np.array([c[0], c[1], z]), sigma=wrap_half(heading(d)), half=half, rms_mm=round(1000 * math.sqrt(cost / max(len(use), 1)), 2), n=len(use),
                used=[v[2] for v in use])


def tip_vs_slot(cam, T_tcp, coin_mask, slot_uv, c_hand, r, slot_z, tip_frac=0.15, beyond_px=45):
    """How far the held disc's lowest edge is from the slot's middle, across the slot, measured in the image itself: the wrist
    camera lies in the hand's approach-z6 plane, so both the disc's edge and the slot appear next to that plane's image line, and
    their offsets from it (in pixels, times their own distance over the focal length) are millimetres across. The disc's edge is
    the far end of its silhouette (its middle across the silhouette: both faces bound it), the slot's middle is taken just beyond
    it (the disc hides the slot under itself). -> (m: how far to move the hand along its closing axis [m], info) or (None, info)."""
    R, p = T_tcp[:3, :3], T_tcp[:3, 3]
    a, u, z6 = R[:, 0], R[:, 1], R[:, 2]
    ch = np.asarray(c_hand, dtype=np.float64)
    c = p + a * ch[0] + z6 * ch[2]  # the disc's middle moved into the hand's plane: the plane's image line goes through it
    P = np.array([c, c + a * 0.02, c + 0.01 * u])
    uu, vv, dd = cam.project(P)
    o = np.array([uu[0], vv[0]])
    ln = np.array([uu[1] - uu[0], vv[1] - vv[0]])
    ln /= np.linalg.norm(ln)  # along the plane's image line, towards the disc's bottom
    nrm = np.array([-ln[1], ln[0]])
    sgn = 1.0 if (np.array([uu[2], vv[2]]) - o) @ nrm > 0 else -1.0  # +u in the image
    cu, cv = pixels(coin_mask)
    X = np.stack((cu, cv), 1) - o
    lam, per = X @ ln, X @ nrm
    if len(lam) < 20:
        return None, {"coin_px": int(len(lam))}
    tip_lam = np.percentile(lam, 100 * (1 - tip_frac))
    sel = lam >= tip_lam
    tip_c = 0.5 * (np.percentile(per[sel], 5) + np.percentile(per[sel], 95))
    tl = float(lam[sel].mean())
    su, sv = slot_uv
    Y = np.stack((su, sv), 1) - o
    slam, sper = Y @ ln, Y @ nrm
    near = (slam > np.percentile(lam, 99)) & (slam < np.percentile(lam, 99) + beyond_px)
    if near.sum() < 15:
        return None, {"slot_near_px": int(near.sum())}
    slot_c = 0.5 * (np.percentile(sper[near], 5) + np.percentile(sper[near], 95))
    # pixels across the plane's line are f * offset / depth along the optical axis (the axis lies in the plane, u is across it)
    d_tip = float(cam.project((c + a * r)[None])[2][0])
    s_pt = cam.to_plane(np.array([o[0] + ln[0] * (tl + 20)]), np.array([o[1] + ln[1] * (tl + 20)]), slot_z)[0]
    d_slot = float(cam.project(s_pt[None])[2][0]) if np.isfinite(s_pt).all() else d_tip
    f = cam.K[0]
    m = sgn * (slot_c * d_slot - tip_c * d_tip) / f
    return m, {"tip_px": round(float(tip_c), 2), "slot_px": round(float(slot_c), 2), "m_mm": round(1000 * m, 2), "d_tip": round(d_tip, 3), "d_slot": round(d_slot, 3),
               "tip_lam": round(float(np.percentile(lam, 99)), 1)}



def slot_relative(cam, uv, z, T_tcp):
    """Where the slot is relative to the hand's approach-z6 plane (the plane the held disc lies in; the wrist camera is in it too, so
    the offset across scales only with the depth error): -> (offset across along the closing axis [m], turn of the slot's line from
    z6 [rad])."""
    c, d, half, _ = slot_on_plane(cam, uv, z)
    R, p = T_tcp[:3, :3], T_tcp[:3, 3]
    u, z6 = R[:2, 1] / np.linalg.norm(R[:2, 1]), R[:2, 2] / np.linalg.norm(R[:2, 2])
    if d @ z6 < 0:
        d = -d
    return float((c - p[:2]) @ u), math.atan2(float(d @ u), float(d @ z6))
