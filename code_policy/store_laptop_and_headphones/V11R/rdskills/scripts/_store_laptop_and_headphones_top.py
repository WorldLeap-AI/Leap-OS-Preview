"""Top-look perception and the grasp search for the headphones of 'Hang the headphones on the headphone stand, ...'.

Everything is read from near-vertical wrist views (camera pose = forward kinematics x hand-eye calibration) and the calibrated table
height; nothing reads an asset, a mesh or a layout.

  frame_look    a top look that shows a set of points clear of the image border and of the hand's own fingers.
  plate_from    the stand's top plate (the cradle the band rests on) from one top view and the head view: SAM 3 cuts a stand into parts
                (base, pole, top plate); a part seen from above, put at a height and drawn into the head image, overlaps the stand
                there most at its own height; the stand's part well above the table that fits best is the plate. Its outline on that
                height gives the centre and the long axis.
  hp_top_shape  headphones lying on the table from one top view: the outline is a U - two thick blobs (the ear cups, standing on their
                rims) joined by a thin arc (the band).
  plan_cup_hang which ear cup, which way round the hand, how much lean: the first grasp from which the arm can also do the whole hang.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import calib, seg as SG
from . import _store_laptop_and_headphones_act as A
from . import _store_laptop_and_headphones_see as V

TZ = calib.TABLE_Z
# [src:rl] the band lies on its edge on the table; its apex is taken this high (m) over the table. The band's width is not measured in
# any look, so the value was chosen by outcome (push100, fix list item 2: V8R's hand-set 1.6 cm is gone): dose 0 / 0.8 / 1.6 / 2.4 cm,
# headphones only, seed 301 random 20-39 (REPORTS 12-02 09:40: 0.8 cm), then 0 / 0.8 / 1.6 cm on seed 301 std 0-9 + random 0-9
# (REPORTS 12-02 16:19; headphones scored of 20: base 16; BAND_Z 0 / 1.6 cm 17 / 18; max_depth 0.09 / 0.12 19 / 17; z_lo 0.18 / 0.24 18 / 18, a tie: kept 0.21). With 0 the cup grasp leaned in most hangs and more headphones fell off after the hang.
BAND_Z = 0.016


def cands_job(cam, rgb, prompts, self_mask, generic=("object",), min_area=300, thr=0.1):
    """SAM 3 masks in a wrist image for the prompts (then generic ones), best first, near-duplicates dropped."""
    seg = SG.segmenter()
    texts = list(prompts) + [g for g in generic if g not in prompts]
    res = seg.many(rgb, texts, thr, 30)
    return SG.dedup(V._cands(res, texts, self_mask, min_area=min_area, max_area=220000), overlap=0.8)


def cut(m, self_mask=None, b=2):
    """Whether a mask is cut by the image border or by the hand's own fingers."""
    if m[:b].any() or m[-b:].any() or m[:, :b].any() or m[:, -b:].any():
        return True
    if self_mask is not None and (V.dil(m, 3) & self_mask).any():
        return True
    return False


SHIFTS = ((0.0, 0.0), (0.0, -0.04), (0.0, 0.04), (-0.04, 0.0), (0.04, 0.0), (0.0, -0.08))
def frame_look(rig, arm, q_now, pts, heights, self_mask, margin=14, shifts=SHIFTS):
    """A top look for `arm` that shows all of pts (N, 3) inside the image and off the hand's own fingers (best effort). -> plan or None."""
    pts = np.asarray(pts, np.float64)
    c = pts.mean(0)
    best = None
    for h in heights:
        for dx, dy in shifts:
            plan = rig.plan_top_look(arm, c + np.array([dx, dy, 0.0]), q_now, heights=(h,), offsets=((0.0, 0.0), (0.0, -0.04)))
            if plan is None:
                continue
            cam = rig.cam(arm, plan["q"])
            u, v, d = cam.project(pts)
            out = int(((u < margin) | (u > cam.W - margin) | (v < margin) | (v > cam.H - margin) | (d < 0.05)).sum())
            hit = 0
            if self_mask is not None:
                ui, vi = np.clip(u.astype(int), 0, cam.W - 1), np.clip(v.astype(int), 0, cam.H - 1)
                hit = int(self_mask[vi, ui].sum())
            score = 100 * out + hit
            if best is None or score < best[0]:
                best = (score, plan)
            if score == 0:
                return plan
    return None if best is None else best[1]


def ring(c, r, z, n=12):
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return np.concatenate([np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, z)], 1), [[c[0], c[1], z]]])


# ---------------------------------------------------------------------------------------------------- the stand's top plate


def top_pixel(stand_mask):
    """The pixel at the top of the stand's head-image mask (the plate is the stand's highest part)."""
    vs, us = np.nonzero(stand_mask)
    top = vs <= np.percentile(vs, 12)
    return float(np.median(us[top])) + 0.5, float(np.median(vs[top])) + 0.5


def plate_guess(head, stand_mask, h):
    """Where to look first: the head ray through the top of the stand's mask, met with a plane h over the table (the stand's height
    as measured in this episode, see measure_plate)."""
    u, v = top_pixel(stand_mask)
    return head.to_plane(np.array([u]), np.array([v]), TZ + h)[0]


def head_parts_job(head, rgb, prompts, excl, stand_mask, reach=25, a_max=9000):
    """The stand's parts in the head image: SAM 3 masks (the stand's prompts, then generic ones) that touch the stand's mask.
    -> [(score, mask, text)]."""
    near = V.dil(stand_mask, reach)
    return [c for c in cands_job(head, rgb, prompts, excl, ("object",), min_area=120) if int(c[1].sum()) <= a_max and (c[1] & near).any()]


# [src:rl] z_lo (the lowest height a plate is searched at) and max_depth (the deepest plate outline kept): sizes not measured in the
# episode, so chosen by outcome (push100, MAIN 12-02 15:25 item 4): dose z_lo 0.18 / 0.21 / 0.24 and max_depth 0.09 / 0.105 / 0.12,
# headphones only, seed 301 std 0-9 + random 0-9, the most headphones scored (REPORTS 12-02 16:19; headphones scored of 20: base 16; BAND_Z 0 / 1.6 cm 17 / 18; max_depth 0.09 / 0.12 19 / 17; z_lo 0.18 / 0.24 18 / 18, a tie: kept 0.21).
# [src:hand-set] z_hi: the height search stops above the highest place the hand hangs at (workspace, not a stand's size); step /
# inside: search step and overlap share
def plate_from(head, stand_mask, parts, shot, cands, z_lo=0.21, z_hi=0.40, step=0.005, inside=0.7, max_depth=0.09):
    """The stand's top plate from one top view and the head view. A part seen from above, put on a horizontal plane at height z, is
    drawn into the head image; the height at which it overlaps the stand there (its mask and the parts touching it) most is where
    the part is - if it is one of the stand's at all: then most of it falls on the stand. Among the parts that do, with the size of
    a thing a band reaches round, higher than headphones are long (z_lo), and passed by the head ray through the stand's top, the
    best fitting one is the plate. -> cradle dict (as _see.cradle_shape) or None; info ('cut': the plate's mask leaves the top view, 'aim': where to
    look to have it whole)."""
    cam = shot[0]
    info = {"cands": len(cands), "parts": len(parts)}
    if not cands:
        return None, info
    U = V.dil(stand_mask, 2)
    if int(stand_mask.sum()) < 2500:  # the stand's mask is only a piece of it (a whole stand is larger in the head view): add the parts
        for p_ in parts:
            U = U | p_[1]
    ys, xs = np.nonzero(U)
    x0, x1 = max(0, int(xs.min()) - 60), min(U.shape[1], int(xs.max()) + 60)
    y0, y1 = max(0, int(ys.min()) - 60), min(U.shape[0], int(ys.max()) + 60)
    Uc = U[y0:y1, x0:x1]
    tu, tv = top_pixel(stand_mask)
    zs = np.arange(z_lo, z_hi + 1e-9, step)
    found = {False: None, True: None}  # whole masks first; a cut one only tells where to look again
    for i, (s_, m, t) in enumerate(cands):
        if not (3000 <= int(m.sum()) <= 110000):
            continue
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        hull = cv2.convexHull(max(cs, key=cv2.contourArea)).reshape(-1, 2).astype(np.float64) + 0.5
        top = None
        for k, z in enumerate(zs):
            P = cam.to_plane(hull[:, 0], hull[:, 1], TZ + z)
            if not np.isfinite(P).all():
                continue
            u, v, d = head.project(P)
            if (d <= 0.05).any():
                continue
            poly = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(poly, [np.round(np.stack([u - x0, v - y0], 1)).astype(np.int32)], 1)
            pa = float(poly.sum())
            if pa < 40:
                continue
            inter = float((poly.astype(bool) & Uc).sum())
            if top is None or inter > top[0]:
                top = (inter, inter / pa, k, P)
        if top is None or top[1] < inside or top[2] in (0, len(zs) - 1):
            continue
        z = float(zs[top[2]])
        P = top[3]
        (cx, cy), (w_, h_), _ = cv2.minAreaRect(P[:, :2].astype(np.float32).reshape(-1, 1, 2))
        L, S_ = max(w_, h_), min(w_, h_)
        is_cut = bool(cut(m, shot[2]))
        if not is_cut and not (0.07 < L < 0.17 and 0.045 < S_ < 0.14):  # a band has to reach round the plate
            continue
        R = head.to_plane(np.array([tu]), np.array([tv]), TZ + z)[0]
        if cv2.pointPolygonTest(P[:, :2].astype(np.float32).reshape(-1, 1, 2), (float(R[0]), float(R[1])), True) < -0.04:
            continue
        if found[is_cut] is None or top[1] > found[is_cut][0]:
            found[is_cut] = (top[1], i, z, P)
    best = found[False] or found[True]
    if best is None:
        return None, info
    frac, i, z, Pz = best
    m = cands[i][1]
    info.update(fit=round(frac, 2), z=round(z, 3), cut=bool(cut(m, shot[2])), text=cands[i][2], sam=round(float(cands[i][0]), 2), px=int(m.sum()))
    Pm = cam.mask_points_on_plane(m, TZ + z)
    Pm = Pm[np.isfinite(Pm).all(1)]
    c, L, S_, yaw = V.rect_of(Pm[:, :2])
    info["aim"] = [float(c[0]), float(c[1]), TZ + z]
    info.update(len=round(L, 3), depth=round(S_, 3))
    if info["cut"]:
        return None, info
    # the long axis: from above the plate looks squarish (and its mask can take in a bit of the tray below); from the head camera,
    # looking at it from the front, it is a wide low shape: the main direction of the stand's pixels under the plate's outline
    # there, put back on the plate's plane
    ax = None
    u, v, _ = head.project(Pz)
    poly = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(poly, [np.round(np.stack([u - x0, v - y0], 1)).astype(np.int32)], 1)
    pv, pu = np.nonzero(V.dil(poly.astype(bool), 3) & Uc)
    if len(pv) >= 80:
        mu, e, s1, s2 = V.pca2(np.stack([pu + x0 + 0.5, pv + y0 + 0.5], 1).astype(np.float64))
        if s1 > 1.3 * max(s2, 1e-6):
            A_ = head.to_plane(np.array([mu[0] - 15 * e[0]]), np.array([mu[1] - 15 * e[1]]), TZ + z)[0]
            B_ = head.to_plane(np.array([mu[0] + 15 * e[0]]), np.array([mu[1] + 15 * e[1]]), TZ + z)[0]
            d_ = (B_ - A_)[:2]
            if np.isfinite(d_).all() and np.linalg.norm(d_) > 1e-4:
                ax = d_ / np.linalg.norm(d_)
                yaw = V.wrap_half(math.atan2(ax[1], ax[0]))
                ax = np.array([math.cos(yaw), math.sin(yaw)])
                info["axis_by"] = "head"
    if ax is None:
        ax = np.array([math.cos(yaw), math.sin(yaw)])
        if L < 1.12 * S_:  # squarish: the long side cannot be told; a stand faces the one who uses it (its bar across the view)
            ax, yaw = np.array([1.0, 0.0]), 0.0
    # across its axis: the mask from above can take in a strip of the tray below, on the side the camera looks from; the far edge is
    # the plate's own, and a plate for a band is not deeper than max_depth
    nrm = np.array([-ax[1], ax[0]])
    if nrm[1] < 0:
        nrm = -nrm
    sn = (Pm[:, :2] - c) @ nrm
    far, near = float(np.percentile(sn, 99.5)), float(np.percentile(sn, 0.5))
    dep = min(far - near, max_depth)
    c = c + nrm * (far - 0.5 * dep - float((c - c) @ nrm))
    sa = (Pm[:, :2] - c) @ ax
    c = c + ax * 0.5 * (float(np.percentile(sa, 99.5)) + float(np.percentile(sa, 0.5)))
    L, S_ = float(np.percentile(sa, 99.5) - np.percentile(sa, 0.5)), dep
    top_z = z  # [src:measured] the height at which the plate's outline fits the stand best in the head view. push100: the +1 cm is gone (fix list item 13); the hang offsets chosen by outcome carry it
    return {"top": np.array([c[0], c[1], TZ + top_z]), "centre": c, "axis": ax, "yaw": yaw, "length": L, "depth": S_, "back": None, "pole": None,
            "base": None, "info": {"top": [round(float(c[0]), 4), round(float(c[1]), 4), round(top_z, 4)], "len": round(L, 3),
                                   "depth": round(S_, 3), "yaw": round(math.degrees(yaw), 1), "by": "top+head", "fit": round(frac, 2)}}, info


# ---------------------------------------------------------------------------------------------------- headphones from above


def pick_hp_mask(cam, cands, prompts, near_xy, self_mask, max_off=0.2):
    """The headphones among a top view's candidates: the best-scoring mask of their own prompts whose footprint has the size of a pair
    of headphones and lies near where they were seen. -> (mask, score, whether it is cut) or None."""
    for s, m, t in cands:
        if t not in prompts or s < 0.3:
            continue
        P = cam.mask_points_on_plane(m, TZ + 0.02)
        P = P[np.isfinite(P).all(1)]
        if len(P) < 400:
            continue
        c, L, S_, _ = V.rect_of(P[:, :2])
        if not (0.10 < L < 0.34 and 0.06 < S_ < 0.30):
            continue
        if near_xy is not None and np.linalg.norm(c - np.asarray(near_xy)[:2]) > max_off:
            continue
        return m, float(s), cut(m, self_mask), c
    return None


def hp_top_shape(cam, mask, z0=0.02, res=0.002):
    """Headphones lying on the table, from one top-down mask. Same fields as _see.hp_shape (cups, mid, u, v, apex_in, apex_out, u3, pts,
    cen3, s_in, s_out, gap, height, info) or None.

    The mask is put on a plane a little above the table (z0). Seen from above the ear cups (standing on their rims) are the two thick
    blobs: the two separate maxima of the outline's distance transform; the band is the thin arc far from both."""
    P = cam.mask_points_on_plane(mask, TZ + z0)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 400:
        return None
    xy = P[:, :2]
    lo = xy.min(0) - 4 * res
    ij = np.floor((xy - lo) / res).astype(int)
    Wd, Hd = int(ij[:, 0].max()) + 6, int(ij[:, 1].max()) + 6
    if Wd * Hd > 600 * 600:
        return None
    occ = np.zeros((Hd, Wd), np.uint8)
    occ[ij[:, 1], ij[:, 0]] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    dt = cv2.distanceTransform(occ, cv2.DIST_L2, 5) * res
    i0 = np.unravel_index(int(np.argmax(dt)), dt.shape)
    yy, xx = np.mgrid[: dt.shape[0], : dt.shape[1]]
    far = np.hypot(yy - i0[0], xx - i0[1]) * res > 0.05
    dt2 = np.where(far, dt, 0)
    i1 = np.unravel_index(int(np.argmax(dt2)), dt.shape)
    if dt2[i1] < 0.011 or dt[i0] > 0.06:
        return None
    cells = np.argwhere(occ > 0)
    cxy = lo + (cells[:, ::-1] + 0.5) * res
    dtc = dt[cells[:, 0], cells[:, 1]]
    p0 = lo + (np.array([i0[1], i0[0]]) + 0.5) * res
    p1 = lo + (np.array([i1[1], i1[0]]) + 0.5) * res
    thick = dtc > 0.5 * min(dt[i0], dt2[i1])
    d0 = np.linalg.norm(cxy - p0, axis=1)
    d1 = np.linalg.norm(cxy - p1, axis=1)
    m0 = thick & (d0 < d1) & (d0 < 0.06)
    m1 = thick & (d1 <= d0) & (d1 < 0.06)
    if m0.sum() < 20 or m1.sum() < 20:
        return None
    c0, c1 = cxy[m0].mean(0), cxy[m1].mean(0)
    sep = float(np.linalg.norm(c1 - c0))
    if not (0.06 < sep < 0.24):
        return None
    v = (c1 - c0) / sep
    mid = 0.5 * (c0 + c1)
    d0 = np.linalg.norm(cxy - c0, axis=1)
    d1 = np.linalg.norm(cxy - c1, axis=1)
    bandm = (np.minimum(d0, d1) > 0.05) & (dtc < 0.8 * min(dt[i0], dt2[i1]))
    if bandm.sum() < 30:
        return None
    u = cxy[bandm].mean(0) - mid
    u = u - v * float(u @ v)
    if np.linalg.norm(u) < 0.01:
        return None
    u /= np.linalg.norm(u)
    s = (cxy - mid) @ u
    t = (cxy - mid) @ v
    near = (np.abs(t) < 0.015) & (s > 0.03)
    if near.sum() < 5:
        return None
    s_out = float(np.percentile(s[near], 99))
    # the band's inner edge on the axis: walking out from between the cups, the start of the last filled run before s_out
    run_start, prev = None, True
    for kk in np.arange(0.0, s_out + res, res):
        p = mid + kk * u
        j, i = np.floor((p - lo) / res).astype(int)
        o = 0 <= i < occ.shape[0] and 0 <= j < occ.shape[1] and occ[max(0, i - 1): i + 2, max(0, j - 1): j + 2].any()
        if o and not prev:
            run_start = kk
        prev = o
    s_in = float(run_start) if run_start is not None else s_out - 0.02
    if not (0.05 < s_out < 0.26):
        return None
    # the cups: sizes along u and v; a cup standing on its rim is about as tall as it is long
    nadir = np.asarray(cam.pos[:2], np.float64)
    Hc = float(cam.pos[2] - TZ)
    cups = []
    for cc, mk in ((c0, m0), (c1, m1)):
        ss = (cxy[mk] - mid) @ u
        tt = (cxy[mk] - mid) @ v
        cell_r = float(dtc[mk].max())
        # the cup's own long axis (a cup seen from above is a rounded bar: its two flat faces are its long sides, and the cups of a pair
        # are not parallel to each other): the main direction of its thick core
        _, l_ax, _, _ = V.pca2(cxy[mk])
        if float(l_ax @ u) < 0:
            l_ax = -l_ax
        ll = (cxy[mk] - cc) @ l_ax
        long_ = float(ll.max() - ll.min()) + cell_r  # the thick core is short of the cup's ends by about half its radius each
        h = 0.8 * long_  # [src:common-sense] a cup lying on its rim is about as tall as it is long (its length as measured here). push100: the 5-8 cm clip is gone (fix list item 1)
        # what is seen of a cup is its upper half: put its centre back from the plane z0 to that height (perspective from the nadir)
        f = (Hc - 0.8 * h) / max(0.05, Hc - z0)
        c_true = nadir + (cc - nadir) * f
        cups.append({"xy": c_true, "xy_plane": cc, "top": TZ + h, "h": h, "r": cell_r * f, "long": long_ * f, "axis": l_ax,
                     "n": np.array([-l_ax[1], l_ax[0]]), "t_lo": float(tt.min()), "t_hi": float(tt.max()), "s_lo": float(ss.min()),
                     "s_hi": float(ss.max())})
    c0t, c1t = cups[0]["xy"], cups[1]["xy"]
    v = (c1t - c0t) / max(np.linalg.norm(c1t - c0t), 1e-6)
    u = u - v * float(u @ v)
    u /= np.linalg.norm(u)
    mid = 0.5 * (c0t + c1t)
    hm = 0.5 * (cups[0]["h"] + cups[1]["h"])
    ap_in, ap_out = mid + s_in * u, mid + s_out * u
    cen3 = np.array([mid[0], mid[1], TZ + 0.5 * hm])
    apex3 = np.array([ap_out[0], ap_out[1], TZ + BAND_Z])
    u3 = apex3 - cen3
    u3 /= max(np.linalg.norm(u3), 1e-6)
    step = max(1, len(cxy) // 1200)
    pts = np.concatenate([np.c_[cxy[::step], np.full(len(cxy[::step]), TZ + z0)],
                          np.c_[cxy[m0 | m1][::4], np.full(len(cxy[m0 | m1][::4]), TZ + hm)]])
    gap = float(np.linalg.norm(c1t - c0t) - cups[0]["r"] - cups[1]["r"])
    return {"cups": cups, "mid": mid, "u": u, "v": v, "apex_in": np.array([ap_in[0], ap_in[1], TZ + BAND_Z]), "apex_out": apex3, "u3": u3, "pts": pts,
            "cen3": cen3, "s_in": s_in, "s_out": s_out, "gap": gap, "height": hm, "centre": cxy.mean(0),
            "info": {"cups": [np.round(c["xy"], 3).tolist() for c in cups], "cup_r": [round(c["r"], 3) for c in cups],
                     "cup_h": [round(c["h"], 3) for c in cups], "cup_long": [round(c["long"], 3) for c in cups],
                     "cup_deg": [round(math.degrees(math.atan2(c["axis"][1], c["axis"][0])), 0) for c in cups], "s_in": round(s_in, 3), "s_out": round(s_out, 3),
                     "u_deg": round(math.degrees(math.atan2(u[1], u[0])), 1), "sep": round(sep, 3), "by": "top"}}


# ---------------------------------------------------------------------------------------------------- grasp search


def cup_grasps(sh, up=0.02, leans=(0.0, 0.25, -0.25, 0.45)):
    """Hand poses on the ear cups, from above, a finger on each flat face of a cup (closing across the cup's own thickness; the two cups
    of a pair are not parallel): [(k, p, R, lean)]. The hold is `up` m from the cup's centre towards the band: about where the
    headphones' weight is, so that they neither tip forward nor back in a two-finger hold (which is a hinge about the closing axis).
    The hand may lean along the cup's long direction."""
    z = np.array([0.0, 0.0, 1.0])
    out = []
    for lean in leans:
        for k in (0, 1):
            cup = sh["cups"][k]
            l3, n3 = np.r_[cup["axis"], 0.0], np.r_[cup["n"], 0.0]
            a = -z * math.cos(lean) + l3 * math.sin(lean)
            # ("z_off": the headphones are held in the air that far above the table, see shifted_shape)
            p = np.r_[cup["xy"] + cup["axis"] * up, TZ + max(0.024, 0.45 * cup["h"]) + float(sh.get("z_off", 0.0))]  # [src:rl] hold height on an ear cup as a share of its measured height (round 3 development; the offset for headphones held in the air is round 5, switch off)
            for flip in (1.0, -1.0):
                out.append((k, p, A.hand_R(a, n3 * flip), lean))
    return out


def plan_cup_hang(arms, arm, q_now, sh, cr, front, Rd, lift=0.12, up=0.02, skip=()):
    """The first cup grasp (see cup_grasps) from which `arm` can lift, turn the headphones upright, slide them over the cradle and
    lower them (A.plan_hang). -> dict(k, pos, R, lean, q_pre, down, lift, hang, half) or None."""
    best = None
    for n, (k, p, R, lean) in enumerate(cup_grasps(sh, up)):
        if (k, round(lean, 2)) in skip:
            continue
        a = R[:, 0]
        pre = p - a * 0.08
        sol = arms.solve(arm, A.T_(pre), A.T_(R), A.T_(q_now), seeds=24, iters=50)
        if not sol[1]:
            continue
        down, ok1, _ = A.cart_traj(arms, arm, sol[0], [(pre, R), (p, R)], ds=0.008)
        if not ok1:
            continue
        top = p + np.array([0.0, 0.0, lift])
        rise, ok2, _ = A.cart_traj(arms, arm, down[-1], [(p, R), (top, R)], ds=0.01)
        if not ok2:
            continue
        hang = A.plan_hang(arms, arm, rise[-1], sh, cr, front, Rd, p, R, lift)
        if hang is None:
            continue
        cost = abs(lean) + 0.25 * float((sol[0] - A.T_(q_now)).abs().max()) + (0.0 if hang["back"] is not None else 0.4)
        if best is None or cost < best[0]:
            best = (cost, {"k": k, "pos": p, "R": R, "lean": lean, "q_pre": sol[0], "down": down, "lift": rise, "hang": hang,
                           "half": sh["cups"][k]["r"] + 0.012})
        # push100 (p_laptop): a plan with no way back out (see A.plan_hang) is kept only while no other grasp has one
        if best is not None and best[1]["hang"]["back"] is not None and lean != 0.0:
            break
        if best is not None and best[1]["hang"]["back"] is not None and n % 4 == 3:  # all four upright options tried
            break
    return None if best is None else best[1]


def shifted_shape(sh, d3):
    """The headphones' shape after they were carried, the same way up, by d3 (m): every place in it moved along, "z_off" = how far
    above the table they now are."""
    d3 = np.asarray(d3, np.float64)
    d2 = d3[:2]
    s2 = dict(sh)
    s2["cups"] = [dict(c, xy=np.asarray(c["xy"]) + d2, xy_plane=np.asarray(c["xy_plane"]) + d2, top=float(c["top"]) + float(d3[2])) for c in sh["cups"]]
    for k in ("mid", "centre"):
        if k in sh:
            s2[k] = np.asarray(sh[k]) + d2
    for k in ("apex_in", "apex_out", "cen3"):
        if k in sh:
            s2[k] = np.asarray(sh[k]) + d3
    if "pts" in sh:
        s2["pts"] = np.asarray(sh["pts"]) + d3
    s2["z_off"] = float(sh.get("z_off", 0.0)) + float(d3[2])
    return s2


def plan_cup_present(arms, arm, q_now, sh, x_goal=(-0.14, -0.10, -0.18), lift=0.07):  # [src:rl] hand-over in the air, first version (round 5 development; the switch is off): where the other cup is held out, lift, path steps
    """A cup grasp from which `arm` can lift the headphones and carry them, the same way up, until their other cup is at x = x_goal
    (robot frame: in the other hand's reach), and hold them there in the air for that hand to take by the other cup (the hand-over
    of the demonstrations: not put down in between). The held cup must not end to the left of the free one (arm 1 = the right hand:
    the hands would cross). -> dict(k, pos, R, q_pre, down, lift, carry, half, d3) or None."""
    best = None
    sgn = 1.0 if arm == 1 else -1.0
    for xg in x_goal:
        for k, p, R, lean in cup_grasps(sh, 0.02, leans=(0.0, 0.25, -0.25)):
            other = np.asarray(sh["cups"][1 - k]["xy"], np.float64)
            held = np.asarray(sh["cups"][k]["xy"], np.float64)
            if sgn * float(held[0] - other[0]) < -0.02:  # [src:rl] hand-over in the air, first version (round 5 development; the switch is off): where the other cup is held out, lift, path steps
                continue
            shift = np.array([(xg if arm == 1 else -xg) - other[0], 0.0, 0.0])
            a = R[:, 0]
            pre = p - a * 0.08
            sol = arms.solve(arm, A.T_(pre), A.T_(R), A.T_(q_now), seeds=24, iters=50)
            if not sol[1]:
                continue
            down, ok1, _ = A.cart_traj(arms, arm, sol[0], [(pre, R), (p, R)], ds=0.008)
            if not ok1:
                continue
            top = p + np.array([0.0, 0.0, lift])
            rise, ok2, _ = A.cart_traj(arms, arm, down[-1], [(p, R), (top, R)], ds=0.01)
            if not ok2:
                continue
            carry, ok3, _ = A.cart_traj(arms, arm, rise[-1], [(top, R), (top + shift, R)], ds=0.012)  # [src:rl] hand-over in the air, first version (round 5 development; the switch is off): where the other cup is held out, lift, path steps
            if not ok3:
                continue
            put, ok4, _ = A.cart_traj(arms, arm, carry[-1], [(top + shift, R), (p + shift + np.array([0.0, 0.0, 0.006]), R)], ds=0.01)  # [src:rl] hand-over in the air, first version (round 5 development; the switch is off): where the other cup is held out, lift, path steps
            cost = abs(lean) + 0.25 * float((sol[0] - A.T_(q_now)).abs().max())
            if best is None or cost < best[0]:
                best = (cost, {"k": k, "pos": p, "R": R, "q_pre": sol[0], "down": down, "lift": rise, "carry": carry, "put": put if ok4 else None,
                               "half": sh["cups"][k]["r"] + 0.012, "d3": np.array([float(shift[0]), 0.0, float(lift)])})  # [src:rl] hand-over in the air, first version (round 5 development; the switch is off): where the other cup is held out, lift, path steps
        if best is not None:
            break
    return None if best is None else best[1]


def plan_cup_move(arms, arm, q_now, sh, x_to, lift=0.07):
    """A cup grasp from which `arm` can carry the headphones (the same way up) sideways until their middle is at x = x_to, and put them
    down. -> dict(pos, R, q_pre, down, lift, carry, half, dx) or None."""
    best = None
    c = sh["mid"]
    for xt in x_to:
        shift = np.array([xt - c[0], 0.0, 0.0])
        for k, p, R, lean in cup_grasps(sh, 0.02, leans=(0.0, 0.25, -0.25)):
            a = R[:, 0]
            pre = p - a * 0.08
            sol = arms.solve(arm, A.T_(pre), A.T_(R), A.T_(q_now), seeds=24, iters=50)
            if not sol[1]:
                continue
            down, ok1, _ = A.cart_traj(arms, arm, sol[0], [(pre, R), (p, R)], ds=0.008)
            if not ok1:
                continue
            top = p + np.array([0.0, 0.0, lift])
            rise, ok2, _ = A.cart_traj(arms, arm, down[-1], [(p, R), (top, R)], ds=0.01)
            if not ok2:
                continue
            carry, ok3, _ = A.cart_traj(arms, arm, rise[-1], [(top, R), (top + shift, R), (p + shift + np.array([0.0, 0.0, 0.006]), R)], ds=0.012)
            if not ok3:
                continue
            cost = abs(lean) + 0.25 * float((sol[0] - A.T_(q_now)).abs().max())
            if best is None or cost < best[0]:
                best = (cost, {"k": k, "pos": p, "R": R, "q_pre": sol[0], "down": down, "lift": rise, "carry": carry,
                               "half": sh["cups"][k]["r"] + 0.012, "dx": float(shift[0])})
        if best is not None:
            break
    return None if best is None else best[1]
