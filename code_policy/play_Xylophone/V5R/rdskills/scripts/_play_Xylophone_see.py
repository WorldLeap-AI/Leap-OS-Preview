"""Perception for 'strike the keys of an instrument with a hand-held striker' (play_Xylophone).

Keys: the keys of a row instrument are vividly coloured slabs side by side on its top, each a different colour, with narrow gaps
between them. In a view of the instrument (a top-down wrist view, or the head view) the vivid pixels inside the instrument's mask are
cast onto the plane of the key tops (height measured by the multi-view hull); along the row's direction (the long axis of those
pixels) the keys are the runs between gaps and colour changes. Each key: middle of its top face, its long direction, length, width.
Striker: a mallet is a ball on a straight handle. From its multi-view hull (skills.inspect) the ball is the wide part and the handle the
narrow one (tooluse.handle_and_body); the ball's centre, the handle's direction (from the ball towards the handle's end) and the
radii are read off the hull and the top-down mask; the balance point is the centre of mass of a ball plus a rod of uniform density
(common sense: hold a tool at its balance point and it does not turn in the fingers).
Inputs: RGB images, camera poses (FK x hand-eye), the calibrated table height, SAM 3 masks. No asset, mesh or layout fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import cv2
import numpy as np

from .. import calib
from ..tooluse import handle_and_body

TZ = calib.TABLE_Z
# [src:rl] Offset from the coloured surface to its crest, selected in earlier pickup-and-strike trials.
SWEEP_TO_CREST = 0.001
# [src:common-sense] Search each end of the visually measured shaft for its wider head.
END_FRAC = 0.125
BALL_FRAC = 0.225


@dataclass
class Key:
    centre: np.ndarray  # (x, y) middle of the key's top face
    top: float  # height of its top face (env z)
    along: np.ndarray  # unit (2,) along the key's long side, pointing away from the robot
    length: float
    width: float
    hue: float  # degrees
    src: str
    info: dict = field(default_factory=dict)

    def brief(self):
        return [round(float(self.centre[0]), 4), round(float(self.centre[1]), 4), round(float(self.top), 4), round(100 * self.length, 1), round(100 * self.width, 1),
                int(round(self.hue))]


def _hsv(rgb):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV).astype(np.float32)
    return hsv[..., 0] * 2.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0


def _ring(mask, px):
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool) & ~mask


def vivid(rgb, region, min_chroma=34.0, margin=16.0, min_l=12.0, low_chroma=26.0, hue_away=50.0):
    """Pixels of `region` that are clearly coloured, unlike what lies around it (the table) and unlike the wooden frame and pins: the
    keys. CIELAB chroma, not HSV saturation (a brightly lit yellow or orange key is no more saturated than red-brown wood, but far
    more chromatic); a pixel also counts with less chroma if its hue is far from the table's (blue, green, purple keys).
    -> (mask, hue deg, threshold used)."""
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    C = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    h, _, _ = _hsv(rgb)
    ring = _ring(region, 12)
    c_bg = float(np.percentile(C[ring], 90)) if ring.sum() > 50 else 25.0
    h_bg = _circ_mean(h[ring], C[ring]) if ring.sum() > 50 else 15.0
    thr = max(min_chroma, c_bg + margin)
    dh = np.abs(h - h_bg) % 360.0
    dh = np.minimum(dh, 360.0 - dh)
    m = region & (L >= min_l) & ((C >= thr) | ((C >= max(low_chroma, c_bg - 4.0)) & (dh > hue_away)))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    return m, h, thr


def _circ_mean(deg, w=None):
    a = np.radians(deg)
    w = np.ones_like(a) if w is None else w
    return float(np.degrees(np.arctan2((np.sin(a) * w).sum(), (np.cos(a) * w).sum())) % 360.0)


def _hue_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _hue_edges(hue, thr):
    """Pixels where the hue jumps by more than thr degrees to the right or down neighbour (both sides marked)."""
    def d(a, b):
        x = np.abs(a - b) % 360.0
        return np.minimum(x, 360.0 - x)

    e = np.zeros(hue.shape, bool)
    dx = d(hue[:, 1:], hue[:, :-1]) > thr
    dy = d(hue[1:, :], hue[:-1, :]) > thr
    e[:, 1:] |= dx
    e[:, :-1] |= dx
    e[1:, :] |= dy
    e[:-1, :] |= dy
    return e


def paired_face_cut(pieces, piece, typical):
    """Corroborate a joined outline using the pitch of the other visible bars."""
    lo, hi = piece["s"]
    # [src:measured] Most intact faces in the wrist views had similar widths and regular spacing.
    # Only use runs with internally consistent widths and inter-centre intervals.
    regular = [p for p in pieces if .82*typical < np.ptp(p["s"]) < 1.2*typical]
    centres = sorted(float(np.mean(p["s"])) for p in regular)
    intervals = [d for d in np.diff(centres) if typical < d < 1.55*typical]
    if len(intervals) < 3:
        return None
    pitch = float(np.median(intervals))
    if np.max(np.abs(np.array(intervals)-pitch)) > .10*pitch:
        return None
    # [src:measured] A joined pair in the wrist image spanned a face plus one interval.
    # Compare its centre to the neighbouring intact bars in measured pitches.
    if abs((hi-lo)-(typical+pitch)) > .15*pitch:
        return None
    centre = .5*(lo+hi)
    near = min(abs(centre-v) for v in centres)
    return centre if abs(near-1.5*pitch) < .14*pitch else None


def split_wide_faces(pieces, typical, cam, z_top, axis, origin, hue):
    """Separate neighbouring coloured faces when a thin stripe joins them in one component."""
    separated = []
    for piece in pieces:
        lo, hi = piece["s"]
        # [src:common-sense] Only re-examine a slab wide enough to contain two visually typical bars.
        if not 1.55*typical < hi-lo < 2.65*typical:
            separated.append(piece)
            continue
        v, u = np.nonzero(piece["mask"])
        cloud = cam.to_plane(u+.5, v+.5, z_top)[:, :2]
        pos = (cloud-origin) @ axis
        width = hi-lo
        middle = (hi+lo)/2
        # [src:hand-set] Estimate each putative face colour away from the uncertain boundary and the outer side walls.
        left = (pos > lo+.1*width) & (pos < middle-.12*width)
        right = (pos < hi-.1*width) & (pos > middle+.12*width)
        if not left.any() or not right.any():
            separated.append(piece)
            continue
        pix = hue[v, u]
        h0, h1 = _circ_mean(pix[left]), _circ_mean(pix[right])
        cut = paired_face_cut(pieces, piece, typical)
        if _hue_diff(h0,h1) >= 12:  # [src:hand-set] Check for two different surface colours.
            d0 = np.abs((pix-h0+180)%360-180)
            d1 = np.abs((pix-h1+180)%360-180)
            # [src:hand-set] Prefer a boundary supported by both face colours.
            cuts = np.linspace(middle-.15*width, middle+.15*width, 25)
            votes = [np.mean((d0 < d1) == (pos <= v)) for v in cuts]
            best = int(np.argmax(votes))
            # [src:hand-set] Require agreement between pixel class and side of the proposed cut.
            if votes[best] >= .78:
                cut = cuts[best]
        if cut is None:
            separated.append(piece)
            continue
        for side in (pos <= cut, pos > cut):
            mask = np.zeros_like(piece["mask"])
            mask[v[side],u[side]] = True
            bounds = tuple(np.percentile(pos[side], [3, 97]))
            separated.append({**piece, "P":cloud[side], "px":int(side.sum()), "mask":mask,
                              "s":bounds, "hue":_circ_mean(pix[side]), "border":_truncated(mask)})
    return separated


def keys_in_view(cam, rgb, region, z_top, hue_jump=20.0, min_frac=0.08, merge_hue=30.0):
    """Keys seen in one image: -> (list of Key with src=cam.name, info). region: the instrument's mask in this image.
    The vivid pixels, cut wherever the colour changes, fall apart into one connected piece per key (the gaps between keys and the
    colour changes from key to key both separate them); pieces of one colour that lie side by side in the row (a key split by a
    highlight) are one key. Each piece is cast onto the plane of the key tops; the row's direction is the line through the pieces."""
    m, hue, thr = vivid(rgb, region)
    info = {"thr": round(thr, 1), "px": int(m.sum())}
    if m.sum() < 200:
        return [], info
    m2 = m & ~_hue_edges(hue, hue_jump)
    m2 = cv2.erode(m2.astype(np.uint8), np.ones((2, 2), np.uint8))
    nl, lab, stats, _ = cv2.connectedComponentsWithStats(m2, 4)
    if nl <= 1:
        return [], info
    big = float(stats[1:, cv2.CC_STAT_AREA].max())
    pieces = []
    for li in range(1, nl):
        if stats[li, cv2.CC_STAT_AREA] < min_frac * big:
            continue
        vs, us = np.nonzero(lab == li)
        P = cam.to_plane(us + 0.5, vs + 0.5, z_top)
        ok = np.isfinite(P).all(1)
        if ok.sum() < 20:
            continue
        border = bool(vs.min() <= 1 or us.min() <= 1 or vs.max() >= m2.shape[0] - 2 or us.max() >= m2.shape[1] - 2)
        pieces.append({"P": P[ok, :2], "hue": _circ_mean(hue[vs[ok], us[ok]]), "px": int(ok.sum()), "mask": lab == li, "border": border})
    if len(pieces) < 2:
        info["n_pieces"] = len(pieces)
        return [], info
    C = np.array([p["P"].mean(0) for p in pieces])
    c = C.mean(0)
    # the keys lie side by side, each long across the row: the row's direction is square to the keys' own long axes (the line through
    # their middles is not it: keys of graduated length are lined up at one end, not on their middles)
    axes, wts = [], []
    for p in pieces:
        Q = p["P"] - p["P"].mean(0)
        ev, V = np.linalg.eigh(np.cov(Q.T))
        if ev[-1] > 2.0 * max(ev[0], 1e-12):
            a = V[:, -1] if V[1, -1] >= 0 else -V[:, -1]
            axes.append(a)
            wts.append(p["px"])
    if axes:
        A = np.array(axes)
        ang = 2.0 * np.arctan2(A[:, 1], A[:, 0])  # axial mean (directions without sign)
        m = math.atan2(float(np.average(np.sin(ang), weights=wts)), float(np.average(np.cos(ang), weights=wts))) / 2.0
        n = np.array([math.cos(m), math.sin(m)])
        e = np.array([n[1], -n[0]])
    else:
        e = (C[-1] - C[0]) / max(np.linalg.norm(C[-1] - C[0]), 1e-9)
    if e[0] < 0:  # left to right (env x grows to the robot's right)
        e = -e
    n = np.array([-e[1], e[0]])
    if n[1] < 0:
        n = -n  # along the keys, away from the robot
    for p in pieces:
        s = (p["P"] - c) @ e
        p["s"] = (float(np.percentile(s, 3)), float(np.percentile(s, 97)))
    # pieces of the same colour that overlap along the row are one key
    pieces.sort(key=lambda p: 0.5 * (p["s"][0] + p["s"][1]))
    keys_p = []
    for p in pieces:
        q = keys_p[-1] if keys_p else None
        ov = 0.0 if q is None else min(p["s"][1], q["s"][1]) - max(p["s"][0], q["s"][0])
        if q is not None and _hue_diff(p["hue"], q["hue"]) < merge_hue and ov > 0.5 * min(p["s"][1] - p["s"][0], q["s"][1] - q["s"][0]):
            q["P"] = np.concatenate((q["P"], p["P"]))
            q["px"] += p["px"]
            q["mask"] = q["mask"] | p["mask"]
            q["border"] = q["border"] or p["border"]
            q["s"] = (min(q["s"][0], p["s"][0]), max(q["s"][1], p["s"][1]))
            continue
        keys_p.append(dict(p))
    widths = np.array([q["s"][1] - q["s"][0] for q in keys_p])
    wmed = float(np.median(widths))
    keys_p = split_wide_faces(keys_p, wmed, cam, z_top, e, c, hue)
    # where the camera looks straight down, on the row's axis: the outline of a bar there has no side face in it
    nadir = cam.pos[:2] if hasattr(cam, "pos") else c
    s_nadir = float((np.asarray(nadir[:2]) - c) @ e)
    rows = []
    for q in keys_p:
        wd = q["s"][1] - q["s"][0]
        if wd < 0.4 * wmed:
            continue
        s, t = (q["P"] - c) @ e, (q["P"] - c) @ n
        s_lo, s_hi = float(np.percentile(s, 2)), float(np.percentile(s, 98))
        t_lo, t_hi = float(np.percentile(t, 2)), float(np.percentile(t, 98))
        s_out = 0.5 * (s_lo + s_hi)
        # common sense about such instruments: each bar is held by pins through it on its centre line. Pins are round holes in the
        # bar's colour; they sit on its top, so cast at the top height they give the centre line without the bar's side face, which a
        # view from above at an angle adds to the outline on the side towards the camera (up to ~6 mm for the outer bars).
        # Two pins that agree are trusted; one alone is not (a highlight or a gap can look like a hole).
        s_pin = None
        pins = _pins(q["mask"])
        if len(pins) >= 2:
            Pp = cam.to_plane(np.array([u for u, v in pins]), np.array([v for u, v in pins]), z_top)[:, :2]
            sp, tp = (Pp - c) @ e, (Pp - c) @ n
            okp = (sp > s_lo) & (sp < s_hi)
            sp, tp = sp[okp], tp[okp]
            if len(sp) >= 2 and np.ptp(sp) < 0.004 and np.ptp(tp) > 0.35 * (t_hi - t_lo):
                s_pin = float(np.mean(sp))
        rows.append((q, s_lo, s_hi, t_lo, t_hi, s_out, s_pin))
    # the outline's side-face shift grows with the distance from the nadir: fit it on the bars whose pins were seen, apply it to the rest
    fit = [(r[5] - s_nadir, r[6] - r[5]) for r in rows if r[6] is not None]
    k_shift = None
    if len(fit) >= 2:
        A = np.array([f[0] for f in fit])
        b = np.array([f[1] for f in fit])
        if np.ptp(A) > 0.03:
            k_shift = float(np.clip((A @ b) / max(A @ A, 1e-9), -0.08, 0.08))
    keys = []
    for q, s_lo, s_hi, t_lo, t_hi, s_out, s_pin in rows:
        if s_pin is not None:
            s_mid, how = s_pin, "pins"
        elif k_shift is not None:
            s_mid, how = s_out + k_shift * (s_out - s_nadir), "outline+shift"
        else:
            s_mid, how = s_out, "outline"
        cen = c + s_mid * e + 0.5 * (t_lo + t_hi) * n
        keys.append(Key(cen, float(z_top), n.copy(), t_hi - t_lo, s_hi - s_lo, q["hue"], cam.name, {"px": q["px"], "by": how, "border": q["border"],
                                                                                                   "shift_mm": round(1000 * (s_mid - s_out), 1)}))
    info["k_shift"] = None if k_shift is None else round(k_shift, 4)
    info.update(n=len(keys), n_pieces=len(pieces), wmed_cm=round(100 * wmed, 1), row_deg=round(math.degrees(math.atan2(e[1], e[0])), 1))
    return keys, info


def _pins(mask, min_px=25, max_frac=0.12, min_round=0.45):
    """Round holes inside a bar's mask (pins or nails through it): their centroids in pixels."""
    m = np.pad(mask.astype(np.uint8), 1)
    ff = m.copy()
    cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 1)
    holes = (ff == 0)[1:-1, 1:-1]
    nl, lab, st, cen = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 8)
    out = []
    area_key = float(mask.sum())
    for i in range(1, nl):
        a = float(st[i, cv2.CC_STAT_AREA])
        w, h = float(st[i, cv2.CC_STAT_WIDTH]), float(st[i, cv2.CC_STAT_HEIGHT])
        if a < min_px or a > max_frac * area_key:
            continue
        if a / (math.pi * 0.25 * max(w, h) ** 2) < min_round:
            continue
        out.append((float(cen[i][0]) + 0.5, float(cen[i][1]) + 0.5))
    return out


def _truncated(mask, px=3):
    return bool(mask[:px].any() or mask[-px:].any() or mask[:, :px].any() or mask[:, -px:].any())


def same_instrument(before, previous_mask, now, current_mask):
    """Check for a stationary row using corresponding features across its whole visible face."""
    # [src:hand-set] Ignore small contour changes where a detector includes background.
    mask = cv2.erode(previous_mask.astype(np.uint8),np.ones((3,3),np.uint8))
    overlap = mask.astype(bool) & current_mask
    if overlap.sum()<.6*max(previous_mask.sum(),current_mask.sum()):
        return False, 0
    grey = [cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2GRAY) for rgb in (before,now)]
    # [src:hand-set] Sample well-spaced corners over the mask and check both directions of correspondence.
    old = cv2.goodFeaturesToTrack(grey[0],maxCorners=100,qualityLevel=.015,minDistance=4,mask=overlap.astype(np.uint8))
    if old is None or len(old)<8:
        return False, 0
    new,valid,_ = cv2.calcOpticalFlowPyrLK(grey[0],grey[1],old,None)
    back,back_valid,_ = cv2.calcOpticalFlowPyrLK(grey[1],grey[0],new,None)
    a,b = old[:,0],new[:,0]
    ok = (valid[:,0]>0) & (back_valid[:,0]>0) & (np.linalg.norm(back[:,0]-a,axis=1)<1.)
    # [src:hand-set] The endpoints as well as the middle must agree to head-camera pixel precision.
    same = ok & (np.linalg.norm(b-a,axis=1)<1.25)
    vs,us = np.nonzero(overlap)
    coverage = np.ptp(a[same,0]) / max(np.ptp(us),1) if same.any() else 0.
    return bool(same.sum()>=8 and same.sum()>=.7*len(old) and coverage>.6), int(same.sum())


def complete_wrist_row(wrist, head):
    """Use the head camera to fill gaps or extend a clipped, otherwise regular wrist row."""
    if len(wrist) < 3:  # [src:common-sense] Need several observed faces to measure the pitch.
        return None
    along = np.median([k.along for k in wrist], axis=0)
    across = np.array([along[1], -along[0]])
    across /= max(np.linalg.norm(across), np.finfo(float).eps)
    if across[0] < 0:
        across = -across
    position = lambda k: float(k.centre @ across)
    ordered = sorted(wrist, key=position)
    positions = np.array([position(k) for k in ordered])
    spacing = np.diff(positions)
    pitch = float(np.median(spacing))
    width = float(np.median([k.width for k in ordered]))
    # [src:hand-set] Require a repeatable spacing at the scale of one observed face.
    if pitch <= 0 or not .7*width < pitch < 1.7*width or np.mean(abs(spacing-pitch)<.24*pitch)<.6:
        return None
    accepted = list(ordered)
    for k in sorted(head,key=position):
        dist = np.abs(np.array([position(v) for v in accepted])-position(k))
        # [src:hand-set] A separate key needs a centre one observed pitch away;
        # a fragment of an end face can extend beyond the wrist image by less.
        nearest = float(dist.min())
        if abs(nearest-pitch) < .26*pitch and k.width >= .4*width:
            accepted.append(k)
    return sorted(accepted, key=position)


def marked_plane(near_cam, near_rgb, near_region, far_cam, far_rgb, far_region, height, face_width):
    """Estimate the playing surface from corresponding pin centres on several visible bars."""
    from ..cameras import triangulate
    features = []
    for cam,rgb,region in ((near_cam,near_rgb,near_region),(far_cam,far_rgb,far_region)):
        mask, _, _ = vivid(rgb,region)
        # [src:hand-set] Close small breaks in coloured outlines and keep enclosed, rounded marks.
        closed = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)).astype(bool)
        uv = np.asarray(_pins(closed,min_px=6,max_frac=.09,min_round=.28)).reshape(-1,2)
        if len(uv)<4:  # [src:hand-set] Several different markings must support a common plane.
            return None, {}
        features.append((uv,cam.to_plane(uv[:,0],uv[:,1],height)))
    (a,pa),(b,pb) = features
    distances = np.linalg.norm(pa[:,None,:2]-pb[None,:,:2],axis=-1)
    points = []
    for i,j in enumerate(distances.argmin(axis=1)):
        # [src:common-sense] Require a mutual match local to one observed face.
        if i!=distances[:,j].argmin() or distances[i,j]>.7*face_width:
            continue
        rays = np.cross(near_cam.rays(*a[i]),far_cam.rays(*b[j]))
        if np.linalg.norm(rays)<.2:  # [src:hand-set] A shallow stereo angle gives poor height resolution.
            continue
        xyz,err = triangulate([near_cam,far_cam],[a[i],b[j]])
        _,_,d = far_cam.project(xyz)
        # [src:hand-set] Discard inconsistent intersections in far-camera pixel units.
        if np.isfinite(xyz).all() and d>0 and far_cam.K[0]*err/d<2.5:
            points.append(xyz)
    if len(points)<4:
        return None, {}
    xyz = np.array(points)
    z = np.median(xyz[:,2])
    # [src:hand-set] Agree on the plane within a small fraction of a visible face width.
    good = np.abs(xyz[:,2]-z)<.12*face_width
    if good.sum()<4 or good.mean()<.55 or np.ptp(xyz[good,0])<2*face_width:
        return None, {}
    return float(np.median(xyz[good,2])), {"pairs":int(good.sum()),"span":round(float(np.ptp(xyz[good,0])),3)}


def keys_job(est, head_cam, head_rgb, head_mask, top_view, top_rgb):
    """The keys from the instrument's estimate (skills.inspect with a top look): -> (keys left to right, info).
    The top-down wrist view gives the precise positions (and the count, when every key is inside it); the head view (whole instrument
    always in view, but keys ~12 px wide) the count otherwise and a fallback. The keys' top height is the hull's top, checked against
    a plane sweep of the coloured key pixels of the two views (insertion.plate_height): the sweep reads the rounded keys' coloured
    surface and supplies an independent check on the wrist silhouette. Each key's own top is read from the hull over its face when the hull is sound."""
    from ..insertion import plate_height

    info = {}
    z_hull = float(est.top)
    reg = None
    if top_view is not None and top_rgb is not None:
        reg = cv2.dilate(top_view.mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    z_top, hull_ok = z_hull, True
    if reg is not None:
        mt, _, _ = vivid(top_rgb, reg)
        mh, _, _ = vivid(head_rgb, head_mask)
        if mt.sum() > 500 and mh.sum() > 300:
            zs, iou, _ = plate_height([(top_view.cam, mt), (head_cam, mh)], z_lo=TZ + 0.005, z_hi=TZ + 0.12)
            info["z_sweep_mm"], info["sweep_iou"] = (None if zs is None else round(1000 * (zs - TZ), 1)), round(iou, 2)
            # The sweep follows the coloured surface; a contaminated wrist mask can make the hull too tall.
            # [src:hand-set] Require overlap between the two projected image masks.
            if zs is not None and iou > 0.4:
                crest = zs + SWEEP_TO_CREST
                # [src:hand-set] Compare independent visual height estimates before trusting the local hull.
                if z_hull - zs > 0.025 or zs - z_hull > 0.010:
                    z_top, hull_ok = crest, False
                elif crest < z_hull:
                    z_top, hull_ok = crest, False
    info["z_hull_mm"], info["z_used_mm"] = round(1000 * (z_hull - TZ), 1), round(1000 * (z_top - TZ), 1)
    kh, ih = keys_in_view(head_cam, head_rgb, head_mask, z_top)
    info["head"] = ih
    kt, it = [], {}
    if reg is not None:
        kt, it = keys_in_view(top_view.cam, top_rgb, reg, z_top)
        it["truncated"] = _truncated(top_view.mask)
        it["keys_at_border"] = sum(1 for k in kt if k.info.get("border"))
    info["top"] = it
    keys = kh
    # the head view's keys are ~12 px wide: a highlight along a key can split it in two there. Its count is only trusted over the
    # top view's when its keys are about as wide as the top view's
    w_t = float(np.median([k.width for k in kt])) if kt else 0.0
    w_h = float(np.median([k.width for k in kh])) if kh else 0.0
    head_sane = bool(kh) and (not kt or w_h >= 0.7 * w_t)
    info["head_sane"] = head_sane
    # [src:common-sense] A distant view can confirm a missing bar by its position
    # even when its colour mask is narrower than the near view's complete face.
    compare_rows = kt and kh and (it["keys_at_border"] or len(kh)>len(kt))
    completed = complete_wrist_row(kt, kh) if compare_rows else None
    if completed is not None:
        keys = completed
        info["head_additions"] = len(completed) - len(kt)
    elif kt and (len(kt) == len(kh) or not head_sane or it["keys_at_border"] == 0):
        keys = kt
    elif kt and kh:  # some key is cut by the top view's border: the head's keys, moved onto matching top-view keys
        out = []
        for a in kh:
            d = [float(np.linalg.norm(b.centre - a.centre)) for b in kt]
            j = int(np.argmin(d))
            out.append(kt[j] if d[j] < 0.5 * a.width and abs(kt[j].width - a.width) < 0.3 * a.width else a)
        keys = out
    # each key's top: the hull over the middle of its face
    P = est.points
    for kk in keys:
        if not hull_ok:
            break
        r = np.hypot(P[:, 0] - kk.centre[0], P[:, 1] - kk.centre[1])
        sel = r < 0.3 * kk.width
        if sel.sum() >= 3:
            kk.info["hull_top"] = round(float(np.percentile(P[sel, 2], 95)) + 0.5 * est.res, 4)
    if reg is not None and keys and w_t>0:
        height,marks = marked_plane(top_view.cam,top_rgb,reg,head_cam,head_rgb,head_mask,z_top,w_t)
        if height is not None:
            for key in keys:
                camera = head_cam if key.src==head_cam.name else top_view.cam
                # [src:model] Re-intersect the same rays with the stereo plane.
                scale = (height-camera.pos[2])/(key.top-camera.pos[2])
                key.centre = camera.pos[:2]+scale*(key.centre-camera.pos[:2])
                key.length *= scale
                key.width *= scale
                key.top = height
                key.info.pop("hull_top",None)
            info["marked_plane"] = {**marks,"above_table_mm":round(1000*(height-TZ),1)}
    keys.sort(key=lambda kk: float(kk.centre[0]))
    info["n"] = len(keys)
    info["src"] = sorted(set(kk.src for kk in keys))
    return keys, info


# ---------------------------------------------------------------------------------------------------------------- the striker


@dataclass
class Striker:
    head: np.ndarray  # (3,) centre of the ball
    u: np.ndarray  # (3,) unit along the handle, from the ball towards the handle's end
    r_head: float
    r_handle: float
    length: float  # ball centre to the handle's end
    g: float  # balance point: distance from the ball's centre along u
    info: dict = field(default_factory=dict)
    stand: tuple | None = None  # (from, to) along the handle (m from the ball's centre): something under it the fingers stay off
    lab: np.ndarray | None = None  # the ball's median CIELAB colour (OpenCV 8-bit) in the top view: to find it again in the hand

    def point(self, d):
        return self.head + d * self.u


def full_head_on_clipped_handle(view, st):
    """A clipped tip of the handle is usable when the round head is enclosed and its rim is visible."""
    if st is None or st.lab is None:
        return False
    u,v,depth = view.cam.project(st.head)
    if not np.isfinite(depth) or depth<=0:
        return False
    r=view.cam.K[0]*st.r_head/depth
    h,w=view.mask.shape
    if min(u,v,w-1-u,h-1-v)<=1.4*r:
        return False
    # [src:hand-set] Check the silhouette either side of the fitted rim across many bearings;
    # the attached handle may occlude a minority of directions.
    t=np.linspace(0,2*np.pi,32,endpoint=False)
    def ring(scale):
        x=np.rint(u-.5+scale*r*np.cos(t)).astype(int)
        y=np.rint(v-.5+scale*r*np.sin(t)).astype(int)
        return view.mask[y,x]
    return bool(np.mean(ring(.72)&~ring(1.3))>.55)


def same_head_colour(before,after):
    if before is None or before.lab is None:
        return True
    if after is None or after.lab is None:
        return False
    difference=(np.asarray(after.lab)-before.lab)*np.array([1/3,1,1])
    # [src:hand-set] Reuse the colour tolerance used to find the visible sphere in changing illumination.
    return bool(np.linalg.norm(difference)<26.)


def mask_end_disc(view, centre, radius):
    """Measure the enclosed circular end near the current ball projection."""
    cam = view.cam
    u, v, depth = cam.project(centre)
    if not np.isfinite(depth) or depth <= 0:
        return None
    expected = cam.K[0] * radius / depth
    mask = np.asarray(view.mask, dtype=np.uint8)
    height, width = mask.shape
    rows, columns = np.ogrid[:height, :width]
    # [src:hand-set] Search within a little over one apparent radius of the observed wide end.
    near = (rows+.5-v)**2 + (columns+.5-u)**2 <= (1.4*expected)**2
    if not np.any(near & (mask != 0)):
        return None
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(np.where(near, inside, 0)), mask.shape)
    r = float(inside[y,x])
    # [src:hand-set] Reject cropped ends and circles on a different scale from the measured shaft tip.
    if not .55*expected < r < 1.55*expected or min(y, x, height-1-y, width-1-x) < 1.4*r:
        return None
    # [src:hand-set] Sample the silhouette all around the disc; leave room for the shaft meeting one side.
    angles = np.linspace(0, 2*np.pi, 32, endpoint=False)
    def ring(scale):
        xs = np.rint(x+scale*r*np.cos(angles)).astype(int)
        ys = np.rint(y+scale*r*np.sin(angles)).astype(int)
        return mask[ys,xs] != 0
    if np.mean(ring(.8) & ~ring(1.28)) <= .56:
        return None
    return (x+.5,y+.5), r


def refine_tool_position(est, top_view, st):
    """Estimate the centre and physical radius before pickup in two calibrated images."""
    from ..cameras import triangulate
    far = next((v for v in (est.views or []) if v.name == "head"), None)
    if far is None:
        return st
    views = [top_view, far]
    discs = [mask_end_disc(v,st.head,st.r_head) for v in views]
    if any(d is None for d in discs):
        return st
    cams = [view.cam for view in views]
    pixels = [d[0] for d in discs]
    if np.linalg.norm(np.cross(cams[0].rays(*pixels[0]), cams[1].rays(*pixels[1]))) < .2:
        return st  # [src:hand-set] Require a stereo angle that resolves depth.
    point, _ = triangulate(cams,pixels)
    if not np.isfinite(point).all() or np.linalg.norm(point-st.head) > st.r_head:
        return st
    projections = [cam.project(point) for cam in cams]
    if min(p[2] for p in projections) <= 0:
        return st
    # [src:hand-set] The projected centre must agree with both pixel centres within the existing stereo tolerance.
    if max(np.hypot(p[0]-u,p[1]-v) for p,(u,v) in zip(projections,pixels)) > 2.5:
        return st
    radii = [d[1]*p[2]/cam.K[0] for d,p,cam in zip(discs,projections,cams)]
    radius = float(np.median([st.r_head, *radii]))
    # [src:model] A sphere above the calibrated tabletop keeps its centre at least one radius above it.
    point = cams[0].to_plane(*pixels[0], max(TZ+radius,float(point[2])))
    if not np.isfinite(point).all():
        return st
    end = st.point(st.length)
    direction = end-point
    length = np.linalg.norm(direction)
    if length <= radius:
        return st
    info = {**st.info, "tool_stereo": True, "radius_views_mm": np.round(1000*np.array(radii),2).tolist()}
    return replace(st, head=point, r_head=radius, length=length, u=direction/length, info=info)


def striker_job(est, top_view=None, top_rgb=None):
    """A ball-on-a-handle tool: from the top-down view when there is one (the mask there is precise; SAM's mask of the tool can include
    what it lies on, e.g. a small stand under the handle), else from the hull. -> (Striker, info) or (None, info)."""
    if top_view is not None and top_view.mask.sum() >= 150:
        st, info = striker_from_top(est, top_view, top_rgb)
        clipped = _truncated(top_view.mask)
        if st is not None and (not clipped or full_head_on_clipped_handle(top_view,st)):
            info["clipped_shaft"] = clipped
            st = refine_tool_position(est,top_view,st)
            return st, st.info
        why = "clipped head" if clipped and st is not None else info.get("why")
    else:
        why = "no usable top view"
    st, info = striker_from_hull(est)
    info["top_failed"] = why
    return st, info


def striker_from_top(est, view, rgb=None, bin_w=0.003):
    """The tool seen from straight above. Along the main axis of its mask (cast to the table plane at the ball's height): the two ends;
    the ball is the end that stays wide over the measured end section (a handle's end is narrow); its centre and radius from the disc that fits
    deepest inside the mask there. The handle runs from the ball to the far end; its width is that of the narrow part of the mask
    (anything much wider in the middle is something the handle lies on, e.g. a stand: kept as an interval the fingers stay off).
    Heights: the ball rests on the table unless the hull says its top is higher; the handle's rise from the hull points over it."""
    cam, M = view.cam, view.mask
    info = {"src": "top"}
    z = TZ  # [src:calib] first cast onto the table plane; the second pass casts at the ball's centre height measured in the first
    vs, us = np.nonzero(M)
    for _ in range(2):
        P = cam.to_plane(us + 0.5, vs + 0.5, z)[:, :2]
        c = np.median(P, 0)
        e = np.linalg.eigh(np.cov((P - c).T))[1][:, -1]
        n = np.array([-e[1], e[0]])
        s, t = (P - c) @ e, (P - c) @ n
        lo, hi = float(np.percentile(s, 0.3)), float(np.percentile(s, 99.7))
        nb = max(4, int(math.ceil((hi - lo) / bin_w)))
        k = np.clip(((s - lo) / bin_w).astype(int), 0, nb - 1)
        width = np.zeros(nb)
        for b in range(nb):
            sel = k == b
            if sel.sum() >= 3:
                width[b] = float(np.percentile(t[sel], 97) - np.percentile(t[sel], 3))
        m_end = max(2, int(round(END_FRAC * (hi - lo) / bin_w)))
        w_lo, w_hi = float(np.median(width[:m_end])), float(np.median(width[-m_end:]))
        head_lo = w_lo > w_hi
        if max(w_lo, w_hi) < 1.4 * min(w_lo, w_hi) + 1e-4:
            info["why"] = f"no wide end ({w_lo:.4f} vs {w_hi:.4f})"
            return None, info
        # the ball: the deepest point of the mask near that end
        ball_w = BALL_FRAC * (hi - lo)
        end_sel = (s < lo + ball_w) if head_lo else (s > hi - ball_w)
        dt = cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 5)
        cand = np.zeros(M.shape, bool)
        cand[vs[end_sel], us[end_sel]] = True
        dtc = np.where(cand, dt, 0.0)
        v0, u0 = np.unravel_index(int(np.argmax(dtc)), dtc.shape)
        rpx = float(dtc[v0, u0]) + 0.5
        r = 0.0  # [src:calib] start from the table plane: r = rpx * distance / focal length settles in a few rounds
        for _ in range(3):
            pc = cam.to_plane(np.array([u0 + 0.5]), np.array([v0 + 0.5]), TZ + r)[0]
            dist = float(np.linalg.norm(pc - cam.pos))
            r = rpx * dist / float(cam.K[0])
        z = TZ + r
    head = np.array([pc[0], pc[1], TZ + r])
    # the hull says how high the ball's top is (it may rest on something)
    P3 = np.asarray(est.points, dtype=np.float64)
    near = np.hypot(P3[:, 0] - head[0], P3[:, 1] - head[1]) < 0.6 * r
    if near.sum() >= 3:
        top = float(np.percentile(P3[near, 2], 95)) + 0.5 * est.res
        info["hull_ball_top_mm"] = round(1000 * (top - TZ), 1)
        if top - 2 * r > TZ + 0.006:
            head[2] = top - r
    far = np.array([c[0], c[1]]) + (hi if head_lo else lo) * e
    u2 = far - head[:2]
    length = float(np.linalg.norm(u2))
    u2 /= max(length, 1e-9)
    # widths along the handle, measured from the ball's centre
    sh = (P - head[:2]) @ u2
    th = (P - head[:2]) @ np.array([-u2[1], u2[0]])
    nb = max(4, int(math.ceil(length / bin_w)))
    kb = np.clip((sh / bin_w).astype(int), 0, nb - 1)
    wid = np.full(nb, np.nan)
    for b in range(nb):
        sel = (kb == b) & (sh > 0)
        if sel.sum() >= 3:
            wid[b] = float(np.percentile(th[sel], 97) - np.percentile(th[sel], 3))
    d_axis = (np.arange(nb) + 0.5) * bin_w
    rod = (d_axis > r + 0.01) & (d_axis < length - 0.008) & np.isfinite(wid)
    if rod.sum() < 5:
        info["why"] = "no handle"
        return None, info
    w0 = float(np.percentile(wid[rod], 30))
    wide = rod & (wid > max(1.8 * w0, w0 + 0.008))  # something the handle lies on (much wider than the handle)
    w_rod = float(np.median(wid[rod & ~wide])) if (rod & ~wide).sum() >= 3 else w0
    r_handle = max(0.0015, 0.5 * w_rod)
    stand = None
    if wide.sum() >= 2:
        idx = np.nonzero(wide)[0]
        stand = (float(d_axis[idx.min()] - 0.5 * bin_w), float(d_axis[idx.max()] + 0.5 * bin_w))
    # the handle's rise: hull points over its axis before anything it lies on
    s_end = stand[0] - 0.005 if stand else length - 0.01
    lat = np.abs((P3[:, :2] - head[:2]) @ np.array([-u2[1], u2[0]]))
    sa = (P3[:, :2] - head[:2]) @ u2
    sel = (lat < max(0.006, 1.5 * r_handle)) & (sa > r + 0.012) & (sa < s_end)
    tilt = 0.0
    if sel.sum() >= 8 and np.ptp(sa[sel]) > 0.02:
        A = np.stack((sa[sel], np.ones(sel.sum())), 1)
        zt = P3[sel, 2] + 0.5 * est.res
        slope, icpt = np.linalg.lstsq(A, zt, rcond=None)[0]
        tilt = float(np.clip(math.atan(slope), math.radians(-12.0), math.radians(12.0)))
        info["hull_handle_top_mm"] = [round(1000 * (icpt + slope * x - TZ), 1) for x in (r + 0.015, s_end)]
    u = np.array([u2[0] * math.cos(tilt), u2[1] * math.cos(tilt), math.sin(tilt)])
    Vh = 4.0 / 3.0 * math.pi * r ** 3
    Ls = max(0.0, length - r)
    Vs = math.pi * r_handle ** 2 * Ls
    g = Vs * (r + 0.5 * Ls) / max(Vh + Vs, 1e-12)
    st = Striker(head, u, r, r_handle, length, g, info)
    st.stand = stand
    if rgb is not None:  # the ball's colour: the inner part of its disc in the top view
        disc = np.zeros(M.shape, np.uint8)
        cv2.circle(disc, (int(u0), int(v0)), max(2, int(0.6 * rpx)), 1, -1)
        sel = (disc > 0) & M
        if sel.sum() >= 15:
            labi = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
            st.lab = np.median(labi[sel], 0)
            info["lab"] = np.round(st.lab, 1).tolist()
    info.update(head=np.round(head, 4).tolist(), u=np.round(u, 3).tolist(), r_head_mm=round(1000 * r, 1), r_handle_mm=round(1000 * r_handle, 1),
                length_cm=round(100 * length, 1), g_cm=round(100 * g, 2), tilt_deg=round(math.degrees(tilt), 1),
                stand_cm=None if stand is None else [round(100 * stand[0], 1), round(100 * stand[1], 1)], ends_mm=[round(1000 * w_lo, 1), round(1000 * w_hi, 1)])
    return st, info


def striker_from_hull(est):
    """A ball-on-a-handle tool from its hull points alone (no top view). -> (Striker, info) or (None, info)."""
    P = np.asarray(est.points, dtype=np.float64)
    hb = handle_and_body(P, slice_len=0.006, wide=0.6)
    info = {"src": "hull", "n_pts": int(len(P))}
    if hb is None:
        info["why"] = "no ball and handle in the shape"
        return None, info
    axis = np.asarray(hb["axis"], dtype=np.float64)  # handle -> body
    u = -axis / np.linalg.norm(axis)
    body = np.asarray(hb["body"], dtype=np.float64)
    r_head = float(hb["half"])
    s = (P - body) @ u
    near = np.abs(s) <= max(r_head, 0.008)
    head = body.copy()
    if near.sum() >= 5:
        top = float(np.percentile(P[near, 2], 98)) + 0.5 * est.res
        head[2] = max(TZ + 0.6 * r_head, top - r_head)
    s = (P - head) @ u
    length = float(np.percentile(s[s > 0], 99)) if (s > 0).sum() > 10 else float(hb["handle_len"]) + r_head
    sel = (s > r_head + 0.015) & (s < length - 0.01)
    if sel.sum() >= 5:
        area = sel.sum() * est.res ** 3 / max(1e-3, float(s[sel].max() - s[sel].min()))
        r_handle = max(0.002, math.sqrt(area / math.pi) - 0.5 * est.res)
    else:  # the handle is not in the hull: no shape to go by (no ratio is assumed); the script looks again
        info["why"] = "handle not seen"
        return None, info
    Vh = 4.0 / 3.0 * math.pi * r_head ** 3
    Ls = max(0.0, length - r_head)
    Vs = math.pi * r_handle ** 2 * Ls
    g = Vs * (r_head + 0.5 * Ls) / max(Vh + Vs, 1e-12)
    st = Striker(head, u, r_head, r_handle, length, g, info)
    st.stand = None
    info.update(head=np.round(head, 4).tolist(), u=np.round(u, 3).tolist(), r_head_mm=round(1000 * r_head, 1), r_handle_mm=round(1000 * r_handle, 1),
                length_cm=round(100 * length, 1), g_cm=round(100 * g, 2), tilt_deg=round(math.degrees(math.asin(max(-1.0, min(1.0, u[2])))), 1))
    return st, info
