"""Perception for the peg-toy script (play_stacking_toy: 'Place all <pieces> onto the correct <pegs>.'). Worker-thread jobs, no agent
state. Inputs: head / wrist RGB, camera poses (FK x hand-eye), SAM 3 masks. Nothing here reads assets or layouts.

- head_job: the pieces (the instruction's noun phrase) and the pegs in the head image; the board is the big thing the pegs stand on.
- kinds: pieces grouped by appearance (colour + size + outline), so that "how many of each kind" is a count over what is seen.
- pegs_job: each peg is an upright thin rod: its axis (x, y) from the centre lines of its masks in several calibrated views (the plane
  through each camera and the image line must contain the vertical axis), its tip height from the top of the masks.
- piece_job: a close wrist view of one piece (taken from above it, before the grasp) + its head mask -> the footprint of a flat body
  (planar.footprint: in every view, table point and top point inside the mask), its thickness by the views' agreement, its centre.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from rdskills import calib, planar as PL, seg as SG
from rdskills.skills import lab_of

TZ = calib.TABLE_Z


def singular(phrase):
    """'stacking toy pieces' -> 'stacking toy piece'; 'pegs' -> 'peg' (plural of the head noun only)."""
    w = str(phrase).strip().split()
    if not w:
        return str(phrase)
    last = w[-1]
    if last.endswith("ies") and len(last) > 4:
        last = last[:-3] + "y"
    elif last.endswith(("ches", "shes", "xes", "sses")):
        last = last[:-2]
    elif last.endswith("s") and not last.endswith("ss"):
        last = last[:-1]
    return " ".join(w[:-1] + [last])


# ---------------------------------------------------------------------- the head look


def _thin_vertical(m, max_w=14, min_h=5, ratio=1.3, min_px=12):
    """A peg-like mask in an image: narrow (rows at most max_w px wide), taller than wide (by `ratio`)."""
    vs, us = np.nonzero(m)
    if len(vs) < min_px:
        return False
    h = vs.max() - vs.min() + 1
    w = us.max() - us.min() + 1
    widths = np.bincount(vs - vs.min())
    return h >= min_h and h >= ratio * w and np.median(widths[widths > 0]) <= max_w


def head_job(cam, rgb, piece_prompts, peg_prompts, exclude, piece_thr=0.5, peg_thr=0.2):
    """-> dict(pieces=[(score, mask, prompt)], pegs=[(score, mask)], board=mask or None).
    Pieces: masks for the piece phrase above piece_thr, on the table, not the robot (exclude), not the board (a mask that holds the pegs),
    not much bigger than the typical piece. Pegs: thin upright masks for the peg noun (held-out SAM scores 0.26-0.69 for real pegs; the
    shape, the board and the width filters below reject the low-score blobs)."""
    seg = SG.segmenter()
    texts = list(dict.fromkeys(list(piece_prompts) + list(peg_prompts)))
    res = seg.many(rgb, texts, 0.1, 15)
    pegs = []
    for t in peg_prompts:
        sc, ms = res[t]
        for s, m in zip(sc, ms):
            if s < peg_thr:
                continue
            if exclude is not None and (m & exclude).sum() > 0.3 * m.sum():
                continue
            # a short peg far from the head camera is a few pixels tall: only roughly upright there
            if m.sum() > 1500 or not _thin_vertical(m, ratio=1.15 if s < 0.4 else 0.8, min_px=10):
                continue
            ok, xy = SG.on_table(cam, m, z=TZ)  # [src:calib] (only the "on the table" test)
            if ok:
                pegs.append((float(s), m))
    pegs = SG.dedup(sorted(pegs, key=lambda c: -c[0]), overlap=0.5)
    if len(pegs) >= 3:  # about as thick as the others (a piece standing on its edge, two pegs in one mask, ...)
        ws = [_width(m) for _, m in pegs]
        med = float(np.median(ws))
        pegs = [p for p, w in zip(pegs, ws) if w <= 1.7 * med + 1.0]
    cands = []
    for t in piece_prompts:
        sc, ms = res[t]
        for s, m in zip(sc, ms):
            if s < 0.25:
                continue
            if exclude is not None:
                if (m & exclude).sum() > 0.3 * m.sum():
                    continue
                m = m & ~exclude
            if m.sum() < 40:
                continue
            ok, xy = SG.on_table(cam, m, z=TZ)  # [src:calib] (only the "on the table" test)
            if ok:
                cands.append((float(s), m, t))
    cands = SG.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.6)
    board = None
    rest = []
    for c in cands:
        holds = sum(int((c[1] & cv2.dilate(p[1].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).sum() > 0.3 * p[1].sum()) for p in pegs)
        if holds >= 2 and (board is None or c[1].sum() > board.sum()):
            board = c[1]
            continue
        rest.append(c)
    if board is not None:  # a peg stands on the board: the bottom of its mask is on (or just at the edge of) the board
        near = cv2.dilate(board.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        keep = []
        for p in pegs:
            vs, us = np.nonzero(p[1])
            sel = vs >= vs.max() - 1
            if near[vs[sel], us[sel]].any():
                keep.append(p)
        pegs = keep
    strong = [c for c in rest if c[0] >= piece_thr]
    if strong:
        med = float(np.median([c[1].sum() for c in strong]))
        strong = [c for c in strong if c[1].sum() <= 3.0 * med and c[1].sum() >= 0.25 * med]
    if board is not None:
        strong = [c for c in strong if (c[1] & board).sum() < 0.5 * c[1].sum()]
    return {"pieces": strong, "pegs": pegs, "board": board}


def _width(m):
    """Median row width of a mask (px)."""
    vs, us = np.nonzero(m)
    if len(vs) == 0:
        return 0.0
    w = [us[vs == v].max() - us[vs == v].min() + 1 for v in np.unique(vs)]
    return float(np.median(w))


def piece_features(cam, rgb, mask, h_guess):
    """Appearance of a piece: median Lab, footprint area (m^2) and compactness on the table plane (head view, cone cut at h_guess: the
    pieces' thickness measured on the head's monocular depth map, the same for all so that their areas compare)."""
    lab = lab_of(rgb, mask)
    P = cam.mask_points_on_plane(mask, TZ + 0.5 * h_guess)
    c = np.nanmedian(P, 0)[:2]
    r = PL.footprint([(cam, mask, None)], h_guess, c, span=0.16, res=0.001)
    area = max(r.area, 1e-6)
    F = r.img.astype(np.uint8)
    cnts, _ = cv2.findContours(F, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    per = max((cv2.arcLength(k, True) for k in cnts), default=1.0) * r.res
    compact = 4 * math.pi * area / max(per * per, 1e-9)
    return {"lab": None if lab is None else np.asarray(lab, dtype=np.float64), "area": float(area), "compact": float(compact), "xy": r.centroid() if r.img.any() else c}


def colour_dist(l1, l2):
    """Colour difference that tolerates shading: the hue angle (weighted by the smaller chroma) counts fully, the chroma and the lightness
    (which glare and shadows change most: one blue piece read chroma 52 and 87 on one table) little. OpenCV 8-bit Lab.
    Held-out: one kind under different light < 10, different kinds 25+."""
    a1, b1, a2, b2 = l1[1] - 128.0, l1[2] - 128.0, l2[1] - 128.0, l2[2] - 128.0
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    dh = abs((math.atan2(b1, a1) - math.atan2(b2, a2) + math.pi) % (2 * math.pi) - math.pi)
    return math.sqrt((min(c1, c2) * dh) ** 2 + (0.2 * (c1 - c2)) ** 2 + (0.12 * (l1[0] - l2[0])) ** 2)


def _pair_score(a, b, col_tol=15.0, area_tol=1.35, compact_tol=0.25):
    if a["lab"] is None or b["lab"] is None:
        return 9.0
    dc = colour_dist(a["lab"], b["lab"])
    ar = max(a["area"], b["area"]) / max(min(a["area"], b["area"]), 1e-9)
    return math.sqrt((dc / col_tol) ** 2 + (math.log(ar) / math.log(area_tol)) ** 2 + ((a["compact"] - b["compact"]) / compact_tol) ** 2)


def kinds(feats, n_max=None):
    """Group pieces that look alike (same colour, size and outline; single linkage below score 1). n_max: at most this many groups
    (a toy has one peg per kind: with n pegs seen, the most alike groups are merged until n are left). -> index lists, largest first."""
    n = len(feats)
    S = np.full((n, n), 9.0)
    for i in range(n):
        for j in range(i + 1, n):
            S[i, j] = S[j, i] = _pair_score(feats[i], feats[j])
    groups = [[i] for i in range(n)]

    def link(g, h):
        return min(S[i, j] for i in g for j in h)

    while len(groups) > 1:
        best = min(((link(groups[a], groups[b]), a, b) for a in range(len(groups)) for b in range(a + 1, len(groups))), key=lambda t: t[0])
        if best[0] >= 1.0 and (n_max is None or len(groups) <= n_max):
            break
        _, a, b = best
        groups[a] = groups[a] + groups[b]
        del groups[b]
    return sorted(groups, key=lambda g: -len(g))


def peg_coarse(cam, mask, z_foot):
    """A peg's axis from one (head) mask: the bottom of the mask is where it stands (on the board: z_foot = its measured top) -> (x, y)."""
    vs, us = np.nonzero(mask)
    vb = vs.max()
    ub = us[vs >= vb - 1].mean()
    p = cam.to_plane(np.array([ub + 0.5]), np.array([vb + 0.5]), z_foot)[0]
    return p[:2]


# ---------------------------------------------------------------------- pegs from several views


def up_dir(cam, xy, z0=TZ + 0.01, z1=TZ + 0.06):
    """The image direction in which a vertical line at xy goes up (unit (du, dv)), and its two end pixels."""
    u, v, d = cam.project(np.array([[xy[0], xy[1], z0], [xy[0], xy[1], z1]]))
    e = np.array([u[1] - u[0], v[1] - v[0]])
    return e / max(np.linalg.norm(e), 1e-9), np.array([u[0], v[0]]), np.array([u[1], v[1]]), d


def centre_line(mask, up, min_bins=4, bin_px=2.0):
    """Centre line of a thin upright mask whose axis runs along the image direction `up` (the camera may be rolled): the mask's
    pixels in coordinates s (along up) and t (across), the middle of t in bins of s. -> (S, T, width, up, across) or None."""
    vs, us = np.nonzero(mask)
    if len(vs) < 8:
        return None
    n = np.array([-up[1], up[0]])
    P = np.stack((us + 0.5, vs + 0.5), 1)
    s, t = P @ up, P @ n
    k = np.floor((s - s.min()) / bin_px).astype(int)
    S, T, W = [], [], []
    for b in np.unique(k):
        sel = k == b
        if sel.sum() < 2:
            continue
        S.append(float(s[sel].mean()))
        T.append(0.5 * float(t[sel].min() + t[sel].max()))
        W.append(float(t[sel].max() - t[sel].min()) + 1.0)
    S, T, W = np.array(S), np.array(T), np.array(W)
    if len(S) < min_bins:
        return None
    med = np.median(W)
    ok = (W <= 1.6 * med + 2) & (W >= 0.4 * med)
    if ok.sum() < min_bins:
        return None
    return S[ok], T[ok], float(med), up, n


def _line_plane(cam, cl):
    """Fit t = a s + b to the centre points; the plane through the camera and that image line: (normal, point, top pixel, rms px)."""
    S, T, _, up, n = cl
    A = np.stack((S, np.ones_like(S)), 1)
    (a, b), *_ = np.linalg.lstsq(A, T, rcond=None)
    ends = []
    for sv in (float(S.min()), float(S.max())):
        ends.append(sv * up + (a * sv + b) * n)
    p0 = cam.pos + cam.rays(np.array([ends[0][0]]), np.array([ends[0][1]]))[0]
    p1 = cam.pos + cam.rays(np.array([ends[1][0]]), np.array([ends[1][1]]))[0]
    nn = np.cross(p0 - cam.pos, p1 - cam.pos)
    nn /= np.linalg.norm(nn)
    resid = float(np.sqrt(np.mean((T - (a * S + b)) ** 2)))
    s_top = float(S.max()) + 1.0  # the last bin's centre is ~1 px below the mask's end
    top = s_top * up + (a * s_top + b) * n
    return nn, cam.pos.copy(), top, resid


def _thin(m, max_w=40, ratio=1.3):
    """A rod-like mask at any image orientation: min-area rectangle long >= ratio x short, short <= max_w px."""
    vs, us = np.nonzero(m)
    if len(vs) < 12:
        return False
    (cx, cy), (w, h), _ = cv2.minAreaRect(np.stack((us, vs), 1).astype(np.float32))
    lo, hi = min(w, h) + 1, max(w, h) + 1
    return hi >= ratio * lo and lo <= max_w


def _peg_cands(cam, rgb, prompts, self_mask, thr=0.12):
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), thr, 12)
    out = []
    for t in prompts:
        sc, ms = res[t]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            if m.sum() < 15 or m.sum() > 12000:
                continue
            if not _thin(m):
                continue
            out.append((float(s), m))
    return SG.dedup(sorted(out, key=lambda c: -c[0]), overlap=0.5)


def pegs_job(views, coarse, prompts, z_foot):
    """Pegs from several calibrated views. views: [(cam, rgb, self_mask, name, masks_or_None)] (masks given: the head's peg masks, in the
    order of `coarse`); coarse: [(x, y)] first guesses (head). For each peg: the mask in each view nearest the projection of its guessed
    axis, the axis (x, y) as the least-squares point of the planes (camera + image centre line) at mid height, the tip height from the
    top of each mask (the ray's closest point to the axis). -> [dict(xy, tip, n, info)] in the order of `coarse`."""
    per_view = []
    for cam, rgb, self_mask, name, given in views:
        cands = None if given is not None else _peg_cands(cam, rgb, prompts, self_mask)
        per_view.append((cam, rgb, self_mask, name, given, cands))
    out = []
    for k, xy0 in enumerate(coarse):
        xy0 = np.asarray(xy0, dtype=np.float64)
        obs = []
        info = {}
        diam = None  # the peg's thickness from the first (head) view: wrist masks much wider than that are something else
        for cam, rgb, self_mask, name, given, cands in per_view:
            up, p0, p1, dd = up_dir(cam, xy0, z_foot, z_foot + 0.06)
            if not (dd > 0.02).all():
                continue
            across = np.array([-up[1], up[0]])
            rng = float(np.linalg.norm(cam.pos - np.array([xy0[0], xy0[1], z_foot + 0.03])))
            if given is not None:
                m = given[k] if k < len(given) else None
                src = "given"
            else:
                best = None
                w_max = 2.2 * diam * cam.K[0] / rng + 3.0 if diam is not None else 1e9
                w_min = 0.45 * diam * cam.K[0] / rng if diam is not None else 0.0
                for s, mm in cands:
                    vs, us = np.nonzero(mm)
                    P = np.stack((us + 0.5, vs + 0.5), 1) - p0
                    along = P @ up
                    seg_len = float(np.linalg.norm(p1 - p0))
                    inside = (along > -0.6 * seg_len) & (along < 1.8 * seg_len)
                    if inside.sum() < 0.5 * len(P):
                        continue
                    cl = centre_line(mm, up)
                    if cl is None or cl[2] > w_max or cl[2] < w_min:
                        continue
                    if _line_plane(cam, cl)[3] > 1.5:  # not one straight rod (two things, a rod and its shadow, ...)
                        continue
                    dist = float(np.median(np.abs(P[inside] @ across)))
                    score = dist - 3.0 * s
                    if best is None or score < best[0]:
                        best = (score, mm, s, dist)
                m, src = (best[1], f"sam{best[2]:.2f}") if best is not None and best[3] < 25 else (None, None)
            if m is None:
                continue
            cl = centre_line(m, up)
            if cl is None:
                continue
            nn, c, top, resid = _line_plane(cam, cl)
            if diam is None:
                diam = cl[2] * rng / cam.K[0]
            obs.append({"cam": cam, "n": nn, "c": c, "resid": resid, "top": top, "w": cl[2], "name": name, "src": src})
            info[name] = {"src": src, "resid": round(resid, 2), "w": round(cl[2], 1)}
        if not obs:
            out.append({"xy": xy0, "tip": None, "n": 0, "info": info})
            continue
        # axis: sum over views of (n . ((x, y, zm) - c))^2 -> linear least squares in x, y
        zm = z_foot + 0.025  # [src:hand-set] a height on every peg (for an upright axis the result does not depend on it)
        A = np.array([[o["n"][0], o["n"][1]] for o in obs])
        b = np.array([o["n"] @ o["c"] - o["n"][2] * zm for o in obs])
        if len(obs) >= 2 and abs(np.linalg.det(A.T @ A)) > 1e-6:
            xy = np.linalg.lstsq(A, b, rcond=None)[0]
            if len(obs) >= 3:  # one view that disagrees (a wrong mask): leave it out if the others agree without it
                r = np.abs(A @ xy - b)
                j = int(np.argmax(r))
                keep = [i for i in range(len(obs)) if i != j]
                xy2 = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
                if r[j] > 0.003 and np.abs(A[keep] @ xy2 - b[keep]).max() < 0.0015 and abs(np.linalg.det(A[keep].T @ A[keep])) > 1e-6:
                    info["dropped"] = obs[j]["name"]
                    xy = xy2
                    obs = [obs[i] for i in keep]
        else:  # one view: the point of its plane nearest the guess
            n2 = A[0] / max(np.linalg.norm(A[0]), 1e-9)
            xy = xy0 - n2 * ((A[0] @ xy0 - b[0]) / max(np.linalg.norm(A[0]), 1e-9))
        tips = []
        for o in obs:
            cam = o["cam"]
            d = cam.rays(np.array([o["top"][0]]), np.array([o["top"][1]]))[0]
            dh = d[:2]
            t = float((xy - cam.pos[:2]) @ dh / max(dh @ dh, 1e-9))
            elev = math.degrees(math.asin(min(1.0, abs(d[2]))))
            tips.append((cam.pos[2] + t * d[2], elev, o["name"]))
        low = [t for t in tips if t[1] < 50.0] or tips  # steep views place the tip badly (along their ray)
        tip = float(np.median([t[0] for t in low]))
        info["tips"] = [(round(t[0] - TZ, 4), round(t[1]), t[2]) for t in tips]
        out.append({"xy": np.asarray(xy, dtype=np.float64), "tip": tip, "n": len(obs), "info": info})
    return out


# ---------------------------------------------------------------------- one piece, close


def _iou(a, b, valid):
    i = (a & b & valid).sum()
    u = ((a | b) & valid).sum()
    return float(i) / max(1, int(u))


def piece_job(cam_w, rgb_w, self_mask, prompts, head, head_mask, head_excl, near_xy, h_known=None, span=0.16, res=0.0005, h_coarse=0.0):
    """The footprint of one flat piece from a close wrist view (+ its head mask). -> dict or None:
    raster (planar.Raster), centre (footprint centroid = where its hole is for a piece made to go on a peg: the middle of the outline),
    h (thickness used), h_fit (thickness the views agree best on, or None), iou (head vs wrist footprints), mask (wrist), sam score."""
    seg = SG.segmenter()
    res_w = seg.many(rgb_w, list(prompts), 0.1, 30)
    best = None
    for t in prompts:
        sc, ms = res_w[t]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            if m.sum() < 200:
                continue
            P = cam_w.mask_points_on_plane(m, TZ + 0.006)
            c = np.nanmedian(P, 0)[:2]
            d = float(np.linalg.norm(c - near_xy))
            if d > 0.045:
                continue
            val = d - 0.01 * float(s)
            if best is None or val < best[0]:
                best = (val, m, float(s), c)
    if best is None:
        return None
    _, m, s, c = best
    border = bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())
    wv = (cam_w, m, self_mask)
    hv = (head, head_mask, head_excl) if head_mask is not None else None
    h_fit, iou_best = None, None
    if hv is not None:
        scores = []
        for h in np.arange(0.004, 0.0405, 0.001):  # [src:hand-set] thicknesses tried: 4-40 mm (was 6-30 mm)
            Fw = PL.footprint([wv], h, c, span=span, res=0.001)
            Fh = PL.footprint([hv], h, c, span=span, res=0.001)
            scores.append((_iou(Fw.img, Fh.img, Fw.valid & Fh.valid), float(h)))
        iou_best, h_fit = max(scores)
    # [src:measured] the thickness: known from earlier pieces of the kind, else fitted here (head vs wrist footprints), else the head's
    #   monocular estimate (was a fixed 1.2 cm)
    h = h_known if h_known is not None else (h_fit if h_fit is not None else float(h_coarse))
    Fw = PL.footprint([wv], h, c, span=span, res=res)
    views = [wv]
    iou = None
    if hv is not None:
        Fh = PL.footprint([hv], h, c, span=span, res=res)
        iou = _iou(Fw.img, Fh.img, Fw.valid & Fh.valid)
        if iou > 0.7:
            views = [wv, hv]
    F = PL.footprint(views, h, c, span=span, res=res) if len(views) > 1 else Fw
    if not F.img.any():
        return None
    filled = _fill(F.img)
    F = PL.Raster(filled, F.centre, F.span, F.res, F.valid)
    return {"raster": F, "centre": F.centroid(), "area": F.area, "h": float(h), "h_fit": h_fit, "iou_fit": iou_best, "iou": iou, "mask": m,
            "sam": s, "n_views": len(views), "border": border}


def _fill(img):
    """Fill holes (the hole in the middle of a piece, specks of glare): the outer outline's inside."""
    F = img.astype(np.uint8)
    cnts, _ = cv2.findContours(F, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(F)
    if cnts:
        k = max(cnts, key=cv2.contourArea)
        cv2.drawContours(out, [k], -1, 1, -1)
    return out.astype(bool)
