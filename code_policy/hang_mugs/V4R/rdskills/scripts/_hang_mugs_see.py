"""Perception for hanging cups by their handles on a peg rack, from RGB and calibration only (no mesh, no asset data).

Rack: a visual hull of the head camera's rack mask and two wrist views from the front left and front right; in it the vertical pole
(the tallest column of voxels) and the pegs (elongated clusters away from the pole that point outwards from it), each as an axis line
from the pole's surface to its tip. Common-sense prior only: a cup tree is an upright pole with straight pegs.
Cup: from its hull (head + a low and a top wrist look): the body circle (robust circle fit to the outline, the handle being the outlier),
the handle's heading, how far it reaches out from the axis and its height range. Prior: a cup's handle is a loop sticking out sideways.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy import ndimage

from .. import calib, objects as O, seg as SG
from ..hull import View, carve, dil

TZ = calib.TABLE_Z


@dataclass
class Peg:
    root: np.ndarray  # axis point at the pole's surface
    tip: np.ndarray  # outer end of the axis
    d: np.ndarray  # unit axis direction, outwards
    n: int  # voxels
    info: dict = field(default_factory=dict)

    @property
    def length(self):
        return float(np.linalg.norm(self.tip - self.root))

    @property
    def heading(self):
        return math.atan2(float(self.d[1]), float(self.d[0]))

    @property
    def elev(self):
        return math.atan2(float(self.d[2]), float(np.linalg.norm(self.d[:2])))

    def at(self, frac):
        """The axis point at this fraction of the way from the root to the tip."""
        return self.root + frac * (self.tip - self.root)

    def row(self):
        return {"root": np.round(self.root, 4).tolist(), "tip": np.round(self.tip, 4).tolist(), "head_deg": round(math.degrees(self.heading), 1),
                "elev_deg": round(math.degrees(self.elev), 1), "len": round(self.length, 4), "n": self.n}


@dataclass
class Rack:
    pole: np.ndarray  # axis (x, y)
    r_pole: float
    top: float  # highest point of the pole (env z)
    pegs: list
    points: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def ok(self):
        return len(self.pegs) >= 1

    def side_pegs(self, side, max_off_deg=40.0, min_elev_deg=12.0, keep=0.75):
        """Pegs pointing to the robot's left (side -1) or right (+1) and rising, the well-supported ones (votes within `keep` of the
        side's best), lowest first."""
        out = [p for p in self.pegs if side * math.cos(p.heading) >= math.cos(math.radians(max_off_deg)) and math.degrees(p.elev) >= min_elev_deg]
        if out:
            best = max(p.info.get("votes", 0.0) for p in out)
            out = [p for p in out if p.info.get("votes", 0.0) >= keep * best]
        return sorted(out, key=lambda p: p.root[2])


# ---------------------------------------------------------------------- rack


# [src:hand-set] base_xy: an edge point within 4 mm of the circle (about a head-camera pixel at the rack) is on it; 300 RANSAC draws
def base_xy(cam, mask, tol=0.004, iters=300, seed=0):
    """Rough rack position from the head mask alone (it aims the wrist looks and centres the box the rack's hull is carved in): the
    lowest mask pixel of each image column is the front edge of the base where it stands on the table; a circle through those edge
    points (RANSAC; a column whose lowest pixel is a peg projects far behind the edge and falls out) is the base's outline and its centre
    the pole's foot. A base whose front edge is not round enough for that (the circle wider than the edge is long): half its measured
    width behind its front edge. -> (xy, info)."""
    from ..hull import circle_fit

    vs, us = np.nonzero(mask)
    low = vs >= np.percentile(vs, 94)  # (unchanged from V3R) the lowest mask pixels: the base's front edge
    P = cam.to_plane(us[low] + 0.5, vs[low] + 0.5, TZ + 0.005)
    P = P[np.isfinite(P).all(1)]
    front = np.median(P, 0)[:2] if len(P) else np.zeros(2)
    toward = front - cam.pos[:2]
    toward /= max(np.linalg.norm(toward), 1e-6)
    perp = np.array([-toward[1], toward[0]])
    vmax = np.full(mask.shape[1], -1)
    np.maximum.at(vmax, us, vs)
    cols = np.nonzero(vmax >= 0)[0]
    E = cam.to_plane(cols + 0.5, vmax[cols] + 0.5, TZ + 0.005)[:, :2] if len(cols) else np.zeros((0, 2))
    E = E[np.isfinite(E).all(1)]
    info = {"front": np.round(front, 4).tolist(), "n_edge": int(len(E))}
    best = None
    if len(E) >= 12:
        rng = np.random.default_rng(seed)
        for _ in range(iters):
            got = _circle3(E[rng.choice(len(E), 3, replace=False)])
            if got is None:
                continue
            c, r = got
            k = int((np.abs(np.linalg.norm(E - c, axis=1) - r) < tol).sum())
            if best is None or k > best[0]:
                best = (k, c, r)
    if best is not None and best[0] >= 12:
        inl = np.abs(np.linalg.norm(E - best[1], axis=1) - best[2]) < tol
        span = float(np.ptp(E[inl] @ perp))
        cx, cy, r = circle_fit(E[inl])
        c = np.array([cx, cy])
        info.update(n_inl=int(inl.sum()), r=round(float(r), 4), span=round(span, 4))
        if r <= span and float((c - front) @ toward) > 0.0:  # an arc of at least ~60 deg, centre behind the edge
            info["how"] = "circle"
            return c, info
        info["how"] = "half width"
        return front + 0.5 * span * toward, info
    info["how"] = "front edge"
    return front, info


def rack_extent(cam, mask, xy0):
    """How tall the rack is and how far it reaches to either side, from its head mask and where its pole stands (xy0): the rays through
    the highest mask pixels pass the pole's top (its height: where they come nearest the vertical line through xy0); the mask's pixels
    cast onto the vertical plane through xy0 square to the camera's line of sight give its reach to the left and right.
    -> {"h": height above the table, "w": half width} (m)."""
    vs, us = np.nonzero(mask)
    p = np.asarray(cam.pos, dtype=np.float64)
    top = vs <= np.percentile(vs, 0.5)  # [src:hand-set] the highest 0.5 % of the mask's pixels
    D = cam.rays(us[top] + 0.5, vs[top] + 0.5)
    rel = p[:2] - np.asarray(xy0, dtype=np.float64)
    t = -(D[:, :2] @ rel) / np.maximum((D[:, :2] ** 2).sum(1), 1e-9)
    h = float(np.median(p[2] + t * D[:, 2])) - TZ
    toward = -rel / max(float(np.linalg.norm(rel)), 1e-6)
    perp = np.array([-toward[1], toward[0]])
    D2 = cam.rays(us + 0.5, vs + 0.5)
    t2 = float(-rel @ toward) / np.maximum(D2[:, :2] @ toward, 1e-9)
    s_ = ((p[:2] + t2[:, None] * D2[:, :2]) - xy0) @ perp
    w = float(max(np.percentile(s_, 99.5), -np.percentile(s_, 0.5)))  # [src:hand-set] the outermost 0.5 % either side: mask noise
    return {"h": round(h, 4), "w": round(w, 4)}


def wrist_rack_mask(seg, cam, rgb, prompts, region, self_mask, avoid=("mug", "cup"), lab_ref=None, max_dlab=28.0, axis_pts=None, min_overlap=0.3):
    """The rack's silhouette in a wrist image from the SAM 3 masks for the rack's prompts: candidates lie mostly inside `region` (the
    projection of the head-view cone near the rack), are not a cup and have the rack's colour (median Lab within `max_dlab` of the head
    view's rack mask: generic prompts like 'stand' also take phone stands and lamps among clutter). The base is the candidate that covers
    the projection of the presumed pole (`axis_pts`, env points), best score first; other candidates join only where they overlap what is
    already taken by `min_overlap` of the smaller (SAM's other masks of the same rack: a peg it left out of one), so clutter that merely
    touches the rack in the picture stays out. -> (mask, info)."""
    from ..skills import lab_dist, lab_of

    texts = list(prompts) + [a for a in avoid if a not in prompts]
    res = seg.many(rgb, texts, 0.1, 30)
    cups = np.zeros(rgb.shape[:2], bool)
    for a in avoid:
        for s, m in zip(*res[a]):
            if s >= 0.4:
                cups |= m
    cands = []
    for text in prompts:
        for s, m in zip(*res[text]):
            if self_mask is not None:
                m = m & ~self_mask
            a = int(m.sum())
            if a < 150:
                continue
            inside = float((m & region).sum()) / a
            if inside < 0.6 or float((m & cups).sum()) > 0.5 * a:
                continue
            dl = None
            if lab_ref is not None:
                lab = lab_of(rgb, m)
                dl = lab_dist(lab, lab_ref) if lab is not None else 1e9
                if dl > max_dlab:
                    continue
            cands.append((float(s), m, text, a, inside, dl))
    out = np.zeros(rgb.shape[:2], bool)
    if not cands:
        return out, {"used": [], "area": 0}
    cover = [0.0] * len(cands)
    if axis_pts is not None:
        u, v, d = cam.project(np.asarray(axis_pts, dtype=np.float64))
        ok = (d > 0.02) & (u >= 0) & (u < rgb.shape[1]) & (v >= 0) & (v < rgb.shape[0])
        if ok.sum() >= 3:
            for k, c in enumerate(cands):
                mm = dil(c[1], 10)
                cover[k] = float(mm[v[ok].astype(int), u[ok].astype(int)].mean())
    order = sorted(range(len(cands)), key=lambda k: (cover[k] >= 0.5, cands[k][0]), reverse=True)
    out |= cands[order[0]][1]
    used = [order[0]]
    grew = True
    while grew:
        grew = False
        for k in order:
            if k in used:
                continue
            m, a = cands[k][1], cands[k][3]
            if float((m & out).sum()) >= min_overlap * min(a, float(out.sum())):
                out |= m
                used.append(k)
                grew = True
    rows = [(cands[k][2], round(cands[k][0], 3), cands[k][3], round(cands[k][4], 2), None if cands[k][5] is None else round(cands[k][5], 1), round(cover[k], 2))
            for k in used]
    return out, {"used": rows[:8], "area": int(out.sum()), "n_cands": len(cands)}


# [src:hand-set] the box the rack's hull is carved in: the rack's measured half width (head view) plus this much to each side (thin
# pegs are a few pixels wide in the head view and their tips may be missing from its mask), and its measured height times this plus
# that much (the head-view height can be short by a few cm where the mask's top is thin)
BOX_SIDE = 0.07
BOX_UP = (1.25, 0.04)


def rack_box(ext):
    """(half width of the box around the pole's foot, height above the table) the rack's hull is carved in, from rack_extent."""
    return float(ext["w"]) + BOX_SIDE, BOX_UP[0] * float(ext["h"]) + BOX_UP[1]


def rack_job(head, head_mask, wrists, prompts, xy0, ext, res=0.003, head_rgb=None):
    """Everything about the rack from the head mask and the wrist images. wrists: [(Cam, rgb, self_mask, name)]; head_rgb: the head image
    the mask is from (its colour there keeps look-alike clutter out of the wrist masks); ext: rack_extent (the box the hull is carved
    in, where the pole stands). -> Rack or None."""
    from ..skills import lab_of

    half, zmax = rack_box(ext)
    seg = SG.segmenter()
    lab_ref = lab_of(head_rgb, head_mask) if head_rgb is not None else None
    lo, hi = np.asarray(xy0) - half, np.asarray(xy0) + half
    hv = View(head, head_mask, None, dilate=1, name="head")
    coarse = carve([hv], bounds=(lo, hi), res=0.006, zmax=zmax, keep_largest=False)
    wv, info = [], {"views": []}
    # where the pole roughly stands (the base's centre, from the head view): its projection picks the rack's mask in each wrist image
    # [src:hand-set] points along it from 12 to 70 % of the rack's measured height (above the base, among the pegs)
    axis_pts = np.array([[xy0[0], xy0[1], TZ + f * float(ext["h"])] for f in np.linspace(0.12, 0.70, 11)])
    for cam, rgb, self_mask, name in wrists:
        region = O.cone_region(cam, coarse.points, rgb.shape, dilate=6)
        m, vi = wrist_rack_mask(seg, cam, rgb, prompts, region, self_mask, lab_ref=lab_ref, axis_pts=axis_pts)
        vi["name"] = name
        info["views"].append(vi)
        if m.sum() < 300:
            continue
        border = bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())
        wv.append(View(cam, m, self_mask, dilate=2, name=name, unknown_near=0.07, truncated=border))
    if not wv:
        info["fail"] = "no wrist view of the rack"
        return None, info, [hv]
    if len(wv) >= 3:
        # enough close views: they carve the hull, and the head view (far: thin pegs are a few pixels wide there, and SAM 3 often leaves
        # them out of its mask) only rules out what lies well away from its mask
        loose = dil(head_mask, 30) & ~head_mask
        views = wv + [View(head, head_mask, loose, dilate=1, name="head")]
    else:
        views = [hv] + wv
    info["carve"] = [v.name for v in views]
    h = carve(views, bounds=(lo, hi), res=res, zmax=zmax, keep_largest=False)
    if not h.ok:
        info["fail"] = "empty hull"
        return None, info, views
    rack = analyse(h.points, res, reach=half)
    if rack is not None:
        rack.info.update(info)
        rack.info["n_views"] = len(views)
        rack.pegs = [refine_peg(p, views, rack) for p in rack.pegs]
    return rack, info, views


def _centreline(cam, mask, a3, b3, rack, half_px=None):
    """A peg's centre line in one image: the mask pixels near the projection of its rough axis (from 30% of the way out to the tip, away
    from the pole), fitted by PCA. -> (plane normal, camera centre, pixels used) of the plane through the camera and that line, or None."""
    u, v, dd = cam.project(np.stack((a3, b3)))
    if (dd < 0.05).any():
        return None
    H, W = mask.shape
    if not (0 <= u.min() and u.max() < W and 0 <= v.min() and v.max() < H):
        return None  # the peg runs out of the picture here
    p0, p1 = np.array([u[0], v[0]]), np.array([u[1], v[1]])
    L = float(np.linalg.norm(p1 - p0))
    if L < 12:
        return None
    e = (p1 - p0) / L
    hw = half_px if half_px is not None else max(4.0, 0.009 * cam.K[0] / float(dd.mean()))
    vs, us = np.nonzero(mask)
    q = np.stack((us + 0.5, vs + 0.5), 1) - p0
    t = q @ e
    off = q @ np.array([-e[1], e[0]])
    sel = (t > 0.3 * L) & (t < L + 2.0) & (np.abs(off) < hw)
    if sel.sum() < 25:
        return None
    pts = np.stack((us[sel] + 0.5, vs[sel] + 0.5), 1)
    c = pts.mean(0)
    C = np.cov((pts - c).T)
    w, V = np.linalg.eigh(C)
    e2 = V[:, 1] if V[:, 1] @ e >= 0 else -V[:, 1]
    if abs(float(e2 @ e)) < math.cos(math.radians(12.0)):  # the pixels are not one straight peg along the rough axis
        return None
    r1 = cam.rays(np.array([c[0] - 15 * e2[0]]), np.array([c[1] - 15 * e2[1]]))[0]
    r2 = cam.rays(np.array([c[0] + 15 * e2[0]]), np.array([c[1] + 15 * e2[1]]))[0]
    n = np.cross(r1, r2)
    n /= np.linalg.norm(n)
    return n, np.asarray(cam.pos, dtype=np.float64), int(sel.sum())


def refine_peg(peg, views, rack):
    """The peg's axis from its centre line in every view that shows it whole (each a plane through that camera; the axis is where they
    meet), instead of the hull's (the hull is fattened by its ghosts towards the cameras). Unchanged if fewer than two views agree."""
    rows = []
    for v in views:
        got = _centreline(v.cam, v.mask, peg.root, peg.tip, rack)
        if got is not None:
            rows.append(got + (v.name,))
    if len(rows) < 2:
        peg.info["refined"] = 0
        return peg
    N = np.stack([r[0] for r in rows])
    _, _, Vt = np.linalg.svd(N)
    d = Vt[-1]
    if d @ peg.d < 0:
        d = -d
    if math.degrees(math.acos(min(1.0, abs(float(d @ peg.d))))) > 15.0:
        peg.info["refined"] = -1  # the views do not agree with the rough axis: keep the rough one
        return peg
    # the point: least squares on the planes, pinned along d at the rough axis' middle
    m = 0.5 * (peg.root + peg.tip)
    A = np.vstack([N, d[None]])
    b = np.concatenate([np.array([r[0] @ r[1] for r in rows]), [d @ m]])
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    res = float(np.sqrt(np.mean((N @ p - b[:-1]) ** 2)))
    if res > 0.006:
        peg.info["refined"] = -2
        return peg
    root = p + ((peg.root - p) @ d) * d
    tip = p + ((peg.tip - p) @ d) * d
    info = dict(peg.info, refined=len(rows), plane_res_mm=round(1000 * res, 2), moved_mm=round(1000 * float(np.linalg.norm(0.5 * (root + tip) - m)), 1),
                turned_deg=round(math.degrees(math.acos(min(1.0, float(d @ peg.d)))), 1))
    return Peg(root, tip, d, peg.n, info)


def analyse(P, res, reach, min_rise=0.05):
    """Pole and pegs in the rack's hull points (N, 3); reach: how far from the pole's axis a peg can reach (the box the hull was carved
    in, from the rack's measured width). -> Rack or None."""
    z = P[:, 2]
    lo = P[:, :2].min(0)
    ij = np.round((P[:, :2] - lo) / res).astype(np.int64)  # voxel centres lie on the grid (round, not floor: float32 noise)
    key = ij[:, 0] * 100000 + ij[:, 1]
    band = z > TZ + 0.04
    if band.sum() < 30:
        return None
    uk, cnt = np.unique(key[band], return_counts=True)
    cmax = int(cnt.max())
    if cmax * res < 0.10:  # nothing stands 10 cm tall: not a pole
        return None
    sel = cnt >= 0.7 * cmax
    cols = np.stack((uk[sel] // 100000, uk[sel] % 100000), 1)
    xy = lo + cols * res  # lo is itself a voxel centre
    w = cnt[sel].astype(np.float64) ** 2
    pole = (xy * w[:, None]).sum(0) / w.sum()
    # pole radius: the column set within 3 cm of the axis that is at least half as tall as the tallest
    near = cnt >= 0.5 * cmax
    cxy = lo + np.stack((uk[near] // 100000, uk[near] % 100000), 1) * res
    rr = np.linalg.norm(cxy - pole, axis=1)
    r_pole = max(math.sqrt((rr < 0.03).sum() * res * res / math.pi), 0.5 * res)  # [src:measured] no narrower than the voxels resolve
    rho = np.linalg.norm(P[:, :2] - pole, axis=1)
    on_pole = rho < r_pole + 0.006
    top = float(z[on_pole].max()) if on_pole.any() else float(z.max())
    # pegs: straight spokes from the pole's surface, found by voting (azimuth, root height, elevation) with what stands out above the base
    cand = (rho > r_pole + 0.006) & (rho < reach) & (z > TZ + min_rise)
    Q = P[cand]
    pegs, votes = find_spokes(Q, pole, r_pole, res, TZ + min_rise - 0.06, top + 0.02, t_max=reach - r_pole)
    pegs.sort(key=lambda p: (p.root[2], p.heading))
    return Rack(pole, r_pole, top, pegs, P, {"cmax_cm": round(100 * cmax * res, 1), "r_pole": round(r_pole, 4), "pole": np.round(pole, 4).tolist(),
                                             "top": round(top, 4), "n_cand": int(len(Q)), "votes": votes})


def find_spokes(Q, pole, r_pole, res, z_lo, z_hi, t_max, max_pegs=12, th_bin=math.radians(4.0), z_bin=0.004, alphas_deg=np.arange(8.0, 57.5, 2.5),
                near=0.0065, min_frac=0.3):
    """Straight pegs in the voxels Q around a vertical pole: each voxel votes, for every elevation, for the spoke (azimuth around the pole,
    height where it leaves the pole's surface) that would pass through it; the accumulator is smoothed and its peaks taken one by one,
    each refined by a line fit to the voxels near it, whose votes are then removed. Hull ghosts vote incoherently. -> ([Peg], vote counts)."""
    if len(Q) < 10:
        return [], []
    rel = Q[:, :2] - pole
    rho = np.linalg.norm(rel, axis=1)
    th = np.arctan2(rel[:, 1], rel[:, 0])
    z = Q[:, 2]
    nth = int(round(2 * math.pi / th_bin))
    nz = int(math.ceil((z_hi - z_lo) / z_bin)) + 1
    alphas = np.radians(alphas_deg)
    alive = np.ones(len(Q), bool)
    pegs, counts = [], []
    first = None
    for _ in range(max_pegs):
        acc = np.zeros((nth, nz, len(alphas)), np.float32)
        ti = np.floor((th[alive] + math.pi) / th_bin).astype(int) % nth
        w = np.clip(rho[alive] - r_pole, 0.0, 0.08)  # outer voxels say more about the direction; ghosts hug the pole
        for k, a in enumerate(alphas):
            z0 = z[alive] - (rho[alive] - r_pole) * math.tan(a)
            zi = np.floor((z0 - z_lo) / z_bin).astype(int)
            ok = (zi >= 0) & (zi < nz)
            np.add.at(acc[:, :, k], (ti[ok], zi[ok]), w[ok])
        acc = ndimage.uniform_filter(acc, size=(3, 3, 3), mode=("wrap", "nearest", "nearest"))
        i, j, k = np.unravel_index(int(np.argmax(acc)), acc.shape)
        peak = float(acc[i, j, k])
        if first is None:
            first = peak
        if peak < min_frac * first or peak <= 0:
            break
        a0, th0, z00 = alphas[k], -math.pi + (i + 0.5) * th_bin, z_lo + (j + 0.5) * z_bin
        u = np.array([math.cos(th0), math.sin(th0)])
        r0 = np.array([pole[0] + r_pole * u[0], pole[1] + r_pole * u[1], z00])
        d0 = np.array([math.cos(a0) * u[0], math.cos(a0) * u[1], math.sin(a0)])
        v = Q - r0
        t = v @ d0
        dist = np.linalg.norm(v - t[:, None] * d0, axis=1)
        sel = alive & (dist < near) & (t > -0.01) & (t < t_max)
        if sel.sum() >= 12:
            peg = _peg_of(Q[sel], pole, r_pole)
        else:
            peg = None
        # whatever happens, these voxels have voted
        alive &= ~(dist < near + 0.004) | ~((t > -0.01) & (t < t_max))
        counts.append(round(peak, 3))
        if peg is not None:
            peg.info["votes"] = round(peak, 3)
            pegs.append(peg)
    return pegs, counts


def _peg_of(S, pole, r_pole, min_len=0.025, min_elong=2.2, min_radial=0.75, elev_deg=(6.0, 65.0)):
    # pegs rise outwards (common sense: a cup tree's pegs are angled up so that cups do not slide off); level ones are hull ghosts
    # of the base seen from the robot's side
    """A straight peg from a voxel cluster, or None if the cluster is not one (not elongated, not pointing away from the pole)."""
    m = S.mean(0)
    C = np.cov((S - m).T)
    wv, vv = np.linalg.eigh(C)
    d = vv[:, 2]
    elong = math.sqrt(max(wv[2], 1e-12) / max(wv[1], 1e-12))
    u = m[:2] - pole
    if np.linalg.norm(u) < 1e-6:
        return None
    u /= np.linalg.norm(u)
    if d[:2] @ u < 0:
        d = -d
    dh = np.linalg.norm(d[:2])
    radial = float(d[:2] @ u / max(dh, 1e-6))
    elev = math.degrees(math.atan2(d[2], dh))
    t = (S - m) @ d
    t_hi = float(np.percentile(t, 98))
    tip = m + t_hi * d
    # the root: where the axis line, followed inwards from the cluster, meets the pole's surface (|xy - pole| = r_pole); if it passes
    # beside the pole, its closest approach to the pole's axis
    p0, dd = m[:2] - pole, d[:2]
    a, b, c = dd @ dd, 2 * p0 @ dd, p0 @ p0 - r_pole ** 2
    disc = b * b - 4 * a * c
    if a < 1e-9:
        t_root = float(t.min())
    elif disc < 0:
        t_root = -(p0 @ dd) / a
    else:
        t_root = (-b + math.sqrt(disc)) / (2 * a)  # the outer crossing
    t_root = min(t_root, float(t.min()))
    root = m + t_root * d
    info = {"elong": round(elong, 2), "radial": round(radial, 2), "span": round(float(t_hi - t.min()), 4)}
    peg = Peg(root, tip, d, int(len(S)), info)
    if elong < min_elong or radial < min_radial or not (elev_deg[0] <= elev <= elev_deg[1]) or peg.length < min_len:
        return None
    return peg


# ---------------------------------------------------------------------- cups


@dataclass
class CupShape:
    centre: np.ndarray  # body axis (x, y)
    r: float  # body radius
    height: float  # rim above the table
    handle: float | None  # heading of the handle from the axis (rad), None if no handle was seen
    reach: float  # how far the handle reaches from the axis (m)
    h_lo: float  # handle's height range above the table
    h_hi: float
    info: dict = field(default_factory=dict)
    r_grip: float | None = None  # outer radius of the wall at the height a rim pinch takes it (None: use r)
    lean: float = 0.0  # how much the outer wall leans out going up near the rim (rad; > 0: wider at the rim, like a bowl)
    r_hi: float | None = None  # outer radius 12 mm below the rim

    @property
    def ok(self):
        return self.handle is not None

    def frame(self):
        """4x4 cup frame in the env: origin on the axis at the table, x toward the handle, z up."""
        T = np.eye(4)
        c, s = math.cos(self.handle or 0.0), math.sin(self.handle or 0.0)
        T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        T[:3, 3] = [self.centre[0], self.centre[1], TZ]
        return T


def _cells(P, res):
    ij = np.unique(np.floor(P[:, :2] / res + 1e-6).astype(np.int64), axis=0)
    return ij, (ij + 0.5) * res


def _circle3(p):
    (x1, y1), (x2, y2), (x3, y3) = p
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:
        return None
    ux = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / d
    uy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / d
    return np.array([ux, uy]), math.hypot(x1 - ux, y1 - uy)


def body_circle(xy_boundary, r_range=(0.022, 0.07), tol=0.003, iters=400, seed=0):
    """RANSAC circle on outline points: the body, with the handle as outliers. -> (centre, r, inlier share) or None."""
    rng = np.random.default_rng(seed)
    n = len(xy_boundary)
    if n < 12:
        return None
    best = None
    for _ in range(iters):
        got = _circle3(xy_boundary[rng.choice(n, 3, replace=False)])
        if got is None:
            continue
        c, r = got
        if not (r_range[0] <= r <= r_range[1]):
            continue
        d = np.abs(np.linalg.norm(xy_boundary - c, axis=1) - r)
        k = int((d < tol).sum())
        if best is None or k > best[0]:
            best = (k, c, r)
    if best is None:
        return None
    k, c, r = best
    inl = np.abs(np.linalg.norm(xy_boundary - c, axis=1) - r) < tol
    from ..hull import circle_fit

    cx, cy, r2 = circle_fit(xy_boundary[inl])
    if math.hypot(cx - c[0], cy - c[1]) < 0.01 and r_range[0] <= r2 <= r_range[1]:
        c, r = np.array([cx, cy]), r2
    return c, float(r), float(inl.mean())


def wall_radius_at(est, centre, z, handle=None, band=0.004, skip_deg=50.0, across_deg=30.0, bin_deg=5.0):
    """Outer radius of a round body at height z above the table, about the body axis `centre`: the hull's outermost point in each 5 deg
    sector within `across_deg` of the direction square to the lowest side view's line of sight (that view's silhouette edges carve the
    true profile there; along its line of sight, and in a top view, a cup that is wider lower down looks wider than at its rim), the
    median over those sectors, the handle's sector left out. -> (radius, info) or (None, info)."""
    from ..hull import view_elevation

    side = [v for v in (getattr(est, "views", None) or [])[1:] if view_elevation(v.cam) <= 50.0 and not getattr(v, "truncated", False)]
    if not side:
        return None, {"r_at": "no side view"}
    v = min(side, key=lambda w: view_elevation(w.cam))
    d = np.asarray(v.cam.view_dir, dtype=np.float64)[:2]
    if np.linalg.norm(d) < 1e-6:
        return None, {"r_at": "vertical view"}
    a_across = math.atan2(d[0], -d[1])  # heading square to the line of sight
    P = est.points
    zz = P[:, 2] - est.table_z
    rel = P[:, :2] - np.asarray(centre, dtype=np.float64)
    rho = np.hypot(rel[:, 0], rel[:, 1])
    th = np.arctan2(rel[:, 1], rel[:, 0])

    def dist(a, b):
        return np.abs((a - b + math.pi) % (2 * math.pi) - math.pi)

    sel = (np.abs(zz - z) <= band) & ((dist(th, a_across) < math.radians(across_deg)) | (dist(th, a_across + math.pi) < math.radians(across_deg)))
    if handle is not None:
        sel &= dist(th, handle) > math.radians(skip_deg)
    if sel.sum() < 8:
        return None, {"r_at": "few points"}
    bins = np.floor((th[sel] + math.pi) / math.radians(bin_deg)).astype(int)
    tops = [float(rho[sel][bins == b].max()) for b in np.unique(bins)]
    if len(tops) < 3:
        return None, {"r_at": "few sectors"}
    r = float(np.median(tops)) + 0.5 * est.res  # voxel centres: the surface is half a voxel further out
    return r, {"r_at_mm": round(1000 * r, 1), "r_at_n": len(tops)}


def cup_shape(est, out_min=0.006, grip_depth=0.028):
    """The body circle and the handle of an upright cup from its hull estimate. -> CupShape (handle None when nothing sticks out).
    r_grip: the wall's outer radius `grip_depth` below the rim (where a rim pinch takes it), from wall_radius_at."""
    P, res = est.points, est.res
    h = float(est.height)
    zz = P[:, 2] - est.table_z
    band = (zz > 0.25 * h) & (zz < 0.92 * h)
    if band.sum() < 30:
        band = zz > 0.1 * h
    ij, xy = _cells(P[band], res)
    occ = {tuple(c) for c in ij.tolist()}
    edge = np.array([all((a + da, b + db) in occ for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1))) for a, b in ij.tolist()])
    bnd = xy[~edge]
    got = body_circle(bnd)
    info = {"n_bnd": int(len(bnd))}
    if got is None:
        c, r = O.rim_circle(est)
        info["circle"] = "rim"
    else:
        c, r, share = got
        info["inliers"] = round(share, 2)
    d_all = np.linalg.norm(P[:, :2] - c, axis=1)
    out = band & (d_all > r + out_min)
    info["n_out"] = int(out.sum())
    if out.sum() < 6:
        return CupShape(c, r, h, None, r, 0.0, h, info)
    V = P[out, :2] - c
    dv = np.linalg.norm(V, axis=1)
    wts = dv - r
    ang = math.atan2(float((V[:, 1] / dv * wts).sum()), float((V[:, 0] / dv * wts).sum()))
    # keep the protrusion around that heading (other bits outside the circle are hull noise)
    a = np.arctan2(V[:, 1], V[:, 0])
    near = np.abs((a - ang + math.pi) % (2 * math.pi) - math.pi) < math.radians(35)
    if near.sum() >= 5:
        Vn, dn = V[near], dv[near]
        wn = dn - r
        ang = math.atan2(float((Vn[:, 1] / dn * wn).sum()), float((Vn[:, 0] / dn * wn).sum()))
        reach = float(np.percentile(dn, 95))
        zh = zz[out][near]
    else:
        reach = float(np.percentile(dv, 95))
        zh = zz[out]
    info.update(spread_deg=round(math.degrees(float(np.std(a[near] - ang))) if near.sum() > 2 else -1, 1), n_handle=int(near.sum()))
    rg, rinfo = wall_radius_at(est, c, h - grip_depth, handle=ang)
    info.update(rinfo)
    if rg is not None and abs(rg - r) > 0.006:  # implausibly far from the body circle: keep the circle
        rg = None
    # the wall's lean where the finger pads take it (they hold only lying flat on it: a conical cup pinched with level pads slid down out
    # of the fingers on every lift, held-out V1R)
    lean = 0.0
    r_hi, _ = wall_radius_at(est, c, h - 0.012, handle=ang)
    r_lo, _ = wall_radius_at(est, c, h - 0.040, handle=ang)
    if r_hi is not None and r_lo is not None:
        lean = float(np.clip(math.atan2(r_hi - r_lo, 0.028), -math.radians(20.0), math.radians(20.0)))
        info["lean_deg"] = round(math.degrees(lean), 1)
    if r_hi is not None and abs(r_hi - r) > 0.008:
        r_hi = None
    return CupShape(c, float(r), h, ang, reach, float(np.percentile(zh, 5)), float(np.percentile(zh, 95)), info, r_grip=rg, lean=lean, r_hi=r_hi)
