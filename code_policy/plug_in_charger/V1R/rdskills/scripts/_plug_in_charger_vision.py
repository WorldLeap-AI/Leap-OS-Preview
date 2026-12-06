"""Vision helpers of the plug-in script (rdskills/scripts/plug_in_charger.py): the socket's slots and the plug's blades, from calibrated
wrist images only (pixels -> rays -> a horizontal plane at a measured height). No meshes, no templates, no layout facts.

Slots: an outlet's openings are dark holes in the strip's bright face. Every hole is measured in the plane of the face (metric length,
width, direction); a 2-pin outlet is two parallel, side-by-side slots whose spacing matches the plug's blade spacing (measured on the
plug, or else a generic plug-pin range). The face itself is found by brightness inside the strip's own mask (SAM 3), so its colour is
not assumed.

Blades: a plug's blades stick out of one end of its body as thin bright-metal or dark strips. In a near top-down wrist view the body is
the big blob; the blades are thin parts of the object's silhouette beyond the body's outline (the mask of the whole object minus its
opened body), on one end. Which end has them gives the plug's direction (no yaw range from a config is used).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

# a household plug's pin spacing (generic knowledge, all common standards: 9-20 mm); used only when the plug's own spacing is not measured
PIN_SPACING_RANGE = (0.008, 0.024)
RESID_W = 20.0  # weight of the mask's thin protrusions against the colour evidence (typical blade colour peaks 10-40)


@dataclass
class Slot:
    c: np.ndarray  # centre (x, y) in the face plane
    axis: np.ndarray  # unit direction of the long side
    length: float
    width: float
    area: float
    dark: float  # face brightness minus the hole's (0..255)
    px: tuple = ()  # image centroid (u, v)


@dataclass
class Outlet:
    c: np.ndarray  # midpoint of the two slots (x, y)
    across: np.ndarray  # unit vector from one slot to the other (the plug's blade-to-blade direction when in)
    along: np.ndarray  # unit vector along the slots' long sides
    spacing: float
    slots: tuple
    score: float
    info: dict = field(default_factory=dict)


def _plane_pts(cam, us, vs, z):
    return cam.to_plane(us.astype(np.float64) + 0.5, vs.astype(np.float64) + 0.5, z)[..., :2]


def face_and_holes(rgb, region, min_face_px=400):
    """Bright face inside `region` (bool image mask of the object) and the dark holes in it. -> (face mask, holes label image, n, info)."""
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    reg = region.astype(bool)
    if reg.sum() < min_face_px:
        return None, None, 0, {"why": "small region"}
    vals = g[reg]
    thr, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (g > thr) & reg
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), 8)
    if n < 2:
        return None, None, 0, {"why": "no face"}
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    face = lab == k
    if face.sum() < min_face_px:
        return None, None, 0, {"why": "small face"}
    # holes = what the face encloses: fill from outside the face's bounding box
    inv = (~face).astype(np.uint8)
    h, w = inv.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = inv
    ff = pad.copy()
    cv2.floodFill(ff, None, (0, 0), 2)
    holes = (ff[1:-1, 1:-1] == 1)
    face_med = float(np.median(g[face]))
    nh, hl = cv2.connectedComponents(holes.astype(np.uint8), connectivity=8)
    return face, hl, nh - 1, {"thr": float(thr), "face_med": face_med, "face_px": int(face.sum())}


def find_slots(rgb, cam, z, region, min_area=2e-6, max_area=3.0e-5, max_width=0.0035, min_aspect=2.0):
    """Slots (dark elongated holes) in the bright face inside `region`, measured in the plane z. -> ([Slot], info)."""
    face, hl, nh, info = face_and_holes(rgb, region)
    if face is None:
        return [], info
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
    out = []
    for k in range(1, nh + 1):
        vs, us = np.nonzero(hl == k)
        if len(vs) < 4:
            continue
        P = _plane_pts(cam, us, vs, z)
        if not np.isfinite(P).all():
            continue
        # pixel footprint area on the plane: Jacobian of the pixel -> plane map, approximated per hole
        c = P.mean(0)
        C = np.cov((P - c).T) if len(P) > 2 else np.eye(2) * 1e-8
        ev, evec = np.linalg.eigh(C)
        lam_s, lam_l = max(ev[0], 0.0), max(ev[1], 0.0)
        length, width = math.sqrt(12.0 * lam_l), math.sqrt(12.0 * lam_s)
        area = length * width
        if not (min_area <= area <= max_area) or width > max_width or length < min_aspect * max(width, 1e-4):
            continue
        # darkness-weighted centre over the hole grown by 1 px (sub-pixel; less dependent on the threshold)
        m = cv2.dilate((hl == k).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        vv, uu = np.nonzero(m)
        wgt = np.clip(info["face_med"] - g[vv, uu], 0.0, None)
        if wgt.sum() <= 0:
            continue
        Pw = _plane_pts(cam, uu, vv, z)
        cw = (Pw * wgt[:, None]).sum(0) / wgt.sum()
        ax = evec[:, 1] / np.linalg.norm(evec[:, 1])
        if ax[1] < 0 or (abs(ax[1]) < 1e-9 and ax[0] < 0):
            ax = -ax
        out.append(Slot(cw, ax, length, width, area, float(info["face_med"] - g[vs, us].mean()), (float(uu.mean()), float(vv.mean()))))
    info["n_holes"] = nh
    info["n_slots"] = len(out)
    return out, info


def outlets(slots, spacing=None, spacing_tol=0.0025, ang_tol_deg=12.0, len_ratio=1.5, max_offset=0.0025):
    """2-pin outlets: pairs of parallel slots side by side (the line between them across their long sides, their ends level) whose
    spacing matches `spacing` (the plug's measured blade spacing) or, without it, a household plug's pin spacing range.
    -> [Outlet] best first (spacing closest to the plug's, then similar slots)."""
    out = []
    cos_tol = math.cos(math.radians(ang_tol_deg))
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            a, b = slots[i], slots[j]
            if abs(float(a.axis @ b.axis)) < cos_tol:
                continue
            if max(a.length, b.length) > len_ratio * min(a.length, b.length):
                continue
            along = a.axis + (b.axis if float(a.axis @ b.axis) > 0 else -b.axis)
            along /= np.linalg.norm(along)
            d = b.c - a.c
            off = abs(float(d @ along))  # one slot shifted along the other's length: not a pair of pins
            sep = abs(float(d @ np.array([-along[1], along[0]])))
            if off > max_offset:
                continue
            if spacing is not None:
                if abs(sep - spacing) > spacing_tol:
                    continue
                score = abs(sep - spacing) / spacing_tol
            else:
                if not (PIN_SPACING_RANGE[0] <= sep <= PIN_SPACING_RANGE[1]):
                    continue
                score = 0.0
            score += 0.5 * off / max_offset + 0.3 * abs(a.length - b.length) / max(a.length, b.length)
            across = d - along * float(d @ along)
            across /= np.linalg.norm(across)
            out.append(Outlet(0.5 * (a.c + b.c), across, along, sep, (a, b), score))
    out.sort(key=lambda o: o.score)
    # a slot belongs to one outlet: keep the best pairing of each slot
    used, keep = set(), []
    for o in out:
        ids = (id(o.slots[0]), id(o.slots[1]))
        if ids[0] in used or ids[1] in used:
            continue
        used.update(ids)
        keep.append(o)
    return keep


# ---------------------------------------------------------------------------------------------------------------- the plug's blades


@dataclass
class Blades:
    out: np.ndarray  # unit vector (x, y): from the body towards the blades (the blades point this way)
    root: np.ndarray  # (x, y) midpoint of the blade roots (on the body's end face)
    centre: np.ndarray  # (x, y) of the body's outline
    spacing: float  # blade-to-blade distance (m), nan if only one blade was seen
    side_len: float  # the body's extent across the blades' side (m)
    length: float  # body length along `out` (end face to end face)
    lat: np.ndarray  # (x, y) from the body's centre line to the blades' midpoint (across the blade side), measured in the same view
    score: float  # strength of the winning side over the runner-up (>= 1)
    info: dict = field(default_factory=dict)


def _rect_frame(mask):
    """Min-area rectangle of the largest blob: (centre (2,), unit axis u (2,), unit axis v (2,), half sizes (hu, hv)) in mask pixels."""
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    p = cv2.boxPoints(rect).astype(np.float64)
    e1, e2 = p[1] - p[0], p[2] - p[1]
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if l1 < 1e-6 or l2 < 1e-6:
        return None
    return p.mean(0), e1 / l1, e2 / l2, (0.5 * l1, 0.5 * l2)


def find_blades(rgb, cam, mask, z_blade, z_top, centre_xy, res=0.00025, span=0.12, band=(0.0008, 0.016), open_m=0.003):
    """Which end of a plug lying on the table carries its blades, from a near top-down wrist image.

    The image is resampled onto the horizontal plane through the blades (z_blade) around the plug; the plug's mask (SAM 3, which often
    takes the blades in) is opened by `open_m` to keep its body only, and the body's outline is measured in the plane of its top (z_top:
    that is the edge the silhouette shows; measured in the blade plane it would come out ~8 % too big). Outside each of the body rectangle's four sides, a band (band[0]..band[1] out) is searched for thin
    straight things running outwards: per column across the side, the colour difference from the bare table beside the plug, averaged
    along the outward direction; blades give narrow peaks. The side with the strongest peaks is the blade end.
    -> Blades or None."""
    from ..cameras import topview

    n = int(round(span / res))
    img, valid = topview(rgb, cam, centre_xy, 0.0, z_blade, (span, span), res=res)
    k = max(1, int(round(open_m / res)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    mimg, _ = topview(mask.astype(np.uint8) * 255, cam, centre_xy, 0.0, z_blade, (span, span), res=res)
    body = cv2.morphologyEx((mimg > 127).astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)  # where the body shows in the blade plane
    mtop, _ = topview(mask.astype(np.uint8) * 255, cam, centre_xy, 0.0, z_top, (span, span), res=res)
    body_top = cv2.morphologyEx((mtop > 127).astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)
    rf = _rect_frame(body_top)
    if rf is None:
        return None
    pc, u, v, (hu, hv) = rf
    lab = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2LAB).astype(np.float32)
    # the bare table near the plug: a ring 2.5-4 cm out from the body, valid pixels only
    dil1 = cv2.dilate(body.astype(np.uint8), np.ones((int(0.025 / res) * 2 + 1,) * 2, np.uint8)).astype(bool)
    dil2 = cv2.dilate(body.astype(np.uint8), np.ones((int(0.04 / res) * 2 + 1,) * 2, np.uint8)).astype(bool)
    ring = dil2 & ~dil1 & valid
    if ring.sum() < 200:
        return None
    ref = np.median(lab[ring], 0)
    d = lab - ref
    # blades are bare metal: lighter than the table and of another hue. Darker things (seams between table boards, shadows) do not count
    dist = 0.5 * np.clip(d[..., 0], 0.0, None) + np.sqrt(d[..., 1] ** 2 + d[..., 2] ** 2)
    # suppress slow changes (wood grain bands, shading): keep what differs from its 2 mm neighbourhood
    k2 = int(round(0.002 / res)) | 1
    hp = dist - cv2.blur(dist, (k2 * 2 + 1, k2 * 2 + 1))
    hp = np.clip(hp, 0.0, None)
    hp[~valid] = 0.0
    # the segmenter's mask often takes the blades in: its thin parts beyond the opened body
    resid = ((mimg > 127) & ~cv2.dilate(body.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).astype(np.float32)
    sides = []
    for axis, half_out, half_along, along in ((u, hu, hv, v), (-u, hu, hv, v), (v, hv, hu, u), (-v, hv, hu, u)):
        # sample the band: columns along the side (s), rows outwards (t)
        S = np.arange(-0.85 * half_along, 0.85 * half_along + 1, 1.0)
        T = np.arange(half_out + band[0] / res, half_out + band[1] / res, 1.0)
        ss, tt = np.meshgrid(S, T)
        X = pc[0] + ss * along[0] + tt * axis[0]
        Y = pc[1] + ss * along[1] + tt * axis[1]
        sample = cv2.remap(hp.astype(np.float32), X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderValue=0.0)
        inbody = cv2.remap(body.astype(np.float32), X.astype(np.float32), Y.astype(np.float32), cv2.INTER_NEAREST, borderValue=0.0)
        sample[inbody > 0.5] = 0.0
        rs = cv2.remap(resid, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_NEAREST, borderValue=0.0)
        sample = sample + RESID_W * rs
        prof = sample.mean(0)  # along the side
        if len(prof) < 10:
            continue
        sm = np.convolve(prof, np.ones(3) / 3.0, mode="same")
        base = float(np.median(sm))
        # two strongest peaks at least 4 mm apart
        order = np.argsort(-sm)
        peaks = []
        for j in order:
            if all(abs(j - p) * res >= 0.004 for p in peaks):
                peaks.append(int(j))
            if len(peaks) == 2:
                break
        strength = sum(float(sm[p]) - base for p in peaks)
        # the blades run outwards from the body: the peak columns stay strong over the band's first half
        runs = []
        for p in peaks:
            col = sample[:, max(0, p - 1) : p + 2].mean(1)
            half = len(col) // 2
            runs.append(float(np.mean(col[:half])) - base)
        sides.append({"axis": axis, "along": along, "half_out": half_out, "half_along": half_along, "S": S, "peaks": peaks, "strength": strength,
                      "run": min(runs) if runs else 0.0, "base": base, "prof": sm})
    if len(sides) < 4:
        return None
    sides.sort(key=lambda s: -(s["strength"] + s["run"]))
    best, second = sides[0], sides[1]
    sc = (best["strength"] + best["run"]) / max(1e-6, second["strength"] + second["run"])
    # metric conversion: top-view pixel (col, row) -> plane (x, y): x = cx + (col + 0.5) res - span/2, y = cy + (row + 0.5) res - span/2
    def to_xy(p):
        return np.array([centre_xy[0] + (p[0] + 0.5) * res - n * res / 2, centre_xy[1] + (p[1] + 0.5) * res - n * res / 2])

    axis = best["axis"]  # image axes = env axes here (top view rows = +y, cols = +x)
    out_dir = axis / np.linalg.norm(axis)
    s_peaks = sorted(best["S"][p] for p in best["peaks"])
    spacing = abs(s_peaks[1] - s_peaks[0]) * res if len(s_peaks) == 2 else float("nan")
    s_mid = 0.5 * (s_peaks[0] + s_peaks[-1])
    root_px = pc + best["along"] * s_mid + axis * best["half_out"]
    root = to_xy(root_px)
    centre = to_xy(pc)
    length = 2.0 * best["half_out"] * res
    info = {"strengths": [round(s["strength"], 2) for s in sides], "runs": [round(s["run"], 2) for s in sides], "ref_lab": [round(float(x), 1) for x in ref],
            "body_centre": [round(float(centre[0]), 4), round(float(centre[1]), 4)], "rect_mm": [round(2000 * hu * res, 1), round(2000 * hv * res, 1)]}
    lat = best["along"] * s_mid * res
    info["lat_mm"] = round(1000 * float(np.linalg.norm(lat)) * (1 if s_mid >= 0 else -1), 2)
    return Blades(out_dir, root, centre, spacing, 2.0 * best["half_along"] * res, length, lat, float(sc), info)
