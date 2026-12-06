"""Helpers of scripts/fill_egg_holder.py ("Place the four eggs from the basket into the egg holder, then close the lid.").

Mesh-free throughout: every size and position comes from the head and wrist cameras (SAM 3 masks + calibrated camera poses).
  * eggs lying in a basket: one wrist look from above the basket; each egg's centre is triangulated from its head mask and its wrist
    mask (silhouette centroids), its outline (heading of the long axis, length, width) is read from the wrist mask on the plane at
    that height;
  * the holder: two near top-down wrist looks a few cm apart; in each, the image is warped onto a horizontal plane over the holder and
    the round cups are found as circles (Hough + edge support; the radius range comes from the measured egg width: a cup made for an
    egg is a little wider than the egg); cups seen in both looks are triangulated (stereo) -> their centres and the plate's height.
    The visual hull of the head mask and the two top looks gives the open lid: the part that rises well above the plate (its back
    face, top and front face along the direction from the cups to it);
  * grasp: hand down, fingers across the egg a few mm off its middle (it then swings to hang upright from the finger contacts, which
    act as a free pivot), closed in two stages (to just wider than the egg first: the fingers push it to the middle);
  * placement: the hanging egg's lower end is lowered into a cup, then the hand opens wide and fast;
  * lid: the other hand reaches over the open lid and pushes its back face forward past the hinge; it falls shut.
Common-sense priors used (no asset facts): an egg is 3-6 cm wide, a cup for it a little wider; a lid opens upwards about a hinge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

import cv2
import numpy as np
import torch

from .. import calib, grasp as G, objects as O, seg as SG, skills as S
from ..cameras import robot_mask, topview, triangulate
from ..hull import View, carve
from ..kin import hand_rot
from ..motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
TIP = calib.TIP


def _f(name, default):
    return float(os.environ.get(name, default))


# development knobs (the frozen version uses the defaults)
HANG_OFF = _f("RDSK_EGG_HANG_OFF", 0.0)  # grasp this far from the egg's middle along its long axis (0: across the middle)
GRASP_DZ = _f("RDSK_EGG_GRASP_DZ", 0.0)  # TCP above the egg's centre at the grasp (0: the finger pads, not the tips, meet its equator)
TIP_CLEAR = _f("RDSK_EGG_TIP_CLEAR", 0.010)  # the fingers' lowest point at least this far above the plate when the hand opens
RIM = 0.008  # a cup plate is recessed a few mm below the box's rim: the hand keeps this far above the plate over the box
LEVEL_TILT = _f("RDSK_EGG_LEVEL_TILT", 12.0)  # deg: placing hand's approach below level (the egg leans this much)
CARRY_V = _f("RDSK_EGG_CARRY_V", 0.022)  # m per step with an egg in the hand (V2R 0.015: the carry took ~60 steps, the grip weakens the longer it lasts)
CARRY_LIM = _f("RDSK_EGG_CARRY_LIM", 0.06)  # rad per step per joint on the carry (V2R 0.04: the hand's turn to level set its length)
LIFT_V = _f("RDSK_EGG_LIFT_V", 0.012)  # m per step lifting the egg out of the basket
LOWER_V = _f("RDSK_EGG_LOWER_V", 0.024)  # m per step down onto the cup (slower over the last 2.5 cm)
RECLOSE = int(_f("RDSK_EGG_RECLOSE", 0))  # re-closes after an off-centre shut before taking the egg again (V2R 1: 227/250 stayed off centre)
ACCEPT = _f("RDSK_EGG_ACCEPT", 0.035)  # a shut wider than expected by more than this is off centre (V2R 0.05; wider holds were lost on the way)
CONTACT = bool(int(os.environ.get("RDSK_EGG_CONTACT", "1")))  # stop lowering and let go at the first contact (V2R pushed on for up to 40 steps
#   with a finger on the box's wall and squeezed the egg out of the fingers)
WATCH = bool(int(os.environ.get("RDSK_EGG_WATCH", "1")))  # watch the gripper reading on the carry: an egg lost on the way is not carried on
PRECENTRE = bool(int(os.environ.get("RDSK_EGG_PRECENTRE", "1")))  # at the pre-grasp, the hand's own wrist camera finds the egg again and the
#   grasp is shifted onto it (an egg nudged since the look, or the hand off: shut off centre, the egg pinned to one finger)
REUSE = bool(int(os.environ.get("RDSK_EGG_REUSE", "1")))  # after a pick, the next egg is taken from the same look (no new look at the basket)
PLACE = os.environ.get("RDSK_EGG_PLACE", "level")  # level: turn the hand near level, the egg stands upright, set it into the cup (V1R/V2R);
#   drop: as in the human demonstrations, the hand stays pointing down and lets the lying egg drop the last DROP_H into the cup
DROP_H = _f("RDSK_EGG_DROP_H", 0.015)  # drop: the egg's bottom this far above the plate when the hand opens
MOVE_V = _f("RDSK_EGG_MOVE_V", 0.16)  # rad per step, empty-hand joint moves
OBSERVE = bool(int(os.environ.get("RDSK_EGG_OBSERVE", "0")))  # the free hand's wrist camera watches the held egg over the cup (often hidden by the hand)
IN_HAND = bool(int(os.environ.get("RDSK_EGG_IN_HAND", "1")))  # the placing hand's own wrist camera measures the egg in the fingers
REPICK = bool(int(os.environ.get("RDSK_EGG_REPICK", "0")))  # an egg left lying across a cup is taken again (off: the side check gave false alarms, h7)


@dataclass
class Egg:
    xy: np.ndarray  # centre on the table plane
    z: float  # centre height (env)
    yaw: float  # heading of the long axis, (-pi/2, pi/2]
    length: float
    width: float
    score: float
    tri: float = -1.0  # triangulation residual (m); -1 = no head match (height from the other eggs)
    info: dict = field(default_factory=dict)


@dataclass
class Holder:
    holes: list  # [(x, y, z)] cup centres at the plate
    plate_z: float
    centre: np.ndarray  # xy, middle of the cups (or of the low part)
    v: np.ndarray  # unit xy from the cups towards the open lid
    u: np.ndarray  # unit xy along the hinge
    lid_back: float  # along v from centre: the lid's back face
    lid_front: float  # along v: its front face (near the hinge)
    lid_top: float  # env z of its top
    lid_half: float  # half width along u
    cup_r: float
    points: np.ndarray  # hull points (arm clearance)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------- small geometry


def centroid_px(m):
    vs, us = np.nonzero(m)
    return float(us.mean()) + 0.5, float(vs.mean()) + 0.5


def plane_pts(cam, m, z, max_n=6000):
    vs, us = np.nonzero(m)
    if len(vs) > max_n:
        sel = np.random.default_rng(0).choice(len(vs), max_n, replace=False)
        vs, us = vs[sel], us[sel]
    P = cam.to_plane(us + 0.5, vs + 0.5, z)
    return P[np.isfinite(P).all(1)]


def ellipse_of(P):
    """Filled outline points (N, 2) -> centre, heading of the long axis, length, width (a filled ellipse's axis = 4 sigma)."""
    c = P.mean(0)
    C = np.cov((P - c).T)
    w, V = np.linalg.eigh(C)
    yaw = math.atan2(V[1, 1], V[0, 1])
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    return c, yaw, 4.0 * math.sqrt(max(w[1], 1e-12)), 4.0 * math.sqrt(max(w[0], 1e-12))


def wrap(a):
    return (a + math.pi / 2) % math.pi - math.pi / 2


def fill_holes(m):
    m8 = m.astype(np.uint8)
    cs, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m8)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool)


# ---------------------------------------------------------------------------------------------------- perception jobs (worker threads)


def _wrist_cands(seg, rgb, prompts, self_mask, thr, lo, hi):
    res = seg.many(rgb, list(prompts), thr, 30)
    out = []
    for t in prompts:
        sc, ms = res[t]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            if lo <= m.sum() <= hi:
                out.append((float(s), m, t))
    out.sort(key=lambda c: -c[0])
    return out


def eggs_job(head, head_rgb, head_excl, cam, rgb, self_mask, prompts, basket_prompts, z_default):
    """Eggs from the head image and one wrist image from above. -> (eggs [Egg], basket (centre xy, radius) or None, info)."""
    seg = SG.segmenter()
    hc = SG.candidates(seg, head, head_rgb, list(prompts), threshold=0.2, min_area=25, max_area=5000, exclude=head_excl)
    wc = SG.dedup(_wrist_cands(seg, rgb, list(prompts), self_mask, 0.2, 300, 60000), overlap=0.5)
    bc = _wrist_cands(seg, rgb, list(basket_prompts), self_mask, 0.15, 3000, 250000)
    info = {"head": len(hc), "wrist": len(wc), "basket_masks": len(bc)}
    # pair wrist masks with head masks by triangulating their centroids
    pairs = []
    for i, w in enumerate(wc):
        uw = centroid_px(w[1])
        for j, h in enumerate(hc):
            P, rms = triangulate([cam, head], [uw, centroid_px(h[1])])
            if rms < 0.008 and TZ + 0.005 < P[2] < TZ + 0.14:
                pairs.append((rms, i, j, P))
    pairs.sort(key=lambda p: p[0])
    used_w, used_h, tri = set(), set(), {}
    for rms, i, j, P in pairs:
        if i in used_w or j in used_h:
            continue
        used_w.add(i)
        used_h.add(j)
        tri[i] = (P, rms)
    zs = [P[2] for P, _ in tri.values()]
    z_med = float(np.median(zs)) if zs else z_default
    eggs = []
    H_, W_ = rgb.shape[:2]
    for i, (s, m, t) in enumerate(wc):
        if m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any():  # cut by the image border: not the whole egg
            continue
        z = tri[i][0][2] if i in tri else z_med
        if i in tri and abs(z - z_med) > 0.025:  # a bad pairing: use the others' height
            z = z_med
        P = plane_pts(cam, m, z)
        if len(P) < 30:
            continue
        c, yaw, L, W = ellipse_of(P[:, :2])
        if not (0.025 < W < 0.07 and L < 0.10):  # not one egg (two merged, or a piece)
            continue
        eggs.append(Egg(c, float(z), float(yaw), float(L), float(W), float(s), tri[i][1] if i in tri else -1.0))
    basket = None
    # the basket's rim: its outline from above, on a plane just above the eggs' tops (the eggs lie below the rim)
    z_rim = (z_med + 0.5 * float(np.median([e.width for e in eggs])) + 0.01) if eggs else TZ + 0.06
    if bc:
        m = fill_holes(bc[0][1])
        P = plane_pts(cam, m, z_rim)
        if len(P) > 50:
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cnt = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float64)
            B = cam.to_plane(cnt[:, 0] + 0.5, cnt[:, 1] + 0.5, z_rim)
            B = B[np.isfinite(B).all(1)]
            border = (cnt[:, 0] < 2) | (cnt[:, 0] > rgb.shape[1] - 3) | (cnt[:, 1] < 2) | (cnt[:, 1] > rgb.shape[0] - 3)
            if len(B) > 20:
                from ..hull import circle_fit

                keep = ~border[: len(B)] if len(border) == len(B) else np.ones(len(B), bool)
                cx, cy, r = circle_fit(B[keep, :2] if keep.sum() > 20 else B[:, :2])
                basket = (np.array([cx, cy]), float(r))
    info.update(eggs=[(round(e.xy[0], 4), round(e.xy[1], 4), round(e.z - TZ, 4), round(math.degrees(e.yaw)), round(e.length, 4), round(e.width, 4), round(e.tri, 4))
                      for e in eggs], basket=None if basket is None else (np.round(basket[0], 4).tolist(), round(basket[1], 4)), z_med=round(z_med - TZ, 4))
    return eggs, basket, info


def _rect(cam, rgb, centre, z, span, res):
    img, valid = topview(rgb, cam, centre, 0.0, z, (span, span), res=res)
    return img, valid


def _circle_support(gray, cx, cy, r, n=72):
    """Mean radial intensity step across the circle (inside darker or brighter) and how evenly it holds around it."""
    h, w = gray.shape
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    vals = []
    for dr in (-3.0, 3.0):
        xs = np.clip(cx + (r + dr) * np.cos(ang), 0, w - 1).astype(int)
        ys = np.clip(cy + (r + dr) * np.sin(ang), 0, h - 1).astype(int)
        vals.append(gray[ys, xs].astype(np.float32))
    d = vals[1] - vals[0]
    return float(np.abs(np.mean(d))), float(np.mean(np.sign(d) == np.sign(np.mean(d))))


def find_cups(cam, rgb, centre, z, span, r_lo, r_hi, inside=None, res=0.0005):
    """Round cups in one wrist image: the image warped onto the plane z around centre, circles from Hough (two detectors), kept if
    they lie on the holder (inside: (H, W) bool in the warped frame) and their rim shows an even intensity step.
    -> [(x, y, r, score)] on the plane z."""
    img, valid = _rect(cam, rgb, centre, z, span, res)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(gray, (5, 5), 1.2)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    rmin, rmax = int(r_lo / res), int(r_hi / res) + 1
    found = []
    for src, method, p1, p2 in ((clahe, cv2.HOUGH_GRADIENT, 60, 22), (clahe, cv2.HOUGH_GRADIENT, 40, 16), (clahe, cv2.HOUGH_GRADIENT, 30, 12), (g, cv2.HOUGH_GRADIENT_ALT, 120, 0.5)):
        try:
            cs = cv2.HoughCircles(src, method, dp=1.2 if method == cv2.HOUGH_GRADIENT else 1.5, minDist=int(1.5 * rmin), param1=p1, param2=p2, minRadius=rmin, maxRadius=rmax)
        except cv2.error:
            cs = None
        if cs is not None:
            found += [tuple(c) for c in cs[0]]
    H, W = gray.shape
    out = []
    for cx, cy, r in found:
        if not (0 <= cx < W and 0 <= cy < H) or not valid[int(cy), int(cx)]:
            continue
        if inside is not None and not inside[int(cy), int(cx)]:
            continue
        step, even = _circle_support(clahe, cx, cy, r)
        sc = step * even
        X = centre[0] + (cx + 0.5) * res - W * res / 2
        Y = centre[1] + (cy + 0.5) * res - H * res / 2
        out.append((X, Y, r * res, sc))
    # merge duplicates (same cup from two detectors): keep the best score, average the centre
    out.sort(key=lambda c: -c[3])
    merged = []
    for c in out:
        for k, m in enumerate(merged):
            if math.hypot(c[0] - m[0], c[1] - m[1]) < 0.6 * r_lo:
                break
        else:
            merged.append(c)
    return merged, {"n_raw": len(found), "n": len(merged)}


def holder_job(head, head_mask, looks, prompts, egg_w, n_cups, side=None):
    """The holder from the head mask, two near top-down wrist looks [(cam, rgb, self_mask)] (the cups, by stereo) and a low look from
    the side (its profile carves the space above the box in front of the open lid, which the head and top views cannot).
    -> (Holder or None, info)."""
    seg = SG.segmenter()
    info = {}
    coarse = O.from_head(head, head_mask, height=0.2, res=0.004)
    views = [View(head, head_mask, None, dilate=1, name="head")]
    wmasks = []
    for k, (cam, rgb, self_mask) in enumerate(list(looks) + ([side] if side is not None else [])):
        cands = _wrist_cands(seg, rgb, list(prompts), self_mask, 0.1, 2000, 250000)
        region = O.cone_region(cam, coarse.points, rgb.shape) if coarse.ok else np.ones(rgb.shape[:2], bool)
        kk, inside = O.associate(cands, region, min_inside=0.6)
        if kk is not None:  # SAM often splits it into parts (the box, the upright lid): the largest candidate that contains the best one
            best_m = cands[kk][1]
            whole = [j for j, c in enumerate(cands) if (c[1] & best_m).sum() >= 0.9 * best_m.sum() and (c[1] & region).sum() >= 0.85 * c[1].sum() and c[0] >= 0.15]
            kk = max(whole, key=lambda j: int(cands[j][1].sum())) if whole else kk
        info[f"look{k}"] = {"cands": len(cands), "inside": round(inside, 2), "prompt": None if kk is None else cands[kk][2],
                            "area": None if kk is None else int(cands[kk][1].sum())}
        if kk is None:
            wmasks.append(None)
            continue
        m = fill_holes(cands[kk][1])
        wmasks.append(m)
        border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
        views.append(View(cam, m, self_mask, dilate=2, name=f"top{k}", unknown_near=0.07, truncated=border))
    if len(views) < 2:
        return None, info
    hull = carve(views, res=0.003, zmax=0.25)
    pts = hull.points
    # the open lid from the head and the side look only: a top look's holder mask sometimes leaves the upright lid out and would carve it
    side_view = views[-1] if side is not None and len(wmasks) == len(looks) + 1 and wmasks[-1] is not None else None
    pts_lid = carve([views[0], side_view], res=0.003, zmax=0.25).points if side_view is not None else pts
    if len(pts) < 50:
        return None, info
    # cups: warp each top look onto a plane over the holder, find circles, then triangulate the ones both looks show
    xy_c = np.median(pts[:, :2], 0)
    r_lo = max(0.012, 0.5 * egg_w + 0.0005) if egg_w else 0.015
    r_hi = 0.5 * egg_w + 0.010 if egg_w else 0.032
    z0 = TZ + 0.045
    span = 0.24
    res = 0.0005
    per = []
    for k, (cam, rgb, self_mask) in enumerate(looks):
        cups, ci = find_cups(cam, rgb, xy_c, z0, span, r_lo, r_hi, inside=None, res=res)
        info[f"cups{k}"] = ci
        per.append(cups)
    head_in = cv2.dilate(head_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

    def on_holder(P):
        """The cup's centre falls on the holder in the head image (not on an egg or the basket next to it)."""
        uu, vv, dd = head.project(np.asarray(P, dtype=np.float64)[None])
        iu, iv = int(uu[0]), int(vv[0])
        return dd[0] > 0 and 0 <= iv < head_in.shape[0] and 0 <= iu < head_in.shape[1] and bool(head_in[iv, iu])

    holes = []
    if len(per) == 2 and per[0] and per[1]:
        used = set()
        for a in per[0]:
            best = None
            for j, b in enumerate(per[1]):
                d = math.hypot(a[0] - b[0], a[1] - b[1])
                if j not in used and d < 0.012 and (best is None or d < best[0]):
                    best = (d, j, b)
            if best is None:
                continue
            used.add(best[1])
            b = best[2]
            ua = looks[0][0].project(np.array([[a[0], a[1], z0]]))
            ub = looks[1][0].project(np.array([[b[0], b[1], z0]]))
            P, rms = triangulate([looks[0][0], looks[1][0]], [(ua[0][0], ua[1][0]), (ub[0][0], ub[1][0])])
            if rms < 0.004 and TZ < P[2] < TZ + 0.15 and on_holder(P):
                holes.append((P, 0.5 * (a[2] + b[2]), a[3] + b[3], rms))
    single = False
    if not holes:  # one look only: the cups on the guessed plane (a fallback: the plate's height is then not measured)
        single = True
        cups = per[0] if per and per[0] else (per[1] if len(per) > 1 else [])
        for c in cups:
            if on_holder((c[0], c[1], z0)):
                holes.append((np.array([c[0], c[1], z0]), c[2], c[3], -1.0))
    if not holes:
        info["holes"] = 0
        return None, info
    plate = float(np.median([h[0][2] for h in holes]))

    def lid_of(centre, plate):
        """The open lid from the hull voxels well above the plate (the side look leaves a wedge up to ~5 cm above the box on its side).
        -> (v: unit xy from the cups towards the lid, (back, front, top z, half width), n voxels); v None if nothing stands up."""
        tall = pts_lid[pts_lid[:, 2] > plate + (0.06 if side_view is not None else 0.035)]
        if len(tall) < 20:
            return None, None, 0
        high = tall[tall[:, 2] > plate + 0.08]  # well above anything the side look leaves over the box
        if len(high) < 20:
            high = tall
        d = np.median(high[:, :2], 0) - centre
        v = d / max(np.linalg.norm(d), 1e-6)
        s_ = (high[:, :2] - centre) @ v
        t = (high[:, :2] - centre) @ np.array([-v[1], v[0]])
        back = float(np.percentile(s_, 98))
        front = float(np.clip(np.percentile(s_, 10), back - 0.08, back - 0.015))  # a lid is a slab a few cm thick
        return v, (back, front, float(np.percentile(tall[:, 2], 99.5)), float(np.percentile(np.abs(t), 97))), len(tall)

    if not single and len(holes) < n_cups:
        # cups only one look found: its circle re-projected onto the measured plate; same size as the stereo ones, not under the lid
        c0 = np.mean([h[0][:2] for h in holes], 0)
        v0, lid0, _ = lid_of(c0, plate)
        if v0 is None:
            v0, lid0 = np.array([1.0, 0.0]), (1.0, 1.0, 0.0, 0.0)  # no lid seen: no cup is excluded for being under it
        r_med = float(np.median([h[1] for h in holes]))
        for k, cups in enumerate(per):
            cam = looks[k][0]
            for c in cups:
                if abs(c[2] - r_med) > 0.15 * r_med:
                    continue
                uu, vv, _ = cam.project(np.array([[c[0], c[1], z0]]))
                P = cam.to_plane(uu, vv, plate)[0]
                if not np.isfinite(P).all() or float((P[:2] - c0) @ v0) > lid0[1] - 0.5 * r_med or not on_holder(P):
                    continue
                if any(np.linalg.norm(P[:2] - h[0][:2]) < 2.0 * r_med for h in holes):  # cups are disjoint circles
                    continue
                holes.append((P, c[2], c[3], -2.0))
    # the best n_cups by score, at least a cup apart
    holes.sort(key=lambda h: -h[2])
    pick = []
    for h in holes:
        if all(np.linalg.norm(h[0][:2] - p[0][:2]) > 1.9 * h[1] for p in pick):
            pick.append(h)
        if len(pick) >= n_cups:
            break
    cup_r = float(np.median([h[1] for h in pick]))
    centre = np.mean([h[0][:2] for h in pick], 0)
    v, lid, n_tall = lid_of(centre, plate)
    info.update(holes=len(pick), single=single, stereo=sum(h[3] >= 0 for h in pick), plate=round(plate - TZ, 4), cup_r=round(cup_r, 4), n_tall=n_tall,
                cups=[np.round(h[0], 4).tolist() + [round(h[2], 1), round(h[3], 4)] for h in pick])
    seen_lid = v is not None
    if not seen_lid:  # no upright part seen: the frame is only used for ordering and clearance, the lid is not pushed
        info["lid"] = "not seen"
        v, lid = np.array([1.0, 0.0]), (0.0, 0.0, plate, 0.0)
    u = np.array([-v[1], v[0]])
    # the box (for the hand's clearance): the hull below the plate, extents along u and v
    low = pts[pts[:, 2] < plate - 0.004]
    if len(low) > 30:
        bs, bt = (low[:, :2] - centre) @ v, (low[:, :2] - centre) @ u
        box = (float(np.percentile(bs, 2)), float(np.percentile(bs, 98)), float(np.percentile(np.abs(bt), 97)))
    else:
        box = (-2.5 * cup_r, 2.5 * cup_r, 2.5 * cup_r)
    hd = Holder([h[0] for h in pick], plate, centre, v, u, lid[0], lid[1], lid[2], lid[3], cup_r, pts[:: max(1, len(pts) // 1500)], info)
    hd.info.update(seen_lid=seen_lid, box=box)
    info.update(v=np.round(v, 3).tolist(), lid=[round(lid[0], 4), round(lid[1], 4), round(lid[2] - TZ, 4), round(lid[3], 4)], box=np.round(box, 4).tolist())
    return hd, info


def _axis_plane(cam, m):
    """A vertical thing's silhouette -> the vertical plane through the camera that contains its axis: (point, unit normal (xy))."""
    rows = np.nonzero(m.any(1))[0]
    widths = np.array([m[r].sum() for r in rows])
    sel = rows[widths >= 0.8 * widths.max()]
    us = np.array([np.nonzero(m[r])[0].mean() for r in sel]) + 0.5
    d = cam.rays(np.array([us.mean()]), np.array([sel.mean() + 0.5]))[0]
    n = np.array([d[1], -d[0]])  # horizontal normal of the plane spanned by the ray and the vertical
    return cam.pos[:2], n / max(np.linalg.norm(n), 1e-9)


def egg_axis_job(views, prompts, expect, radius=0.06):
    """Where a hanging (upright) egg's axis is, from its masks in two or more views [(cam, rgb, exclude)]: in each view the mask of the
    prompt nearest the expected centre (projected), its widest rows give a vertical plane through the camera; the planes meet in the
    axis. Occlusion of its top by the fingers does not matter (only the widest part is used). -> (xy or None, info)."""
    seg = SG.segmenter()
    planes, info = [], {}
    for k, (cam, rgb, excl) in enumerate(views):
        res = seg.many(rgb, list(prompts), 0.15, 30)
        u0, v0, d0 = cam.project(np.asarray(expect)[None])
        px = radius * cam.K[0] / max(float(d0[0]), 0.05)
        best = None
        for t in prompts:
            sc, ms = res[t]
            for sc_, m in zip(sc, ms):
                if excl is not None:
                    m = m & ~excl
                if m.sum() < 40:
                    continue
                cu, cv = centroid_px(m)
                dist = math.hypot(cu - u0[0], cv - v0[0])
                if dist < px and (best is None or dist - 20 * sc_ < best[0]):
                    best = (dist - 20 * sc_, m, float(sc_))
        if best is None:
            info[f"v{k}"] = None
            continue
        planes.append(_axis_plane(cam, best[1]))
        info[f"v{k}"] = {"sam": round(best[2], 2), "area": int(best[1].sum())}
    if len(planes) < 2:
        return None, info
    A = np.array([n for _, n in planes])
    b = np.array([n @ c for c, n in planes])
    if abs(np.linalg.det(A.T @ A)) < 1e-4:
        return None, info
    xy = np.linalg.lstsq(A, b, rcond=None)[0]
    info["xy"] = np.round(xy, 4).tolist()
    return xy, info


def egg_on_cup_job(cam, rgb, excl, prompts, hole, plate_z, egg_w, egg_l):
    """After letting go: how tall the egg over this cup stands above the plate in a side view (the free arm's wrist camera, parked low
    beside the holder). An egg down in its cup shows only its top (< ~half its length above the plate); one lying across the cup shows
    its whole width above it, its middle ~ half its width above the plate. -> (state 'in' / 'across' / 'none', info)."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.15, 30)
    u0, v0, d0 = cam.project(np.array([[hole[0], hole[1], plate_z]]))
    px = 0.045 * cam.K[0] / max(float(d0[0]), 0.05)
    best = None
    for t in prompts:
        sc, ms = res[t]
        for sc_, m in zip(sc, ms):
            if excl is not None:
                m = m & ~excl
            if m.sum() < 30:
                continue
            cu, cv = centroid_px(m)
            dist = math.hypot(cu - u0[0], cv - v0[0])
            if dist < px and (best is None or dist < best[0]):
                best = (dist, m, float(sc_))
    if best is None:
        return "none", {}
    m = best[1]
    rows = np.nonzero(m.any(1))[0]
    cols = np.nonzero(m.any(0))[0]
    # the mask's top row on the vertical line through the cup: its height above the plate
    top = cam.rays(np.array([cols.mean() + 0.5]), np.array([rows.min() + 0.5]))[0]
    o = cam.pos
    dh = np.hypot(hole[0] - o[0], hole[1] - o[1])
    t = dh / max(np.hypot(top[0], top[1]), 1e-6)
    z_top = o[2] + t * top[2]
    h = float(z_top - plate_z)
    state = "across" if h > 0.62 * egg_w else "in"
    return state, {"top_above_plate": round(h, 4), "sam": round(best[2], 2)}


def _egg_mask_near(seg, rgb, prompts, excl, cam, point, radius, min_area):
    """The SAM mask of the prompts nearest the projection of `point` (within `radius` m), largest first when tied."""
    res = seg.many(rgb, list(prompts), 0.15, 30)
    u0, v0, d0 = cam.project(np.asarray(point)[None])
    px = radius * cam.K[0] / max(float(d0[0]), 0.03)
    best = None
    for t in prompts:
        sc, ms = res[t]
        for sc_, m in zip(sc, ms):
            m = m & ~excl if excl is not None else m
            a = int(m.sum())
            if a < min_area:
                continue
            cu, cv = centroid_px(m)
            d = math.hypot(cu - u0[0], cv - v0[0])
            if d < px and (best is None or d - 0.002 * a < best[0]):
                best = (d - 0.002 * a, m, float(sc_), (cu, cv))
    return best


def egg_centre_job(cam, rgb, self_mask, prompts, centre, z):
    """The egg below the open hand (its own wrist camera, at the pre-grasp): the centre of its silhouette nearest the expected centre,
    on the horizontal plane at the egg's centre height. -> (xy or None, info)."""
    seg = SG.segmenter()
    b = _egg_mask_near(seg, rgb, prompts, self_mask, cam, np.r_[centre[:2], z], 0.03, 300)
    if b is None:
        return None, {"found": False}
    m = b[1]
    vs, us = np.nonzero(m)
    if us.min() <= 2 or vs.min() <= 2 or us.max() >= m.shape[1] - 3 or vs.max() >= m.shape[0] - 3:
        return None, {"found": True, "cut": True}
    ray = cam.rays(np.array([b[3][0]]), np.array([b[3][1]]))[0]
    if abs(ray[2]) < 1e-3:
        return None, {"found": True}
    t = (z - cam.pos[2]) / ray[2]
    xy = (cam.pos + t * ray)[:2]
    return xy, {"found": True, "area": int(m.sum()), "d_mm": np.round(1000 * (xy - np.asarray(centre[:2])), 1).tolist()}


def egg_in_hand_job(views, prompts, tcp, R):
    """Where the held egg's middle is in the hand: its silhouette centre in the hand's own wrist camera (the egg right in front of it)
    and in the head camera, triangulated (the wrist camera sits on the fingers' mid-plane, so it alone cannot tell the depth); the
    fingers centre the egg along the closing axis, so that component is set to 0. views: [(wrist Cam, rgb, self mask), (head Cam, rgb)].
    -> (offset in the hand frame (approach, closing, third) or None, info)."""
    seg = SG.segmenter()
    (cw, rw, sw), (ch, rh) = views
    bw = _egg_mask_near(seg, rw, prompts, sw, cw, tcp, 0.06, 300)
    bh = _egg_mask_near(seg, rh, prompts, None, ch, tcp, 0.05, 40)
    info = {"wrist": None if bw is None else int(bw[1].sum()), "head": None if bh is None else int(bh[1].sum())}
    if bw is None or bh is None:
        return None, info
    P, rms = triangulate([cw, ch], [bw[3], bh[3]])
    Rn = R.numpy().astype(np.float64) if hasattr(R, "numpy") else np.asarray(R, dtype=np.float64)
    off = Rn.T @ (P - np.asarray(tcp))
    info.update(rms_mm=round(1000 * rms, 1), off_mm=np.round(1000 * off, 1).tolist())
    off[1] = 0.0
    if rms > 0.008 or np.linalg.norm(off) > 0.035:
        return None, info
    return off, info


def observe_pose_plan(ctx, arm, hd: Holder):
    """A wrist-camera pose of the free hand that sees the holder's cups from the side, low enough to see an egg hanging over them, away
    from the lid and from the placing hand."""
    target = np.r_[hd.centre, hd.plate_z + 0.035]
    return ctx.rig.plan_look(arm, target, ctx.q[arm], dists=(0.30, 0.34, 0.26), elevs_deg=(28.0, 35.0, 22.0), azims_deg=(60.0, 45.0, 75.0, 30.0, 90.0))


# ---------------------------------------------------------------------------------------------------- looks


def look_at(ctx, arm, plan, kind):
    """Move `arm`'s wrist camera to a planned look, wait for a frame, -> (Cam, rgb, self_mask)."""
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], 1.0, via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.015, cap=45, what=f"look_{kind}")}, f"look_{kind}")
    yield from ctx.steps(2)
    rgb = ctx.rgb(WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    sm = S.wrist_self_mask(ctx, arm)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": View(cam, sm, None), "kind": kind, "arm": arm})  # dev records: the self mask
    return cam, rgb, sm


def top_plan(ctx, arm, target, heights, offsets=((0.0, 0.0), (0.0, -0.04), (0.04, 0.0), (-0.04, 0.0), (0.0, -0.08))):
    """A near top-down look at target: the camera as nearly straight above it as the arm reaches (offsets first, then heights)."""
    for off in offsets:
        plan = ctx.rig.plan_top_look(arm, np.asarray(target, dtype=np.float64), ctx.q[arm], heights=heights, offsets=(off,))
        if plan is not None:
            return plan
    return None


# ---------------------------------------------------------------------------------------------------- grasp


def room(egg, others, basket, ang, half, off_vec):
    """Free space around the two fingers closing along heading `ang` on this egg (each finger a 2 cm wide plate): distance to the
    nearest other egg's outline and to the basket's wall (its floor is taken as the outline radius less 2.5 cm)."""
    c = egg.xy + off_vec
    uc = np.array([math.cos(ang), math.sin(ang)])
    wc = np.array([-uc[1], uc[0]])
    worst = 1.0
    for sgn in (-1.0, 1.0):
        for dw in (-0.009, 0.0, 0.009):
            for du in (0.0, 0.010):
                p = c + sgn * (half + 0.002 + du) * uc + dw * wc
                for o in others:
                    q = p - o.xy
                    cy, sy = math.cos(o.yaw), math.sin(o.yaw)
                    a_, b_ = cy * q[0] + sy * q[1], -sy * q[0] + cy * q[1]
                    d = math.hypot(a_, b_)
                    if d < 1e-9:
                        return -0.05
                    rr = 1.0 / math.sqrt((a_ / d) ** 2 / (0.5 * o.length) ** 2 + (b_ / d) ** 2 / (0.5 * o.width) ** 2)
                    worst = min(worst, d - rr)
                if basket is not None:
                    worst = min(worst, (basket[1] - 0.025) - float(np.linalg.norm(p - basket[0])))
    return worst


def egg_grasps(egg, others, basket, margin=0.008, dz=None):
    """Grasp candidates on one egg: closing axis across the egg (within 30 deg), HANG_OFF along it either way; cost from the room.
    dz: TCP above the egg's centre (higher for an egg lying on something the fingertips must not touch)."""
    half = 0.5 * egg.width + margin
    out = []
    u_long = np.array([math.cos(egg.yaw), math.sin(egg.yaw)])
    for d in (0, 12, -12, 24, -24):
        ang = egg.yaw + math.pi / 2 + math.radians(d)
        for sgn in (1.0, -1.0):
            off = sgn * HANG_OFF * u_long
            r = room(egg, others, basket, ang, half, off)
            zc = egg.z + (GRASP_DZ if dz is None else dz)
            pos = np.array([egg.xy[0] + off[0], egg.xy[1] + off[1], zc])
            radial = 0.0
            if basket is not None and np.linalg.norm(egg.xy - basket[0]) > 0.02:  # a bowl's floor rises towards its wall
                rd = (egg.xy - basket[0]) / np.linalg.norm(egg.xy - basket[0])
                radial = abs(math.cos(ang) * rd[0] + math.sin(ang) * rd[1]) * min(1.0, np.linalg.norm(egg.xy - basket[0]) / (0.6 * basket[1]))
            g = G.Grasp(pos, float(wrap(ang)), float(half), float(egg.width), float(0.2 - 8.0 * min(r, 0.02) + 0.0004 * abs(d) + 0.03 * radial), float(zc - TIP - TZ), False, "egg",
                        tuple(math.radians(t) for t in (0.0, 12.0, -12.0, 24.0, -24.0)))
            g.info.update(room=round(r, 4), off=round(sgn * HANG_OFF, 4), radial=round(radial, 2))
            out.append(g)
    out.sort(key=lambda g: g.cost)
    return out


def _guard(ctx, arm):
    """Stop this script if the arm's joint readings broke down (a physics blow-up leaves huge values; a straight-line motion built
    from them would interpolate forever and stall every env)."""
    q = ctx.q[arm]
    if not bool(torch.isfinite(q).all()) or float(q.abs().max()) > 6.5:
        raise RuntimeError(f"joint readings of arm {arm} broke down")


def reading_for(width):
    """Gripper reading when the fingers rest on a thing this wide (calib.gap_of_reading inverted)."""
    return (0.5 * width - 0.0015) / 0.054


@dataclass
class EggHeld:
    arm: int
    egg: Egg
    plan: G.PickPlan
    reading: float
    off: float


def pick_egg(ctx, arm, egg, cands, other_mask=None, tries=3, lift=0.12, prompts=None):
    """Grasp the egg (hand down, across it) with a centring two-stage close, lift. -> EggHeld or None."""
    arms = ctx.arms
    used = []
    expect = reading_for(egg.width)
    for k in range(tries):
        plan = yield from ctx.call(G.plan_pick, arms, cands, ctx.q.clone(), (arm,), tuple(used), lift=lift, cam=ctx.head, other_mask=other_mask, pre_d=0.07,
                                   n_cands=10, tilt_cost=0.002, pool="cpu")
        if plan is None:
            ctx.note("egg pick: no reachable grasp")
            if k == 0:
                ctx.mem["pick_why"] = "no reach"
            return None
        g = plan.g
        used.append((g.pos, g.ang))
        ctx.note("egg pick plan", plan.info, g.info)
        oc = G.open_cmd(g.half)
        yield from ctx.run({arm: safe_joint_move(arms, arm, ctx.q[arm], plan.q_pre, oc, via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.02, cap=60, what="to_pre")}, "to_pre")
        _guard(ctx, arm)
        pos, q_down, pre = plan.pos, plan.q, plan.pre
        if PRECENTRE and prompts:
            yield from ctx.steps(1)
            cam_w, rgb_w = ctx.wrist_cam(arm), ctx.rgb(WR[arm]).copy()
            if ctx.shell.hook:  # development records only
                ctx.shell.hook("look", ctx, {"rgb": rgb_w, "cam": cam_w, "view": None, "kind": "precentre", "arm": arm})
            xy, cinfo = yield from ctx.call(egg_centre_job, cam_w, rgb_w, S.wrist_self_mask(ctx, arm), list(prompts), egg.xy, egg.z)
            ctx.note("egg pick: precentre", cinfo)
            if xy is not None:
                d = np.r_[xy - egg.xy, 0.0]
                if 0.0015 < np.linalg.norm(d) < 0.015:
                    qn, okn = arms.solve(arm, tuple(np.asarray(plan.pos) + d), plan.R, plan.q, seeds=6, iters=40)
                    if okn:
                        pos, q_down = np.asarray(plan.pos) + d, qn
                        p_now, _ = arms.fk(arm, ctx.q[arm])
                        pre = p_now.numpy().astype(np.float64) + d
        yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], pre, pos, plan.R, oc, q_down, v=0.014, lim=0.08, v_end=0.006, end_len=0.02,
                                              settle_tol=0.01, cap=30, what="down")}, "down")
        pd, _ = arms.fk(arm, ctx.q[arm])
        short = float(pd[2]) - float(pos[2])
        if short > 0.003:
            ctx.note("egg pick: stopped short of the grasp by", round(1000 * short, 1), "mm")
        why = None
        for rc in range(1 + RECLOSE):
            # first to just wider than the egg (finger faces 4 mm apart from it: the position-held fingers push it to the middle and
            # square it up), then shut. The command is in the reading's scale (finger faces), not the fingertip scale of the approach.
            yield from ctx.run({arm: Grip(None, reading_for(egg.width + 0.004), min_t=3, cap=10, ramp=0.06, what="centre")}, "centre")
            yield from ctx.run({arm: Grip(None, 0.0, min_t=4, cap=14, ramp=0.08, what="close")}, "close")
            yield from ctx.run({arm: Hold(None, 0.0, n=2, what="squeeze")}, "squeeze")
            r = float(ctx.grip[arm])
            if r < 0.4 * expect:
                why = "missed"
                break
            if r < expect - 0.06:  # shut on a narrow part (near an end): a weak hold that turns in the fingers
                why = "narrow"
                break
            if r <= expect + ACCEPT:
                break
            ctx.note("egg pick: off centre", round(r, 3), "expect", round(expect, 3))
            if ctx.shell.hook:  # development records only: the wrist view of a grasp gone diagonal
                ctx.shell.hook("look", ctx, {"rgb": ctx.rgb(WR[arm]).copy(), "cam": ctx.wrist_cam(arm), "view": None, "kind": f"diag{rc}", "arm": arm})
            if rc == RECLOSE:  # held along a diagonal: it slips out on the way (old expert: 90% of such carries)
                why = "diagonal"
        if why is None:
            ref = float(ctx.grip[arm])

            def slipped():
                return "slipped" if float(ctx.grip[arm]) < 0.4 * expect else None

            _guard(ctx, arm)
            why = yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=LIFT_V, lim=0.05, cap=40, what="lift")},
                                     "lift", until=slipped)
            if not why:
                ctx.note("egg held", round(float(ctx.grip[arm]), 3), "expect", round(expect, 3), "ref", round(ref, 3))
                return EggHeld(arm, egg, plan, float(ctx.grip[arm]), float(g.info.get("off", 0.0)))
        ctx.note("egg pick:", why, round(float(ctx.grip[arm]), 3))
        p, R = arms.fk(arm, ctx.q[arm])
        p = p.numpy().astype(np.float64)
        yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
        _guard(ctx, arm)
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.014, cap=12, what="up")}, "up")
    return None


# ---------------------------------------------------------------------------------------------------- placement


def level_rot(psi, h_sign, theta):
    """Hand near level: closing axis horizontal at heading psi, approach a = cos(theta) h - sin(theta) z with h the horizontal
    perpendicular to it (h_sign picks which way). An egg held across its middle with the hand pointing down lies along the hand's third
    axis; turned into this pose it stands upright, leaning theta (its top towards the approach)."""
    u = np.array([math.cos(psi), math.sin(psi), 0.0])
    h = h_sign * np.cross([0.0, 0.0, 1.0], u)
    a = math.cos(theta) * h - math.sin(theta) * np.array([0.0, 0.0, 1.0])
    return torch.tensor(np.stack((a, u, np.cross(a, u)), 1), dtype=torch.float32)


def _hand_points(width):
    """Sample points of the gripper holding something `width` wide, in the TCP frame (columns: approach, closing axis, third axis):
    the housing (8.4 cm deep, 17.4 cm along the closing axis, 6 cm thick) and the two closed fingers. Robot model (calib)."""
    pts = [[x, y, z] for x in (-0.145, -0.115, -0.088, -0.062) for y in np.linspace(-0.087, 0.087, 7) for z in (-0.03, 0.0, 0.03)]
    for sy in (-1.0, 1.0):
        for x in (-0.05, -0.03, -0.01, 0.0, TIP):
            for z in (-0.011, 0.0, 0.011):
                pts.append([x, sy * (0.5 * width + 0.006), z])
    return np.array(pts)


def hand_hits(hd: Holder, p_tcp, R, width, standing=(), margin=0.006, length=0.06):
    """Would the gripper at this pose touch the open lid, the box (up to its rim, RIM above the plate) or an egg standing in a cup?"""
    Rn = R.numpy() if hasattr(R, "numpy") else np.asarray(R)
    P = np.asarray(p_tcp) + _hand_points(width) @ Rn.T
    rel = P[:, :2] - hd.centre
    s_, t_ = rel @ hd.v, rel @ hd.u
    z = P[:, 2]
    if hd.info.get("seen_lid"):
        if np.any((s_ > hd.lid_front - margin) & (s_ < hd.lid_back + margin) & (np.abs(t_) < hd.lid_half + margin) & (z < hd.lid_top + margin)):
            return True
    b0, b1, bt = hd.info["box"]
    if np.any((s_ > b0 - margin) & (s_ < b1 + margin) & (np.abs(t_) < bt + margin) & (z < hd.plate_z + RIM)):
        return True
    for c in standing:  # an egg standing in a cup shows its narrower top above the plate (< 0.8 of its half width), up to ~half its length
        if np.any((np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 0.4 * width + 0.003) & (z < hd.plate_z + 0.5 * length - 0.006)):
            return True
    return False


def _rot_z(R, psi):
    c, s = math.cos(psi), math.sin(psi)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return torch.tensor(Rz @ (R.numpy() if hasattr(R, "numpy") else np.asarray(R)), dtype=torch.float32)


def _rot_local(R, axis, th):
    """R turned by th about its own column `axis` (1: the closing axis, 2: the third axis)."""
    c, s_ = math.cos(th), math.sin(th)
    if axis == 1:
        M = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])
    else:
        M = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    Rn = R.numpy() if hasattr(R, "numpy") else np.asarray(R)
    return torch.tensor(Rn @ M, dtype=torch.float32)


def plan_drop(arms, arm, q_now, R_now, hd: Holder, hole, carry_z, egg_width, egg_length, standing=()):
    """The human demonstrations' placement: the hand keeps pointing (about) down, carries the egg lying in the fingers to just above
    the cup and opens wide; the egg drops the last DROP_H and settles into the cup. Candidate poses: the hand as it holds the egg,
    turned about the vertical (the egg turns with it; the cup is round) and tilted up to 35 deg about its closing or third axis (as the
    demonstrators' hands, 25-40 deg: the hand's body then leans away from the open lid); the hand must clear the lid, the box and the
    eggs already in. The egg's middle is at the TCP (held across it), its lowest point DROP_H above the plate.
    -> ((R, tcp, over, q_release, tilt_deg, psi, axis, lower_end_rel, q_over), n_clear) or (None, n_clear), like plan_place. Pure (CPU pool)."""
    hx, hy = float(hole[0]), float(hole[1])
    cand = []
    for axis, t_deg in ((0, 0.0), (1, 20.0), (1, -20.0), (2, 20.0), (2, -20.0), (1, 35.0), (1, -35.0), (2, 35.0), (2, -35.0)):
        Rt = R_now if axis == 0 else _rot_local(R_now, axis, math.radians(t_deg))
        for k in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6):
            psi = k * math.pi / 6.0
            R = _rot_z(Rt, psi)
            Rn = R.numpy().astype(np.float64)
            # the egg's lowest point below its middle: semi-axes W/2 along the approach and the closing axis, L/2 along the third axis
            down = math.sqrt((0.5 * egg_width * Rn[2, 0]) ** 2 + (0.5 * egg_width * Rn[2, 1]) ** 2 + (0.5 * egg_length * Rn[2, 2]) ** 2)
            tcp = np.array([hx, hy, hd.plate_z + DROP_H + down])
            over = np.array([hx, hy, max(carry_z, tcp[2] + 0.03)])
            if any(hand_hits(hd, tcp + f * (over - tcp), R, egg_width, standing, length=egg_length) for f in (0.0, 0.15, 0.3, 0.5, 0.75, 1.0)):
                continue
            cand.append((abs(k) + 0.08 * abs(t_deg), R, tcp, over, psi, t_deg, axis))
    if not cand:
        return None, 0
    cand.sort(key=lambda c: c[0])
    for _, R, tcp, over, psi, t_deg, axis in cand[:12]:
        (qr, okr), = arms.solve_many(arm, [(tcp, R)], q_now[arm])
        if not okr:
            continue
        q, ok = qr, True  # the straight descent must be followable on one branch
        for f in (0.25, 0.5, 0.75, 1.0):
            q2, ok2 = arms.follow(arm, tcp + f * (over - tcp), R, q, iters=30)
            if not ok2 or float((q2 - q).abs().max()) > 0.5:
                ok = False
                break
            q = q2
        if ok:
            return (R, tcp, over, qr, t_deg, psi, float(axis), float(DROP_H), q), len(cand)
    return None, len(cand)


def plan_place(arms, arm, q_now, hd: Holder, hole, carry_z, egg_width, egg_length, standing=()):
    """The near-level placing pose for a cup: tilt, closing-axis heading and approach side such that the hand clears the lid, the box
    and the standing eggs, preferring a hand coming from the arm's side; IK for the pose over the cup and the release pose.
    -> ((R, tcp, over, q_release, tilt_deg, psi, h_sign, lower_end_rel), n_clear) or (None, n_clear). Pure (CPU pool)."""
    hx, hy = float(hole[0]), float(hole[1])
    half_l = 0.5 * egg_length
    base = np.asarray(calib.ARM_BASE_POS[arm][:2])
    cand = []
    for th_deg in (LEVEL_TILT, LEVEL_TILT + 8.0, LEVEL_TILT - 6.0, LEVEL_TILT + 16.0):
        th = math.radians(th_deg)
        fl = TIP * math.sin(th) + 0.011 * math.cos(th)  # the fingers' lowest point below the TCP
        z_tcp = hd.plate_z + TIP_CLEAR + fl
        for k in range(12):
            psi = k * math.pi / 6.0
            for h_sign in (1.0, -1.0):
                R = level_rot(psi, h_sign, th)
                Rn = R.numpy().astype(np.float64)
                a, w = Rn[:, 0], Rn[:, 2]
                up = w if w[2] > 0 else -w  # the egg's axis, upwards
                mid = np.array([0.0, 0.0, z_tcp]) + GRASP_DZ * a  # the egg's middle: GRASP_DZ ahead of the TCP (where it was grasped)
                k_pl = (mid[2] - hd.plate_z) / max(up[2], 1e-3)
                # its axis crosses the plate at the cup's centre
                tcp = np.array([hx + k_pl * up[0] - GRASP_DZ * a[0], hy + k_pl * up[1] - GRASP_DZ * a[1], z_tcp])
                over = np.array([tcp[0], tcp[1], carry_z])
                if any(hand_hits(hd, tcp + f * (over - tcp), R, egg_width, standing, length=egg_length) for f in (0.0, 0.15, 0.3, 0.5, 0.75, 1.0)):
                    continue
                to_cup = np.array([hx, hy]) - base
                d_arm = float(np.dot(a[:2], to_cup) / max(np.linalg.norm(to_cup) * np.linalg.norm(a[:2]), 1e-6))  # 1: from the arm's side
                low_rel = float(mid[2] - half_l * up[2] - hd.plate_z)
                cand.append((0.02 * abs(th_deg - LEVEL_TILT) - 0.2 * d_arm, R, tcp, over, th_deg, psi, h_sign, low_rel))
    if not cand:
        return None, 0
    cand.sort(key=lambda c: c[0])
    chosen = None
    for cost, R, tcp, over, th_deg, psi, h_sign, low_rel in cand[:16]:
        (qr, okr), = arms.solve_many(arm, [(tcp, R)], q_now[arm])
        if not okr:
            continue
        q, ok = qr, True  # the straight descent must be followable on one branch: follow it upwards from the release pose
        for f in (0.2, 0.4, 0.6, 0.8, 1.0):
            q2, ok2 = arms.follow(arm, tcp + f * (over - tcp), R, q, iters=30)
            if not ok2 or float((q2 - q).abs().max()) > 0.5:
                ok = False
                break
            q = q2
        if ok:
            chosen = (R, tcp, over, qr, th_deg, psi, h_sign, low_rel, q)  # q: the over-the-cup pose on the release pose's branch
            break
    return chosen, len(cand)


def place_egg(ctx, held: EggHeld, hd: Holder, hole, carry_z, observer=None, prompts=("egg",), standing=(), plan=None):
    """Carry the egg over the cup turning the hand near level (the egg, held across its middle, turns upright with it), put the point
    of its axis at the plate level over the cup's centre (its lower end just inside the cup, the fingers just above the plate), let go
    wide and fast, back off. observer: the other arm, parked with its wrist camera on the holder: the held egg's middle is located
    (head + that view) and the hand shifted to centre it before lowering. -> True if the moves were planned."""
    arm, arms = held.arm, ctx.arms
    egg = held.egg
    hx, hy, _ = hole
    p0, R0 = arms.fk(arm, ctx.q[arm])
    p0 = p0.numpy().astype(np.float64)
    chosen, n_clear = plan if plan is not None else (yield from ctx.call(plan_place, arms, arm, ctx.q.clone(), hd, hole, carry_z, egg.width, egg.length, tuple(standing), pool="cpu"))
    if chosen is None:
        ctx.note("place: no pose for the cup", np.round(hole, 3).tolist(), "clear poses", n_clear)
        return False
    R, rel, over, qr, th_deg, psi, h_sign, low_rel, q_over = chosen
    ctx.note("place plan", {"hole": np.round(hole, 4).tolist(), "tilt": th_deg, "psi": round(math.degrees(psi)), "z_rel": round(rel[2] - hd.plate_z, 4),
                            "lower_end_rel": round(low_rel, 4)})
    # up, across in front of the lid (first along -v if the hand is behind the cups' line), turning on the way, then down
    up = np.array([p0[0], p0[1], max(p0[2], carry_z)])
    legs = [("carry_up", p0, up, None)]
    s_now = float((up[:2] - hd.centre) @ hd.v)
    s_hole = float((np.array([hx, hy]) - hd.centre) @ hd.v)
    if hd.info.get("seen_lid") and s_now > s_hole + 0.01:
        mid = np.r_[up[:2] - (s_now - s_hole) * hd.v, carry_z]
        legs.append(("carry_front", up, mid, None))
        up = mid
    legs.append(("carry", up, over, R))
    ref = float(ctx.grip[arm])  # the reading with the egg in the fingers

    def lost():  # the fingers closed on nothing: the egg slipped out
        return "lost" if WATCH and float(ctx.grip[arm]) < 0.5 * ref else None

    Rc = R0
    for name, pa, pb, R1 in legs:
        if np.linalg.norm(pb - pa) < 1e-4 and R1 is None:
            continue
        _guard(ctx, arm)
        m = Line(arms, arm, ctx.q[arm], pa, pb, Rc, 0.0, v=CARRY_V, R1=R1, lim=CARRY_LIM, eased=True, cap=150, what=name)
        if not m.ok:
            qf, okf = arms.solve(arm, tuple(pb), R1 if R1 is not None else Rc, ctx.q[arm], seeds=24, iters=60)
            m = JointMove(qf, 0.0, v=0.05, tol=0.02, cap=100, what=name + "_joint")
        why = yield from ctx.run({arm: m}, name, until=lost)
        if why:  # not carried on with an empty hand (V2R did, ~100 steps for nothing)
            ctx.tq[arm] = ctx.q[arm].clone()
            ctx.note("egg lost on the carry", name, round(float(ctx.grip[arm]), 3), "ref", round(ref, 3))
            yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=6, ramp=0.5, what="open_empty")}, "open_empty")
            return "lost"
        if R1 is not None:
            Rc = R1
    # onto the descent's branch (the carry may end on another one; the straight descent then cannot be followed)
    if float((ctx.q[arm] - q_over).abs().max()) > 0.03:
        yield from ctx.run({arm: JointMove(q_over, 0.0, v=0.06, tol=0.01, cap=40, what="to_branch")}, "to_branch")
    yield from ctx.steps(2)
    if IN_HAND:
        # where the egg really sits in the hand (its own wrist camera), now that the hand is turned: shift the hand to put it where planned
        p, _ = arms.fk(arm, ctx.q[arm])
        p = p.numpy().astype(np.float64)
        cam_a, rgb_a = ctx.wrist_cam(arm), ctx.rgb(WR[arm]).copy()
        if ctx.shell.hook:  # development records only
            ctx.shell.hook("look", ctx, {"rgb": rgb_a, "cam": cam_a, "view": None, "kind": "in_hand", "arm": arm})
        hv = (ctx.head, ctx.rgb("cam_head").copy())
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": hv[1], "cam": ctx.head, "view": None, "kind": "in_hand_head", "arm": arm})
        off, hinfo = yield from ctx.call(egg_in_hand_job, [(cam_a, rgb_a, S.wrist_self_mask(ctx, arm)), hv], list(prompts), p, R)
        if off is not None:
            Rn = R.numpy().astype(np.float64)
            d = (GRASP_DZ * Rn[:, 0] - Rn @ off)[:2]  # planned middle - actual middle (both relative to the TCP), horizontal part
            hinfo["shift_mm"] = np.round(1000 * d, 1).tolist()
            if np.linalg.norm(d) < 0.03:
                over, rel = over + np.r_[d, 0.0], rel + np.r_[d, 0.0]
                qn, okn = arms.solve(arm, tuple(rel), R, qr, seeds=8, iters=40)
                qr = qn if okn else qr
                _guard(ctx, arm)
                yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], p, over, R, 0.0, qr, v=0.006, lim=0.03, cap=14, what="centre_egg")}, "centre_egg")
        ctx.note("in hand", hinfo)

    def observe(tag):
        """Where the held egg's middle really is (head + the other arm's wrist camera) -> the shift (xy) that puts it where it belongs."""
        p, _ = arms.fk(arm, ctx.q[arm])
        p = p.numpy().astype(np.float64)
        views = [(ctx.head, ctx.rgb("cam_head").copy(), None), (ctx.wrist_cam(observer), ctx.rgb(WR[observer]).copy(), S.wrist_self_mask(ctx, observer))]
        if ctx.shell.hook:  # development records only
            for kind, (cam_, rgb_, _) in zip(("observe_head", "observe_wrist"), views):
                ctx.shell.hook("look", ctx, {"rgb": rgb_, "cam": cam_, "view": None, "kind": f"{kind}_{tag}", "arm": observer})
        xy, oinfo = yield from ctx.call(egg_axis_job, views, list(prompts), p)
        d = None
        if xy is not None:
            a_ = R.numpy().astype(np.float64)[:, 0]
            d = rel[:2] + GRASP_DZ * a_[:2] - xy  # where the egg's middle belongs (GRASP_DZ ahead of the release TCP)
            oinfo["dxy_mm"] = np.round(1000 * d, 1).tolist()
            if np.linalg.norm(d) > 0.02:
                d = None
        ctx.note("observe " + tag, oinfo)
        return d, p

    if observer is not None:
        d, p = yield from observe("over")
        if d is not None:
            over, rel = over + np.r_[d, 0.0], rel + np.r_[d, 0.0]
            qn, okn = arms.solve(arm, tuple(rel), R, qr, seeds=8, iters=40)
            qr = qn if okn else qr
            _guard(ctx, arm)
            yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], p, over, R, 0.0, qr, v=0.006, lim=0.03, cap=12, what="centre_egg")}, "centre_egg")
        # down to just above the release, look once more (the egg may have turned a little in the fingers on the way)
        near = rel + np.array([0.0, 0.0, 0.025])
        _guard(ctx, arm)
        yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], over, near, R, 0.0, qr, v=0.010, v_end=0.005, end_len=0.02, lim=0.04, cap=30, what="near")}, "near")
        yield from ctx.steps(2)
        d, p = yield from observe("near")
        if d is not None and np.linalg.norm(d) > 0.0015:
            rel = rel + np.r_[d, 0.0]
            near = near + np.r_[d, 0.0]
            qn, okn = arms.solve(arm, tuple(rel), R, qr, seeds=8, iters=40)
            qr = qn if okn else qr
            _guard(ctx, arm)
            yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], p, near, R, 0.0, qr, v=0.004, lim=0.03, cap=10, what="centre_near")}, "centre_near")
        over = near
    if lost():
        ctx.note("egg lost before lowering", round(float(ctx.grip[arm]), 3), "ref", round(ref, 3))
        yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=6, ramp=0.5, what="open_empty")}, "open_empty")
        return "lost"
    _guard(ctx, arm)
    ref = float(ctx.grip[arm])
    zs, odd = [], [0]

    def touched():
        """Contact on the way down: the hand stops going down while still above the release height (a finger on the box's wall or
        the egg's end on a cup's rim), or the egg is pushed along the fingers (the reading moves), or it fell out."""
        r = float(ctx.grip[arm])
        if WATCH and r < 0.5 * ref:
            return "lost"
        if not CONTACT:
            return None
        z = float(arms.fk(arm, ctx.q[arm])[0][2])
        zc = float(arms.fk(arm, ctx.tq[arm])[0][2])  # where it was told to be (joint encoders vs command: a real arm has both)
        zs.append(z)
        # also high up: a hand stopped 9-14 cm above the cup never gets down by itself (V3R e5: waited the full 40 steps)
        if len(zs) >= 3 and z - rel[2] > 0.004 and z - zc > 0.006 and zs[-3] - z < 0.0015:
            return "held up"
        # the reading moves while the hand speeds up (V3R-a: two false alarms 10 cm up): only near the release height
        odd[0] = odd[0] + 1 if abs(r - ref) > 0.05 and z - rel[2] < 0.04 else 0
        return "shifted" if odd[0] >= 2 else None

    why = yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], over, rel, R, 0.0, qr, v=LOWER_V, v_end=0.006, end_len=0.025, lim=0.06, cap=40, what="lower")},
                             "lower", until=touched)
    if why:  # stop pushing: hold where the hand is now and let go there
        ctx.tq[arm] = ctx.q[arm].clone()
    else:
        yield from ctx.steps(2)
    p, _ = arms.fk(arm, ctx.q[arm])
    ctx.note("release at", {"tcp_err_mm": np.round(1000 * (p.numpy().astype(np.float64) - rel), 1).tolist(), "grip": round(float(ctx.grip[arm]), 3), "why": why})
    yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=6, ramp=0.5, what="let_go")}, "let_go")
    yield from ctx.steps(3)
    # back off along the approach (the fingers slide off the egg), then up
    p, _ = arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    a = R.numpy().astype(np.float64)[:, 0]
    if a[2] < -0.7:  # hand pointing down (drop): the open fingers are beside the egg, straight up
        back = p + np.array([0.0, 0.0, 0.02])
    else:
        back = p - 0.05 * np.r_[a[:2] / max(np.linalg.norm(a[:2]), 1e-6), 0.0] + np.array([0.0, 0.0, 0.015])
    _guard(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, back, R, 1.0, 0.016, cap=12, what="back_off")}, "back_off")
    if REPICK:  # did it go down into the cup? (the hand's own wrist camera, looking at the cup from just behind it)
        yield from ctx.steps(2)
        cam_a, rgb_a = ctx.wrist_cam(arm), ctx.rgb(WR[arm]).copy()
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": rgb_a, "cam": cam_a, "view": None, "kind": "cup_check", "arm": arm})
        st, ci = yield from ctx.call(egg_on_cup_job, cam_a, rgb_a, S.wrist_self_mask(ctx, arm), list(prompts), np.array([hx, hy]), hd.plate_z, egg.width, egg.length)
        ctx.mem["cup_state"] = st
        ctx.note("cup check", st, ci)
    _guard(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], back, back + np.array([0.0, 0.0, 0.06]), R, 1.0, 0.022, cap=12, what="rise")}, "rise")
    if why:
        ctx.result[f"release_{why.replace(' ', '_')}"] = ctx.result.get(f"release_{why.replace(' ', '_')}", 0) + 1
    return True


def cup_order(hd: Holder, arm):
    """Cups farthest from the robot's side of the lid first (the hand then never passes over a standing egg), the far side from the
    placing arm first."""
    side = -1.0 if arm == 0 else 1.0
    def key(h):
        r = np.asarray(h[:2]) - hd.centre
        return (-round(float(r @ hd.v) / 0.02), side * float(r @ np.array([1.0, 0.0])))
    return sorted(range(len(hd.holes)), key=lambda k: key(hd.holes[k]))


# ---------------------------------------------------------------------------------------------------- lid


def _finger_clear(tip, a, hd, margin=0.006):
    """Whether a finger (from its tip back along the approach a, 8.5 cm, ~1.2 cm thick) stays clear of the open lid's slab."""
    n = np.cross(a, np.r_[hd.u, 0.0])
    n /= max(np.linalg.norm(n), 1e-9)
    for lam in np.linspace(0.0, 0.085, 12):
        for off in (-0.007, 0.0, 0.007):
            P = tip - lam * a + off * n
            s = float((P[:2] - hd.centre) @ hd.v)
            t = float((P[:2] - hd.centre) @ hd.u)
            if abs(t) < hd.lid_half + margin and hd.lid_front - margin < s < hd.lid_back + margin and P[2] < hd.lid_top + margin:
                return False
    return True


def lid_push_plan(arms, arm, q_now, hd: Holder):
    """Fingertips (open) just behind the open lid's back face and below its top, the hand reaching over the lid (leaned towards it),
    then pushed forward past the hinge (the lid's front face). -> dict(q_pre, pre, start, end, R, ...) or None. Pure (CPU pool)."""
    c, v, u = hd.centre, hd.v, hd.u
    best = None
    for th_deg in (35.0, 45.0, 30.0, 55.0, 25.0, 65.0, 20.0, 75.0):
        th = math.radians(th_deg)
        a = np.r_[math.sin(th) * v, -math.cos(th)]  # approach: down and towards the back
        for back in (0.02, 0.028, 0.038, 0.05):
            for below in (0.03, 0.045, 0.02, 0.06, 0.075):
                z_tip = hd.lid_top - below
                if z_tip < hd.plate_z + 0.04:
                    continue
                tip = np.r_[c + (hd.lid_back + back) * v, z_tip]
                if not _finger_clear(tip, a, hd):
                    continue
                for sgn in (1.0, -1.0):
                    yv = sgn * np.r_[u, 0.0]
                    R = torch.tensor(np.stack((a, yv, np.cross(a, yv)), 1), dtype=torch.float32)
                    start = tip - TIP * a
                    pre = start + np.array([0.0, 0.0, 0.05])
                    ends = [np.r_[c + (hd.lid_front - d) * v, z_tip - 0.015] - TIP * a for d in (0.03, 0.0, -0.02)]
                    sol = arms.solve_many(arm, [(pre, R), (start, R)] + [(e, R) for e in ends], q_now[arm])
                    if not (sol[0][1] and sol[1][1]) or float((sol[0][0] - sol[1][0]).abs().max()) > 0.9:
                        continue
                    ke = next((k for k in range(len(ends)) if sol[2 + k][1] and float((sol[1][0] - sol[2 + k][0]).abs().max()) < 0.9), None)
                    if ke is None:
                        continue
                    cost = float((sol[0][0] - q_now[arm]).abs().max()) + 0.01 * abs(th_deg - 40) + 2.0 * (back - 0.02) + 1.0 * abs(below - 0.03) + 0.1 * ke
                    if best is None or cost < best[0]:
                        best = (cost, dict(q_pre=sol[0][0], pre=pre, start=start, end=ends[ke], R=R, th=th_deg, back=back, below=below, end_k=ke))
        if best is not None and th_deg >= 45.0:
            break
    return None if best is None else best[1]


def push_lid(ctx, arm, hd: Holder, plan):
    """Hover over the lid's back, go down behind it, push it forward past the hinge, back off. plan: lid_push_plan(...)."""
    arms = ctx.arms
    if plan is None:
        ctx.note("lid: no plan")
        return False
    ctx.note("lid plan", {"th": plan["th"], "back": plan["back"], "below": plan["below"], "start": np.round(plan["start"], 3).tolist()})
    R = plan["R"]
    if float((ctx.q[arm] - plan["q_pre"]).abs().max()) > 0.02:
        yield from ctx.run({arm: safe_joint_move(arms, arm, ctx.q[arm], plan["q_pre"], 1.0, via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.015, cap=60, what="to_lid")}, "to_lid")
    _guard(ctx, arm)
    yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], plan["pre"], plan["start"], R, 1.0, plan["q_pre"], v=0.012, lim=0.06, cap=20, what="behind_lid")}, "behind_lid")
    _guard(ctx, arm)
    yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], plan["start"], plan["end"], R, 1.0, plan["q_pre"], v=0.008, lim=0.06, cap=40, what="push_lid")}, "push_lid")
    p, _ = arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    _guard(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.06]) - 0.03 * np.r_[hd.v, 0.0], R, 1.0, 0.014, cap=15, what="clear_lid")}, "clear_lid")
    return True


def lid_open_px(ctx, prompts, ref_top_v):
    """A cheap check after the push: is something of the holder still standing high in the head image (the open lid)? Compares the
    top row of the holder's head mask with the one at the start (where the lid stood open). -> (still_open, info)."""
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    cands = yield from ctx.call(S._head_job, ctx.head, rgb, prompts, False, rm, dict(threshold=0.1, min_area=200, max_area=40000, weights=None))
    if not cands:
        return None, {}
    m = cands[0][1]
    top = int(np.nonzero(m.any(1))[0].min())
    return top <= ref_top_v + 6, {"top_v": top, "ref": ref_top_v}
