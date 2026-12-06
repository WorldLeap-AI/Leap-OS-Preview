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
from ..motion import Chain, Grip, Hold, JointMove, Line, line_or_move, safe_joint_move, slerp_R

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
TIP = calib.TIP


def _f(name, default):
    return float(os.environ.get(name, default))


# development knobs (the frozen version uses the defaults)
HANG_OFF = _f("RDSK_EGG_HANG_OFF", 0.0)  # grasp this far from the egg's middle along its long axis (0: across the middle)
GRASP_DZ = _f("RDSK_EGG_GRASP_DZ", 0.0)  # TCP above the egg's centre at the grasp (0: the finger pads, not the tips, meet its equator)
TIP_CLEAR = _f("RDSK_EGG_TIP_CLEAR", 0.010)  # the fingers' lowest point at least this far above the plate when the hand opens
# [src:rl] the hand keeps this far above the measured plate over the box (the cups are recessed below the box's rim). A placement
#   clearance, not a measured size. Set from exploration (fix_o3, 2026-11-18): code copy w6 with RDSK_EGG_EXPLORE=r1, one value per
#   episode uniform in 0-16 mm, dev seed 123 layouts 10-49 (29 valid episodes); eggs in per episode by thirds 3.58 / 3.38 / 3.33
#   (+- 0.15-0.18), held-up releases 1 / 0 / 2 of 44 / 28 / 31: flat within noise, so the range's middle (the rule written before:
#   REPORTS 2026-11-18 09:26). Read through rim_of(hd): an exploration batch puts its value in hd.info["rim"].
RIM = 0.008
# [src:rl] the fingers of a grasp in the basket keep this far inside its measured rim (its floor and lower wall cannot be seen: a
#   clearance). Set from the same exploration batches as RIM (one value per episode uniform in 5-45 mm): eggs in per episode by thirds
#   3.33 / 3.62 / 3.42 (+- 0.15-0.18): flat within noise, so the range's middle (V4R had it as a fixed 'floor = rim radius - 2.5 cm').
WALL_IN = 0.025


def rim_of(hd):
    return float(hd.info.get("rim", RIM))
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
PLACE = os.environ.get("RDSK_EGG_PLACE", "tdrop")  # tdrop (V4R): as in the human demonstrations the hand keeps pointing down, is tilted about
#   its closing axis on the way (the egg, held across its width, leans with it) and opens above the cup: the egg goes in one end first;
#   level: turn the hand near level, the egg stands upright, set it into the cup (V1R-V3R); drop: hand down, untilted, over the cup's centre
#   (V3R trial: the lying egg lodged across the cup)
OVER_H = _f("RDSK_EGG_OVER_H", 0.04)  # tdrop: the carry ends this far above the release pose ...
OVER_BACK = _f("RDSK_EGG_OVER_BACK", 0.045)  # ... and this far before it (on the wrist's side): the last stretch comes down towards the lid from
#   in front of the cup (a hand arriving along the lid, still turning, clipped the lid's rim with a finger or the egg)
# (p_fill 2026-12-01) where a held egg's centre is in the hand is no longer a fixed E_APP / E_THIRD here: it is the per-egg decision
# act["e_app"], act["e_third"] of _fill_egg_holder_rl (set from the task's outcome)
READ_GAIN = 0.0543  # m of the +y finger's travel per unit of gripper reading (robot model: its joint = 0.0543 reading + 0.0007)
LID_UNION = bool(int(os.environ.get("RDSK_EGG_LID_UNION", "1")))  # when the side look's best mask shows no lid: the lid's hull from every mask
#   of that look that lies on the holder (the segmenter often returns the lid and the box as two masks; with only the best one the lid was
#   carved away in half the episodes), its direction snapped to the cups' rows, its front face and top from the box (a lid is hinged at
#   the box's edge and as long as the box is deep)
RETREAT = _f("RDSK_EGG_RETREAT", 0.06)  # tdrop: after letting go the open hand backs off this far from the lid ...
LEAVE_UP = _f("RDSK_EGG_LEAVE_UP", 0.07)  # ... and this far up, turning back to point down,
LEAVE_LIM = _f("RDSK_EGG_LEAVE_LIM", 0.2)  # at most this many rad per step per joint (an empty hand)
OBST_MARGIN = _f("RDSK_EGG_OBST_MARGIN", 0.0)  # joint-space moves keep the hand model this far from the lid's points
FLIP_COST = _f("RDSK_EGG_FLIP_COST", 0.4)  # tdrop: the release pose whose third axis points up (the pads then sit on the upper half of an egg
#   held a little off its middle) is charged this much (rad of joint travel)
REFIX_LEAD = _f("RDSK_EGG_REFIX_LEAD", 0.0027)  # after a shut that left the egg off the middle: the hand is moved so that the egg is this far
#   on the +y finger's side of the middle before it shuts again
DROP_H = _f("RDSK_EGG_DROP_H", 0.015)  # drop: the egg's bottom this far above the plate when the hand opens
MOVE_V = _f("RDSK_EGG_MOVE_V", 0.16)  # rad per step, empty-hand joint moves
OBSERVE = bool(int(os.environ.get("RDSK_EGG_OBSERVE", "0")))  # the free hand's wrist camera watches the held egg over the cup (often hidden by the hand)
IN_HAND = bool(int(os.environ.get("RDSK_EGG_IN_HAND", "1")))  # the placing hand's own wrist camera measures the egg in the fingers
HELD_RETRY = 2  # [src:hand-set] (p_fill) a descent held up above its release height is taken back and tried with another pose this often
# (p_fill) a carry whose arm has stopped short of its last waypoint (moved < STALL_DQ rad in 3 steps, within STALL_NEAR rad of it) ends
# there instead of waiting out its 150-step cap (V5R: 3-6 % of carries waited ~120 steps that way)
STALL_DQ = 0.002  # [src:hand-set]
STALL_NEAR = 0.06  # [src:hand-set]
# (p_fill) a failed close is remembered: the next grasps on an egg within FAIL_NEAR of it cost FAIL_EGG_COST more per failure, and closing
# lines within 10 deg of a failed one FAIL_ANG_COST more (h1c: the same egg was taken the same way 4-8 times in a row, failing each time)
FAIL_NEAR = 0.02  # [src:hand-set]
FAIL_EGG_COST = 0.05  # [src:hand-set] grasp costs run ~0.04-0.2
FAIL_ANG_COST = 0.1  # [src:hand-set]
# (p_fill) after each release the placing hand's own wrist camera (pointing down from where it rose to) looks at the cup just filled:
# "note" only writes down what it sees (to be checked against outcomes before it may trigger anything)
CUP_CHECK = os.environ.get("RDSK_EGG_CUP_CHECK", "note")
LID_EARLY = bool(int(os.environ.get("RDSK_EGG_LID_EARLY", "1")))  # (p_fill) the lid hand gets behind the lid as the last egg is let go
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
    # the eggs' height: triangulated in this look, else the one measured in an earlier look (z_default); never assumed
    z_med = float(np.median(zs)) if zs else z_default
    if z_med is None:
        info["no_height"] = True
        return [], None, info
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
    # the basket's rim: its outline from above, on a plane just above the eggs' tops (the eggs lie below the rim); no egg seen: no rim
    # [src:hand-set] 0.01: the plane 1 cm above the measured tops of the eggs
    z_rim = (z_med + 0.5 * float(np.median([e.width for e in eggs])) + 0.01) if eggs else None
    if bc and z_rim is not None:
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
                c_b = np.array([cx, cy])
                # (centre, measured rim radius, the radius the fingers keep inside: the script sets it from the rim, see WALL_IN)
                basket = (c_b, float(r), float(r))
    info.update(eggs=[(round(e.xy[0], 4), round(e.xy[1], 4), round(e.z - TZ, 4), round(math.degrees(e.yaw)), round(e.length, 4), round(e.width, 4), round(e.tri, 4))
                      for e in eggs], basket=None if basket is None else (np.round(basket[0], 4).tolist(), round(basket[1], 4), round(basket[2], 4)), z_med=round(z_med - TZ, 4))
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
    side_all = None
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
        if LID_UNION and side is not None and k == len(looks):  # the side look: all the holder's parts together, for the lid's hull
            parts = [c[1] for c in cands if c[0] >= 0.15 and c[1].sum() >= 2000 and (c[1] & region).sum() >= 0.85 * c[1].sum()]
            ma = fill_holes(np.any(parts + [m], 0))
            info[f"look{k}"]["area_all"] = int(ma.sum())
            side_all = View(cam, ma, self_mask, dilate=2, name="side_all", unknown_near=0.07,
                            truncated=bool(ma[0].any() or ma[-1].any() or ma[:, 0].any() or ma[:, -1].any()))
    if len(views) < 2:
        return None, info
    hull = carve(views, res=0.003, zmax=0.25)
    pts = hull.points
    # the open lid from the head and the side look only: a top look's holder mask sometimes leaves the upright lid out and would carve it
    side_view = views[-1] if side is not None and len(wmasks) == len(looks) + 1 and wmasks[-1] is not None else None
    if side_all is not None:
        side_view = side_all
    pts_lid = carve([views[0], side_view], res=0.003, zmax=0.25).points if side_view is not None else pts
    if len(pts) < 50:
        return None, info
    # cups: warp each top look onto a plane over the holder, find circles, then triangulate the ones both looks show
    xy_c = np.median(pts[:, :2], 0)
    if not egg_w:  # the cups are sized by the measured egg: without it they are not looked for (the script measures the eggs first)
        info["egg_w"] = None
        return None, info
    # [src:common-sense] a cup made for an egg is a little wider than the egg: radius between the measured half width + 0.5 mm and + 1 cm
    r_lo = 0.5 * egg_w + 0.0005
    r_hi = 0.5 * egg_w + 0.010
    span = 0.24  # [src:hand-set] side of the warped square around the holder's hull centre (m)
    res = 0.0005  # [src:hand-set] warped image resolution (m per pixel)
    head_in = cv2.dilate(head_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

    def on_holder(P):
        """The cup's centre falls on the holder in the head image (not on an egg or the basket next to it)."""
        uu, vv, dd = head.project(np.asarray(P, dtype=np.float64)[None])
        iu, iv = int(uu[0]), int(vv[0])
        return dd[0] > 0 and 0 <= iv < head_in.shape[0] and 0 <= iu < head_in.shape[1] and bool(head_in[iv, iu])

    def stereo_cups(z0):
        """Find the cups in both top looks on the plane z0 and triangulate the ones both show. -> (per-look circles, holes)."""
        per = []
        for k, (cam, rgb, self_mask) in enumerate(looks):
            cups, ci = find_cups(cam, rgb, xy_c, z0, span, r_lo, r_hi, inside=None, res=res)
            per.append((cups, ci))
        holes = []
        if len(per) == 2 and per[0][0] and per[1][0]:
            used = set()
            for a in per[0][0]:
                best = None
                for j, b in enumerate(per[1][0]):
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
        return [c for c, _ in per], holes, [ci for _, ci in per]

    # [src:measured] the plate's height is not known before the stereo: the two top looks are warped onto a sweep of planes from the
    #   table up; on each, the cups seen in both looks are paired and triangulated. A real cup shows a strong, even rim step in both
    #   looks and pairs up only on planes near its height; the plane whose n_cups best pairs have the highest summed rim support is
    #   kept, then the search is done once more on the plane at the height those cups triangulate to (the plate's height is measured).
    #   [src:hand-set] sweep: table + 0 ... 12 cm in 1.5 cm steps (a cup pairs up within 12 mm when the plane is off by < ~3 cm)
    def support(holes_z):
        return sum(sorted((h[2] for h in holes_z), reverse=True)[:n_cups])

    best = None
    for dz in np.arange(0.0, 0.1201, 0.015):
        per_z, holes_z, ci_z = stereo_cups(TZ + float(dz))
        key = support(holes_z)
        if best is None or key > best[0]:
            best = (key, TZ + float(dz), per_z, holes_z, ci_z)
    _, z0, per, holes, ci_z = best
    if holes:
        top = sorted(holes, key=lambda h: -h[2])[:n_cups]
        z1 = float(np.median([h[0][2] for h in top]))
        if abs(z1 - z0) > 0.003:  # [src:hand-set] 3 mm
            per_1, holes_1, ci_1 = stereo_cups(z1)
            if support(holes_1) >= 0.9 * best[0]:  # [src:hand-set] keep the refined plane unless it loses the cups
                z0, per, holes, ci_z = z1, per_1, holes_1, ci_1
    for k, ci in enumerate(ci_z):
        info[f"cups{k}"] = ci
    info["z_sweep"] = round(z0 - TZ, 4)
    single = False
    if not holes:  # no cup seen in both looks: the plate's height is not measured -> no holder (the script looks again)
        info["holes"] = 0
        return None, info
    plate = float(np.median([h[0][2] for h in holes]))

    def lid_of(centre, plate, P=None, rows=None, cups=None):
        """The open lid from the hull voxels well above the plate (the side look leaves a wedge up to ~5 cm above the box on its side).
        P: the hull to use (default: head + the side look's best mask). rows: unit xy directions of the cups' rows; the lid's
        direction is then the row direction nearest to it (None if none is within 25 deg). cups: (centres, radius) of the measured cups
        (the lid stands beyond them).
        -> (v: unit xy from the cups towards the lid, (back, front, top z, half width), n voxels); v None if nothing stands up."""
        P = pts_lid if P is None else P
        tall = P[P[:, 2] > plate + (0.06 if side_view is not None else 0.035)]
        if len(tall) < 20:
            return None, None, 0
        high = tall[tall[:, 2] > plate + 0.08]  # well above anything the side look leaves over the box
        if len(high) < 20:
            high = tall
        d = np.median(high[:, :2], 0) - centre
        v = d / max(np.linalg.norm(d), 1e-6)
        if rows:
            r_best = max(rows, key=lambda r_: float(r_ @ v))
            if float(r_best @ v) < math.cos(math.radians(25.0)):
                return None, None, len(tall)
            v = r_best
        s_ = (high[:, :2] - centre) @ v
        t = (high[:, :2] - centre) @ np.array([-v[1], v[0]])
        back = float(np.percentile(s_, 98))
        # [src:measured] the lid's faces from the hull: back = 98th, front = 10th percentile along v; the front is kept beyond the
        #   measured cups (the open lid stands behind them). No thickness is assumed: a front not in front of the back is no lid.
        front = float(np.percentile(s_, 10))
        if cups is not None:
            front = max(front, max(float((np.asarray(c_[:2]) - centre) @ v) for c_ in cups[0]) + float(cups[1]))
        if front >= back - 0.002:  # [src:hand-set] 2 mm: faces closer than one hull voxel are not a slab
            return None, None, len(tall)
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
    rows = None
    if LID_UNION and len(pick) >= 3:  # the directions of the cups' rows (neighbouring cups), both ways
        P2 = [h[0][:2] for h in pick]
        dd = [(float(np.linalg.norm(b - a)), b - a) for a in P2 for b in P2 if a is not b]
        dmin = min(d_ for d_, _ in dd)
        rows = [e / d_ for d_, e in dd if d_ < 1.25 * dmin]
    cups_m = ([h[0] for h in pick], cup_r)
    v, lid, n_tall = lid_of(centre, plate, None, rows, cups_m)
    if v is None and side_all is not None:  # the side look's best mask left the lid out: all of its masks on the holder
        v, lid, n_tall = lid_of(centre, plate, carve([views[0], side_all], res=0.003, zmax=0.25).points, rows, cups_m)
        info["lid_from"] = "all side masks"
    info.update(holes=len(pick), single=single, stereo=sum(h[3] >= 0 for h in pick), plate=round(plate - TZ, 4), cup_r=round(cup_r, 4), n_tall=n_tall,
                cups=[np.round(h[0], 4).tolist() + [round(h[2], 1), round(h[3], 4)] for h in pick])
    seen_lid = v is not None
    if not seen_lid:  # no upright part seen: the frame is only used for ordering and clearance, the lid is not pushed
        info["lid"] = "not seen"
        v, lid = np.array([1.0, 0.0]), (0.0, 0.0, plate, 0.0)
    u = np.array([-v[1], v[0]])
    # the box (for the hand's clearance): the hull below the plate, extents along u and v ([src:hand-set] 4 mm: one voxel and a bit
    #   below the plate)
    low = pts[pts[:, 2] < plate - 0.004]
    if len(low) <= 30:  # [src:measured] too little hull below the plate: the hull up to the plate
        low = pts[pts[:, 2] < plate + 0.002]
    box_from = "hull"
    if len(low) > 30:
        bs, bt = (low[:, :2] - centre) @ v, (low[:, :2] - centre) @ u
        box = (float(np.percentile(bs, 2)), float(np.percentile(bs, 98)), float(np.percentile(np.abs(bt), 97)))
    else:  # [src:measured] no hull there at all: the box covers at least its measured cups
        cs_, ct_ = [float((h[0][:2] - centre) @ v) for h in pick], [abs(float((h[0][:2] - centre) @ u)) for h in pick]
        box, box_from = (min(cs_) - cup_r, max(cs_) + cup_r, max(ct_) + cup_r), "cups"
    info["box_from"] = box_from
    info["lid_raw"] = None if not seen_lid else [round(lid[0], 4), round(lid[1], 4), round(lid[2] - TZ, 4), round(lid[3], 4)]
    edge = -box[0]  # the box's edge on the lid's side, mirrored from its far edge: [src:common-sense] an egg box lies evenly about its cups
    s_cups = max(float((h[0][:2] - centre) @ v) for h in pick) + cup_r
    if LID_UNION and seen_lid and box_from == "hull" and s_cups < edge < lid[0]:
        # [src:common-sense] a lid is hinged at its box's edge and, standing open, is as tall as the box is deep: front = the measured
        #   edge ([src:hand-set] 3 mm inside it), top no higher than the plate + the measured depth (2 x edge) ([src:hand-set] + 1 cm);
        #   the back stays the measured one (the earlier version also kept it >= edge + 2 cm, a thickness prior: gone)
        lid = (lid[0], edge - 0.003, min(lid[2], plate + 2.0 * edge + 0.01), lid[3])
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


def egg_across_job(cam, rgb, self_mask, prompts, hole, plate_z, egg_w, egg_l):
    """(p_fill) After a release, seen from above by the placing hand's wrist camera: an egg down in its cup shows its top, at most about
    its width across; one left lying across the cup shows its whole length. The egg mask nearest the cup, projected on the plane half an
    egg width above the plate. -> ('in' | 'across' | 'none', info)."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.15, 30)
    z = plate_z + 0.5 * egg_w  # [src:measured] mid-height of an egg lying on the cups
    best = None
    for t in prompts:
        sc, ms = res[t]
        for sc_, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            if m.sum() < 60:  # [src:hand-set] pixels
                continue
            P = plane_pts(cam, m, z)
            if len(P) < 30:
                continue
            d = float(np.linalg.norm(P.mean(0)[:2] - np.asarray(hole[:2], dtype=np.float64)))
            if d < 0.04 and (best is None or d < best[0]):  # [src:hand-set] 4 cm: about a cup's pitch
                best = (d, P, float(sc_))
    if best is None:
        return "none", {}
    _, _, major, minor = ellipse_of(best[1][:, :2])
    state = "across" if major > 0.5 * (egg_w + egg_l) else "in"  # [src:measured] between the measured egg width and length
    return state, {"major_mm": round(1000 * major, 1), "minor_mm": round(1000 * minor, 1), "d_mm": round(1000 * best[0], 1), "sam": round(best[2], 2)}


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
    lp = lid_points(ctx.mem.get("holder")) if PLACE == "tdrop" else None
    kw = {} if lp is None else {"obstacles": lp, "obstacle_margin": OBST_MARGIN}
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], 1.0, via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.015, cap=45, what=f"look_{kind}", **kw)}, f"look_{kind}")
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
    nearest other egg's outline and to the basket's wall (basket = (centre, rim radius, wall radius at the eggs' height), measured in
    eggs_job)."""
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
                    worst = min(worst, basket[2] - float(np.linalg.norm(p - basket[0])))
    return worst


def egg_grasps(egg, others, basket, margin=0.008, dz=None, radial_w=0.03, roll_k=0.0):
    """Grasp candidates on one egg: closing axis across the egg (within 30 deg), HANG_OFF along it either way; cost from the room.
    dz: TCP above the egg's centre (higher for an egg lying on something the fingertips must not touch). radial_w: the cost of a closing
    line pointing at the basket's wall, per unit of `radial` ([src:rl] the per-egg decision act["radial_w"] of _fill_egg_holder_rl).
    roll_k: such a closing line is rolled by roll_k * radial (rad) about the hand's third axis, the finger on the wall's side up
    ([src:rl] act["roll_k"])."""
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
            radial, roll = 0.0, 0.0
            if basket is not None and np.linalg.norm(egg.xy - basket[0]) > 0.02:  # a bowl's floor rises towards its wall
                rd = (egg.xy - basket[0]) / np.linalg.norm(egg.xy - basket[0])
                aw = float(wrap(ang))  # the planner rolls about the heading as stored in the Grasp (wrapped)
                c_out = math.cos(aw) * rd[0] + math.sin(aw) * rd[1]  # > 0: the closing axis' + end is the wall's side
                radial = abs(c_out) * min(1.0, np.linalg.norm(egg.xy - basket[0]) / (0.6 * basket[1]))
                roll = -math.copysign(roll_k * radial, c_out)  # Grasp.roll > 0 dips the + end: the wall's side goes up
            g = G.Grasp(pos, float(wrap(ang)), float(half), float(egg.width), float(0.2 - 8.0 * min(r, 0.02) + 0.0004 * abs(d) + radial_w * radial), float(zc - TIP - TZ), False, "egg",
                        tuple(math.radians(t) for t in (0.0, 12.0, -12.0, 24.0, -24.0)), roll=float(roll))
            g.info.update(room=round(r, 4), off=round(sgn * HANG_OFF, 4), radial=round(radial, 2), roll_deg=round(math.degrees(roll), 1))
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
    y_off: float = 0.0  # the egg's centre from the hand's mid-plane along the closing axis (from the reading: where the +y finger stopped)
    kind: str = "even"
    along: float = 0.0  # the grasp point's shift along the hand's third axis that was applied
    flip: int | None = None  # the half-turn variant of the release pose the grasp point was chosen for


def pick_egg(ctx, arm, egg, cands, other_mask=None, tries=3, lift=0.12, prompts=None, act=None, u_rel=None, rel_pre=None, fresh=True):
    """Grasp the egg (hand down, across it) with a centring two-stage close, lift. -> EggHeld or None.
    act (see _fill_egg_holder_rl): lead = the grasp point's shift towards the hand's -y side, so that the +y finger (the one the reading
    reports) meets the egg first; carry_one / carry_narrow: a hold with the egg off the middle is kept instead of let go; slow = how
    far from the egg's middle, towards the end that will be the lower one over the cup, the pads hold it (an egg held on its upper
    half slides out of the tilted fingers). u_rel (unit xyz): the closing axis the hand will have over the cup; of the hand's two
    half-turn variants the one within a quarter turn of it is taken (the carry then needs no long wrist turn).
    rel_pre = (holder, cup, standing eggs): the release pose is planned from the lift pose beforehand, to know which way the hand's third
    axis will point over the cup (the hand's two half-turn variants are not equally reachable).
    fresh: the egg's estimate comes from a look just taken (False: from an earlier look; if the pre-grasp view then cannot confirm
    it, the pick is given up as "stale" and the caller looks again)."""
    arms = ctx.arms
    used = []
    act = act or {}
    expect = reading_for(egg.width)
    if PLACE == "tdrop":
        tries = 1  # after a failed shut the eggs have moved: the caller looks at the basket again instead of trying on an old estimate
    for k in range(tries):
        plan = None
        if u_rel is not None:
            ur = np.asarray(u_rel, dtype=np.float64)
            plan = yield from ctx.call(G.plan_pick, arms, cands, ctx.q.clone(), (arm,), tuple(used), lift=lift, cam=ctx.head, other_mask=other_mask, pre_d=0.07,
                                       n_cands=10, tilt_cost=0.002, accept=lambda g_, R_: float(R_[:, 1] @ ur) >= 0.0, pool="cpu")
        if plan is None:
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
        hd_now = ctx.mem.get("holder") if PLACE == "tdrop" else None
        lp = lid_points(hd_now)
        kw = {} if lp is None else {"obstacles": lp, "obstacle_margin": OBST_MARGIN}
        m_pre = None
        if hd_now is not None:
            p_now, R_now = arms.fk(arm, ctx.q[arm])
            p_now = p_now.numpy().astype(np.float64)
            if float(np.linalg.norm(p_now[:2] - hd_now.centre)) < 0.2 and float(R_now[2, 0]) < -0.97:
                # the hand has just left the holder (pointing down, in front of the lid): straight to above the pre-grasp (over the
                # basket's rim), then down to it
                hi = np.asarray(plan.pre, dtype=np.float64) + np.array([0.0, 0.0, 0.045])
                m1 = Line(arms, arm, ctx.q[arm], p_now, hi, R_now, oc, 0.035, R1=plan.R, lim=0.16, cap=45, what="to_pre")
                if m1.ok:
                    m2 = Line(arms, arm, m1.goal_q, hi, plan.pre, plan.R, oc, 0.025, lim=0.16, cap=12, what="to_pre")
                    if m2.ok and float((m2.goal_q - plan.q_pre).abs().max()) < 0.25:
                        m_pre = Chain([m1, m2], what="to_pre")
        if m_pre is None:
            m_pre = safe_joint_move(arms, arm, ctx.q[arm], plan.q_pre, oc, via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.02, cap=60, what="to_pre", **kw)
        yield from ctx.run({arm: m_pre}, "to_pre")
        _guard(ctx, arm)
        pos, q_down, pre = plan.pos, plan.q, plan.pre
        if PRECENTRE and prompts:
            yield from ctx.steps(1)
            cam_w, rgb_w = ctx.wrist_cam(arm), ctx.rgb(WR[arm]).copy()
            if ctx.shell.hook:  # development records only
                ctx.shell.hook("look", ctx, {"rgb": rgb_w, "cam": cam_w, "view": None, "kind": "precentre", "arm": arm})
            xy, cinfo = yield from ctx.call(egg_centre_job, cam_w, rgb_w, S.wrist_self_mask(ctx, arm), list(prompts), egg.xy, egg.z)
            ctx.note("egg pick: precentre", cinfo)
            if PLACE == "tdrop" and not fresh and (xy is None or float(np.linalg.norm(xy - egg.xy)) >= 0.015):
                # the egg is not where the last look had it (pushed since): no blind grasp, the caller looks again
                ctx.note("egg pick:", "stale", round(float(ctx.grip[arm]), 3))
                ctx.mem["pick_why"] = "stale"
                return None
            if xy is not None:
                d = np.r_[xy - egg.xy, 0.0]
                if 0.0015 < np.linalg.norm(d) < 0.015:
                    qn, okn = arms.solve(arm, tuple(np.asarray(plan.pos) + d), plan.R, plan.q, seeds=6, iters=40)
                    if okn:
                        pos, q_down = np.asarray(plan.pos) + d, qn
                        p_now, _ = arms.fk(arm, ctx.q[arm])
                        pre = p_now.numpy().astype(np.float64) + d
        lead, along, flip = float(act.get("lead", 0.0)), 0.0, None
        if rel_pre is not None and PLACE == "tdrop" and "slow" in act:
            hd_, hole_, standing_ = rel_pre
            q_l = ctx.q.clone()
            q_l[arm] = plan.q_lift
            e_app, e_third = float(act["e_app"]), float(act["e_third"])  # [src:rl] the held egg's centre in the hand (see _fill_egg_holder_rl)
            ch_, _n = yield from ctx.call(plan_tdrop, arms, arm, q_l, hd_, hole_, egg.width, egg.length, tuple(standing_), act["tilt"], act["h"], act["dt"], act["dl"],
                                          (e_app, 0.0, e_third), lean_dir(hd_, arm, hole_), pool="cpu")
            if ch_ is not None:
                flip = int(ch_[5]["flip"])
                # the egg's centre along the hand's third axis: -slow when that axis points down over the cup, +slow when it points up
                along = (e_third + float(act["slow"])) if flip == 0 else (e_third - float(act["slow"]))
            ctx.note("egg pick: release pre-plan", {"flip": flip, "along_mm": round(1000 * along, 1)})
        if lead or along:
            Rp = plan.R.numpy().astype(np.float64)
            sh = -lead * Rp[:, 1] + along * Rp[:, 2] * np.array([1.0, 1.0, 0.0])
            qn, okn = arms.solve(arm, tuple(np.asarray(pos) + sh), plan.R, q_down, seeds=6, iters=40)
            if okn:
                pos, pre, q_down = np.asarray(pos) + sh, np.asarray(pre) + sh, qn
        yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], pre, pos, plan.R, oc, q_down, v=0.014, lim=0.08, v_end=0.006, end_len=0.02,
                                              settle_tol=0.01, cap=30, what="down")}, "down")
        pd, _ = arms.fk(arm, ctx.q[arm])
        short = float(pd[2]) - float(pos[2])
        if short > 0.003:
            ctx.note("egg pick: stopped short of the grasp by", round(1000 * short, 1), "mm")
        why, kind = None, "even"
        refix_left = 1 if act.get("refix") else 0
        rc = 0
        while True:
            # first to just wider than the egg (finger faces 4 mm apart from it: the position-held fingers push it to the middle and
            # square it up), then shut. The command is in the reading's scale (finger faces), not the fingertip scale of the approach.
            yield from ctx.run({arm: Grip(None, reading_for(egg.width + 0.004), min_t=3, cap=10, ramp=0.06, what="centre")}, "centre")
            yield from ctx.run({arm: Grip(None, 0.0, min_t=4, cap=14, ramp=0.08, what="close")}, "close")
            yield from ctx.run({arm: Hold(None, 0.0, n=2, what="squeeze")}, "squeeze")
            r = float(ctx.grip[arm])
            if r < 0.4 * expect:
                why = "missed"
                break
            if expect - 0.06 <= r <= expect + ACCEPT:
                break
            if refix_left and abs(r - expect) <= 0.16:
                # the reading says where the egg now sits between the fingers (the +y finger rests on it): open a little, move the hand
                # so that the egg is REFIX_LEAD on the +y finger's side of the middle, shut again
                refix_left -= 1
                y_off = READ_GAIN * (r - expect)
                ctx.note("egg pick: refix", round(r, 3), "expect", round(expect, 3), "y_off_mm", round(1000 * y_off, 1))
                wide = min(1.0, reading_for(egg.width + 0.018))
                yield from ctx.run({arm: Grip(None, wide, min_t=2, cap=8, ramp=0.12, what="reopen")}, "reopen")
                p_now, _ = arms.fk(arm, ctx.q[arm])
                p_now = p_now.numpy().astype(np.float64)
                yv = plan.R.numpy().astype(np.float64)[:, 1]
                _guard(ctx, arm)
                yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p_now, p_now + (y_off - REFIX_LEAD) * yv, plan.R, wide, 0.004, cap=8, what="shift")}, "shift")
                kind = "refix"
                continue
            if r < expect - 0.06:  # the +y finger went in further than the egg's width allows: the egg sits towards the -y finger
                if act.get("carry_narrow") and PLACE == "tdrop":
                    kind = "narrow"
                else:
                    why = "narrow"
                break
            if act.get("carry_one") and PLACE == "tdrop" and r <= expect + 0.14:  # the egg sits towards the +y finger: carried as it is
                kind = "one"
                break
            ctx.note("egg pick: off centre", round(r, 3), "expect", round(expect, 3))
            if ctx.shell.hook:  # development records only: the wrist view of a grasp gone diagonal
                ctx.shell.hook("look", ctx, {"rgb": ctx.rgb(WR[arm]).copy(), "cam": ctx.wrist_cam(arm), "view": None, "kind": f"diag{rc}", "arm": arm})
            if rc == RECLOSE:  # held along a diagonal: it slips out on the way (old expert: 90% of such carries)
                why = "diagonal"
                break
            rc += 1
        if why is None:
            ref = float(ctx.grip[arm])

            def slipped():
                return "slipped" if float(ctx.grip[arm]) < 0.4 * expect else None

            _guard(ctx, arm)
            if PLACE == "tdrop":  # straight up from where the hand is (the grasp point was shifted since the plan), eased
                p_now, _ = arms.fk(arm, ctx.q[arm])
                p_now = p_now.numpy().astype(np.float64)
                up = p_now + np.array([0.0, 0.0, float(plan.lift[2] - plan.pos[2])])
                m_lift = line_or_move(arms, arm, ctx.q[arm], p_now, up, plan.R, 0.0, plan.q_lift, v=float(act.get("lv", LIFT_V)), lim=0.08, cap=50, eased=True, what="lift")
            else:
                m_lift = line_or_move(arms, arm, ctx.q[arm], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=LIFT_V, lim=0.05, cap=40, what="lift")
            why = yield from ctx.run({arm: m_lift}, "lift", until=slipped)
            if not why:
                r = float(ctx.grip[arm])
                y_off = READ_GAIN * (r - expect) if kind != "even" else 0.0
                ctx.note("egg held", round(r, 3), "expect", round(expect, 3), "ref", round(ref, 3), kind, round(1000 * y_off, 1), round(1000 * along, 1))
                return EggHeld(arm, egg, plan, r, float(g.info.get("off", 0.0)), float(y_off), kind, float(along), flip)
        ctx.note("egg pick:", why, round(float(ctx.grip[arm]), 3))
        ctx.mem["last_fail"] = (np.asarray(egg.xy, dtype=np.float64).copy(), float(g.ang))  # (p_fill) for the next grasp choice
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
    if np.any((s_ > b0 - margin) & (s_ < b1 + margin) & (np.abs(t_) < bt + margin) & (z < hd.plate_z + rim_of(hd))):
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


def lid_points(hd):
    """Sample points of the open lid's slab (N, 3), or None: joint-space moves of the hands are checked against them (a hand that
    brushes the standing lid tips it shut over the cups)."""
    if hd is None or not hd.info.get("seen_lid"):
        return None
    ss = np.arange(hd.lid_front, hd.lid_back + 1e-6, 0.02)
    ts = np.arange(-hd.lid_half, hd.lid_half + 1e-6, 0.03)
    zs = np.arange(hd.plate_z, hd.lid_top + 1e-6, 0.03)
    S_, T_, Z_ = np.meshgrid(ss, ts, zs, indexing="ij")
    xy = hd.centre[None, :] + S_.reshape(-1, 1) * hd.v[None, :] + T_.reshape(-1, 1) * hd.u[None, :]
    return np.concatenate((xy, Z_.reshape(-1, 1)), 1)


def camera_hits(arms, hd: Holder, p_tcp, Rn, margin=0.006, rad=0.022):
    """Would the hand's wrist camera (robot model: Arms.hand_pts, on the hand's third-axis side, 6 cm behind the TCP) touch the box with
    the eggs standing in it, the lid or the table? With the hand tilted far over and that side turned down, the camera comes down on
    the cups in front of the one being filled: every such descent stopped 15-30 mm short."""
    P = np.asarray(p_tcp) + arms.hand_pts[10:14].numpy().astype(np.float64) @ np.asarray(Rn).T
    rel = P[:, :2] - hd.centre
    s_, t_ = rel @ hd.v, rel @ hd.u
    z = P[:, 2] - rad
    if np.any(z < TZ + 0.005):
        return True
    b0, b1, bt = hd.info["box"]
    if np.any((s_ > b0 - margin - rad) & (s_ < b1 + margin + rad) & (np.abs(t_) < bt + margin + rad) & (z < hd.plate_z + 0.02)):
        return True
    if hd.info.get("seen_lid") and np.any((s_ > hd.lid_front - margin - rad) & (s_ < hd.lid_back + margin + rad) & (np.abs(t_) < hd.lid_half + margin + rad)
                                          & (z < hd.lid_top + margin)):
        return True
    return False


def lean_dir(hd: Holder, arm, hole):
    """The horizontal direction the fingers lean to over this cup: towards the open lid (the hand's body and its wide cross beam then
    stay in front of the lid and along it); without a lid seen, away from the arm's base. Unit (2,)."""
    if hd.info.get("seen_lid"):
        return np.asarray(hd.v, dtype=np.float64)
    away = np.asarray(hole[:2], dtype=np.float64) - np.asarray(calib.ARM_BASE_POS[arm][:2])
    return away / max(np.linalg.norm(away), 1e-6)


def plan_tdrop(arms, arm, q_now, hd: Holder, hole, egg_width, egg_length, standing, tilt_deg, h_low, dt, dl, e_off, lean, prefer_flip=None, wide=False, avoid=()):
    """plan_tdrop_one for the asked tilt; wide: also other tilts and lean headings up to 90 deg off (when the asked pose is out of reach
    or not clear for every cup). avoid: ((lean heading rad, flip), ...) of poses whose descent was held up at this cup."""
    n_all = 0
    for t_try in ((tilt_deg,) if not wide else (tilt_deg, tilt_deg - 8.0, tilt_deg + 6.0, tilt_deg - 16.0)):
        ch, n = plan_tdrop_one(arms, arm, q_now, hd, hole, egg_width, egg_length, standing, float(np.clip(t_try, 35.0, 78.0)), h_low, dt, dl, e_off, lean, prefer_flip, wide,
                               avoid)
        n_all += n
        if ch is not None:
            return ch, n_all
    return None, n_all


def plan_tdrop_one(arms, arm, q_now, hd: Holder, hole, egg_width, egg_length, standing, tilt_deg, h_low, dt, dl, e_off, lean, prefer_flip=None, wide=False, avoid=()):
    """The release pose over a cup, as in the human demonstrations: the hand points down, tilted tilt_deg about its (horizontal)
    closing axis; an egg held across its width has its long axis along the hand's third axis, so it leans by the same angle, its lower
    end on the wrist's side. The egg's lowest point is h_low above the plate (negative: inside the cup; raised in steps if the hand
    does not clear there), its lower end's tip dt beyond the cup's centre (seen from the upper end) and dl across. e_off: the egg's
    centre in the hand frame (approach, closing, third). Candidate headings of the lean: `lean` (unit xy) turned by up to 90 deg, both
    half-turn variants of the hand; the hand must clear the lid, the box and the eggs already in; the nearest in joint space wins.
    -> ((R, tcp, over, q_release, q_over, info), n_clear) or (None, n_clear). Pure (CPU pool)."""
    hx, hy = float(hole[0]), float(hole[1])
    phi0 = math.atan2(lean[1], lean[0])
    e_off = np.asarray(e_off, dtype=np.float64)
    seen = bool(hd.info.get("seen_lid"))
    if seen:
        # next to the lid the leaning egg must stay in front of the lid's face (an egg that reaches into the open lid comes down on its
        # lower edge and is levered out of the fingers): stand it up further, then set it further forward
        s_c = float((np.array([hx, hy]) - hd.centre) @ hd.v)
        cv = max(0.0, float(np.dot(lean, hd.v)))
        for _ in range(14):
            tau = math.radians(tilt_deg)
            reach = s_c + cv * (0.5 * egg_length * math.cos(tau) - dt) + math.hypot(0.5 * egg_length * math.cos(tau) * cv, 0.5 * egg_width * math.sin(tau))
            if reach <= hd.lid_front - 0.002:
                break
            if tilt_deg < 78.0:
                tilt_deg = min(78.0, tilt_deg + 3.0)
            else:
                dt += 0.002
    tau = math.radians(tilt_deg)
    da = dt - 0.5 * egg_length * math.cos(tau)  # the egg's centre from the cup's centre, towards its lower end
    cand, h_used = [], h_low
    for h_used in (h_low, h_low + 0.004, h_low + 0.008, h_low + 0.014, h_low + 0.022, h_low + 0.032):
        for dpsi in ((0.0, 15.0, -15.0, 30.0, -30.0) if seen and not wide else (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 90.0, -90.0)):
            phi = phi0 + math.radians(dpsi)
            hdir = np.array([math.cos(phi), math.sin(phi), 0.0])
            side = np.cross([0.0, 0.0, 1.0], -hdir)
            for flip in (0, 1):
                if any(f_a == flip and abs(float(wrap(phi - p_a))) < math.radians(10.0) for p_a, f_a in avoid):  # held up there before
                    continue
                R = hand_rot(phi - math.pi / 2, tau) if not flip else hand_rot(phi + math.pi / 2, -tau)  # both lean towards hdir
                Rn = R.numpy().astype(np.float64)
                down = math.sqrt((0.5 * egg_width * Rn[2, 0]) ** 2 + (0.5 * egg_width * Rn[2, 1]) ** 2 + (0.5 * egg_length * Rn[2, 2]) ** 2)
                c = np.array([hx, hy, hd.plate_z + h_used + down]) - da * hdir + dl * side
                tcp = c - Rn @ e_off
                over = tcp + np.array([0.0, 0.0, OVER_H]) - OVER_BACK * hdir
                if any(hand_hits(hd, tcp + f * (over - tcp), R, egg_width, standing, length=egg_length) for f in (0.0, 0.3, 0.6, 1.0)):
                    continue
                if any(camera_hits(arms, hd, tcp + f * (over - tcp), Rn) for f in (0.0, 0.5, 1.0)):
                    continue
                cand.append((dpsi, flip, R, tcp, over, phi))
        if cand:
            break
    if not cand:
        return None, 0
    sols = arms.solve_many(arm, [(c[3], c[2]) for c in cand], q_now[arm])
    cost = [0.004 * abs(cand[k][0]) + (FLIP_COST * cand[k][1] if prefer_flip is None else 1.5 * float(cand[k][1] != prefer_flip))
            + float((sols[k][0] - q_now[arm]).abs().max()) + (0.0 if sols[k][1] else 100.0) for k in range(len(cand))]
    for k in sorted(range(len(cand)), key=lambda j: cost[j])[:8]:
        if not sols[k][1]:
            break
        dpsi, flip, R, tcp, over, phi = cand[k]
        qr = sols[k][0]
        q, ok = qr, True  # the last stretch down must be followable on one branch: follow it upwards from the release pose
        for f in (0.34, 0.67, 1.0):
            q2, ok2 = arms.follow(arm, tcp + f * (over - tcp), R, q, iters=30)
            if not ok2 or float((q2 - q).abs().max()) > 0.5:
                ok = False
                break
            q = q2
        if ok:
            return (R, tcp, over, qr, q, {"dpsi": dpsi, "flip": flip, "lean_deg": round(math.degrees(phi), 1), "turn": round(cost[k], 2),
                                          "h_mm": round(1000 * h_used, 1), "da_mm": round(1000 * da, 1), "tilt_used": round(tilt_deg, 1),
                                          "dt_mm": round(1000 * dt, 1)}), len(cand)
    return None, len(cand)


def leave_holder(ctx, arm, R):
    """With the hand open: away from the lid and up, turning back to point straight down on the way (a straight rise followed by a
    joint-space move swept the leaning fingers into the lid: it tipped shut over the cups, or the arm was thrown by the contact)."""
    arms = ctx.arms
    _guard(ctx, arm)
    p, _ = arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    Rn = R.numpy().astype(np.float64) if hasattr(R, "numpy") else np.asarray(R, dtype=np.float64)
    hz = Rn[:2, 0] / max(float(np.linalg.norm(Rn[:2, 0])), 1e-6) if float(np.linalg.norm(Rn[:2, 0])) > 0.2 else np.zeros(2)
    back = p + np.r_[-RETREAT * hz, LEAVE_UP]
    a_dn = np.array([0.0, 0.0, -1.0])
    u_h = Rn[:, 1] - a_dn * float(Rn[:, 1] @ a_dn)
    u_h /= max(float(np.linalg.norm(u_h)), 1e-6)
    R_up = torch.tensor(np.stack((a_dn, u_h, np.cross(a_dn, u_h)), 1), dtype=torch.float32)
    m = Line(arms, arm, ctx.q[arm], p, back, torch.tensor(Rn, dtype=torch.float32), 1.0, 0.03, R1=R_up, lim=LEAVE_LIM, cap=20, what="rise")
    if not m.ok:
        back = p - RETREAT * Rn[:, 0]
        back[2] = max(back[2], p[2] + 0.02)
        m = Line(arms, arm, ctx.q[arm], p, back, torch.tensor(Rn, dtype=torch.float32), 1.0, 0.022, cap=12, what="rise")
    yield from ctx.run({arm: m}, "rise")


def place_tdrop(ctx, held: EggHeld, hd: Holder, hole, act, plan, retry=False):
    """Carry the egg in one straight move to above the release pose, turning the hand into it on the way, lower the last OVER_H, open
    wide and fast, rise. -> True once let go, "lost" if the egg left the fingers on the way. retry: a descent held up above the release
    height keeps the egg and goes back up to where the lowering started -> "blocked" (p_fill: let go there, the egg mostly stayed on
    the rim or the lid's edge, or fell off: 18 of 24 held-up releases of the V5R funnel did not end in a cup)."""
    arm, arms = held.arm, ctx.arms
    R, rel, over, qr, q_over, pinfo = plan
    p0, R0 = arms.fk(arm, ctx.q[arm])
    p0 = p0.numpy().astype(np.float64)
    ctx.note("drop plan", {"hole": np.round(hole, 4).tolist(), "tcp": np.round(rel, 4).tolist(), "s_mm": round(1000 * float((np.asarray(hole[:2]) - hd.centre) @ hd.v), 1),
                           "t_mm": round(1000 * float((np.asarray(hole[:2]) - hd.centre) @ hd.u), 1), "kind": held.kind, "y_off_mm": round(1000 * held.y_off, 1), **pinfo})
    ref = float(ctx.grip[arm])  # the reading with the egg in the fingers

    def lost():  # the fingers closed on nothing: the egg slipped out
        return "lost" if WATCH and float(ctx.grip[arm]) < 0.5 * ref else None

    _guard(ctx, arm)
    why = None
    v_c, lim_c = float(act.get("v", CARRY_V)), float(act.get("lim", CARRY_LIM))
    R0n = R0.numpy().astype(np.float64)
    legs = [(p0, over, R0n, R.numpy().astype(np.float64))]
    if hd.info.get("seen_lid"):
        # the held egg reaches half its measured length from the hand's axis: where the straight carry enters the lid's width (the
        # measured half width of the lid + that reach, from the cups' middle line) it must be at least 5 cm in front of the lid's face
        # ([src:hand-set] 5 cm), or the egg / a finger clips the lid's rim and tips it shut. If it is not, through a waypoint there
        # (on the way, no detour to speak of). [src:measured] gate = hd.lid_half + 0.5 x the held egg's length (was a fixed 9 cm)
        s0, t0 = float((p0[:2] - hd.centre) @ hd.v), float((p0[:2] - hd.centre) @ hd.u)
        s1, t1 = float((over[:2] - hd.centre) @ hd.v), float((over[:2] - hd.centre) @ hd.u)
        gate = float(hd.lid_half) + 0.5 * float(held.egg.length)
        t_gate = gate * (1.0 if t0 >= t1 else -1.0)
        s_max = hd.lid_front - 0.05
        if abs(t0) > gate and abs(t0 - t1) > 1e-3 and (t_gate - t1) * (t0 - t_gate) > 0:
            f = (t0 - t_gate) / (t0 - t1)
            if s0 + f * (s1 - s0) > s_max and s1 <= s_max:
                mid = np.r_[hd.centre + min(s_max, s1 + 0.01) * hd.v + t_gate * hd.u, p0[2] + f * (over[2] - p0[2])]
                l1, l2 = float(np.linalg.norm(mid - p0)), float(np.linalg.norm(over - mid))
                R_mid = slerp_R(R0n, R.numpy().astype(np.float64), l1 / max(l1 + l2, 1e-6))
                legs = [(p0, mid, R0n, R_mid), (mid, over, R_mid, R.numpy().astype(np.float64))]
    why = None
    for k_leg, (pa, pb, Ra, Rb) in enumerate(legs):
        m = Line(arms, arm, ctx.q[arm], pa, pb, torch.tensor(Ra, dtype=torch.float32), 0.0, v=v_c, R1=torch.tensor(Rb, dtype=torch.float32), lim=lim_c, eased=True, cap=150,
                 what="carry" if k_leg == len(legs) - 1 else "carry_front")
        if not m.ok:  # the straight carry cannot be followed: in joint space to the pose over the cup
            m = JointMove(q_over, 0.0, v=0.04, tol=0.02, cap=100, what="carry_joint")
            why = yield from ctx.run({arm: m}, "carry", until=lost)
            break
        qs = []

        def carry_stop(m=m, qs=qs):
            w = lost()
            if w:
                return w
            qs.append(ctx.q[arm].clone())
            if m.i >= len(m.traj) and len(qs) >= 4 and float((qs[-1] - qs[-4]).abs().max()) < STALL_DQ and float((m.traj[-1] - ctx.q[arm]).abs().max()) < STALL_NEAR:
                return "stalled"
            return None

        why = yield from ctx.run({arm: m}, "carry" if k_leg == len(legs) - 1 else "carry_front", until=carry_stop)
        if why == "stalled":  # (p_fill) stopped short of the last waypoint and still: go on from here
            ctx.note("carry stalled short", round(float((m.traj[-1] - ctx.q[arm]).abs().max()), 3))
            ctx.tq[arm] = ctx.q[arm].clone()
            why = None
        if why:
            break
    if why:
        ctx.tq[arm] = ctx.q[arm].clone()
        ctx.note("egg lost on the carry", "carry", round(float(ctx.grip[arm]), 3), "ref", round(ref, 3))
        yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=4, ramp=0.5, what="open_empty")}, "open_empty")
        _, R_now = arms.fk(arm, ctx.q[arm])
        if float(R_now[2, 0]) > -0.95:  # the hand is already tilted, near the holder: leave it the safe way
            yield from leave_holder(ctx, arm, R_now)
        return "lost"
    _guard(ctx, arm)
    ref = float(ctx.grip[arm])
    zs = []

    def touched():
        """The hand stops going down while still above the release height (something under the egg or a finger), or the egg fell out."""
        if WATCH and float(ctx.grip[arm]) < 0.5 * ref:
            return "lost"
        z = float(arms.fk(arm, ctx.q[arm])[0][2])
        zc = float(arms.fk(arm, ctx.tq[arm])[0][2])
        zs.append(z)
        if len(zs) >= 3 and z - rel[2] > 0.004 and z - zc > 0.006 and zs[-3] - z < 0.0015:
            return "held up"
        return None

    why = yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], over, rel, R, 0.0, qr, v=LOWER_V, v_end=0.008, end_len=0.012, lim=0.1, settle_tol=0.02, cap=30, what="lower")},
                             "lower", until=touched)
    if why:
        ctx.tq[arm] = ctx.q[arm].clone()
    p, _ = arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    if why == "held up" and retry:
        ctx.note("release blocked: back up", {"tcp_err_mm": np.round(1000 * (p - rel), 1).tolist(), "lean_deg": pinfo.get("lean_deg"), "flip": pinfo.get("flip")})
        _guard(ctx, arm)
        m = Line(arms, arm, ctx.q[arm], p, over, R, 0.0, 0.01, lim=0.06, cap=20, what="back_over")
        if m.ok:
            yield from ctx.run({arm: m}, "back_over", until=lost)
        ctx.result["release_blocked"] = ctx.result.get("release_blocked", 0) + 1
        if not lost():
            return "blocked"
        ctx.note("egg lost backing up")  # as an egg lost on the carry: open, leave the holder the safe way
        yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=4, ramp=0.5, what="open_empty")}, "open_empty")
        yield from leave_holder(ctx, arm, R)
        return "lost"
    ctx.note("release at", {"tcp_err_mm": np.round(1000 * (p - rel), 1).tolist(), "grip": round(float(ctx.grip[arm]), 3), "why": why})
    yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=3, ramp=0.5, what="let_go")}, "let_go")
    ctx.mem["letting_go"] = True  # (p_fill) the egg is out of the hand: the lid hand may start towards the lid (lid_early)
    yield from ctx.steps(1)
    if why == "held up":  # the hand was leaning on something: first straight back along its own axis, slowly (turning at once threw the arm)
        _guard(ctx, arm)
        p, _ = arms.fk(arm, ctx.q[arm])
        p = p.numpy().astype(np.float64)
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p - 0.025 * R.numpy().astype(np.float64)[:, 0], R, 1.0, 0.01, cap=6, what="rise")}, "rise")
    yield from leave_holder(ctx, arm, R)
    if why:
        ctx.result[f"release_{why.replace(' ', '_')}"] = ctx.result.get(f"release_{why.replace(' ', '_')}", 0) + 1
    if CUP_CHECK in ("note", "repair") and ctx.mem.get("item_p"):  # (p_fill) one look at the cup just filled
        yield from ctx.steps(1)
        st, ci = yield from ctx.call(egg_across_job, ctx.wrist_cam(arm), ctx.rgb(WR[arm]).copy(), S.wrist_self_mask(ctx, arm), list(ctx.mem["item_p"]), hole, hd.plate_z,
                                     float(held.egg.width), float(held.egg.length))
        ctx.note("cup check", st, ci)
        ctx.mem["cup_state"] = st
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


def lid_approach(ctx, arm, plan):
    """Hover over the lid's back and go down behind it (fingertips below its top, clear of it). -> True."""
    arms = ctx.arms
    ctx.note("lid plan", {"th": plan["th"], "back": plan["back"], "below": plan["below"], "start": np.round(plan["start"], 3).tolist()})
    if float((ctx.q[arm] - plan["q_pre"]).abs().max()) > 0.02:
        yield from ctx.run({arm: safe_joint_move(arms, arm, ctx.q[arm], plan["q_pre"], 1.0, via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.015, cap=60, what="to_lid")}, "to_lid")
    _guard(ctx, arm)
    yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], plan["pre"], plan["start"], plan["R"], 1.0, plan["q_pre"], v=0.012, lim=0.06, cap=20, what="behind_lid")}, "behind_lid")
    _guard(ctx, arm)
    return True


def push_lid(ctx, arm, hd: Holder, plan, placed=False, wait=None):
    """Hover over the lid's back, go down behind it, push it forward past the hinge, back off. plan: lid_push_plan(...).
    placed: the hand is already behind the lid (lid_approach done); wait: a generator to run before the push itself."""
    arms = ctx.arms
    if plan is None:
        ctx.note("lid: no plan")
        return False
    R = plan["R"]
    if not placed:
        yield from lid_approach(ctx, arm, plan)
    if wait is not None:
        yield from wait()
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
