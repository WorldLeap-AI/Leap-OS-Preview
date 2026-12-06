"""A thing too wide for the hand on every side whose looks from above show two ears on either side of it (a plush animal's head):
the fingers close across its head at right angles to the line between the ears, through the middle between them - one pad on the
face side, one on the back of the head.

Why (development runs on the Verified simulator; its truth only labelled the outcomes): of the earlier version's top grasps on a
plush toy with ears, those that closed ear to ear came up empty or let it turn out of the fingers in the first centimetres of the
lift 16 times in 19, those that closed front to back held it 9 times in 9. Its outline from above (the measured shape) is about as
wide both ways, so the shape alone cannot tell the two directions apart. A two-finger hold is a hinge about its closing line:
closed front to back, the line lies in the plane the head is mirror-symmetric about, so the weight hangs under the line, not beside it.
Inputs: the left wrist camera's looks from above (RGB, the thing's SAM 3 mask, the camera pose from the joints), SAM 3 with the
noun "ear". Nothing from assets, layouts or the simulator."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import calib
from .. import grasp as G
from .. import seg as SG

TZ = calib.TABLE_Z
WIDE = 0.08  # [src:calib] m: the narrowest side of the outline from above; the hand opens 8.9 cm, so a thing this wide leaves it < 5 mm a side
SCORE = 0.3  # [src:hand-set] SAM 3 score an ear's mask needs
AREA = (0.01, 0.25)  # [src:hand-set] an ear's mask as a share of the thing's mask from above
APART = 0.6  # [src:hand-set] the two ears at least this many times the square root of the thing's mask area apart (either side of the head; an ear and a nose lie closer)
SIMILAR = 2.5  # [src:hand-set] the larger ear's mask at most this many times the smaller one's
LOOK_APART = 20.0  # [src:hand-set] CIELAB distance (0-255 scale) at least between each ear's median colour and the rest of the thing's
AGREE = math.radians(20.0)  # [src:hand-set] the lines between the ears of two looks agree within this
EAR_H = 0.8  # [src:hand-set] the ears are cast onto the plane at this share of the thing's measured height (the camera looks straight
# down: the line's heading does not depend on it, its middle moves by under 1 cm over the heights a head's sides span)
ALIGN = math.radians(32.0)  # [src:hand-set] a grasp closes across the ears when its closing heading is this close to the wanted one: a head
# that is a quarter narrower front to back than ear to ear is still narrower than the open hand along lines up to ~35 deg off (measured
# outline-free: an ellipse's chord), and the arm often cannot hold the hand closing straight across the belt (robot model)
TURN_COST = 0.3  # [src:hand-set] cost per radian a grasp's closing heading lies off the wanted one (the nearest one first)
BUILT_OFFS = (0.0, 15.0, -15.0, 30.0, -30.0)  # [src:hand-set] deg: the built grasps' closing headings around the wanted one
OFF_LINE = 0.02  # [src:hand-set] m: ... and its closing line passes this close to the middle between the ears
ZT_UNDER = 0.025  # [src:hand-set] m: the grasp built on that line has its fingertips this far under the measured top (the 2.2 cm pads
# take the sides just under it; not tuned)
ZT_MIN = 0.02  # [src:hand-set] m over the belt at least
BUILT_COST = 0.3  # [src:hand-set] it comes after the searched ones
LIFTS = (0.16, 0.125, 0.10, 0.08)  # [src:model] m the hand rises after closing, highest first: closing across the belt the arm often has no
# pose for the library's 16 / 12.5 cm with the hand held this way (robot model, replayed planning calls); the carry rises further after it
CROP = 1.3  # the crop around the thing's mask, as a share of its larger side (SAM 3 sees the thing large: ears are a few % of it)


def wide(est) -> bool:
    return est is not None and est.ok and float(min(est.size)) >= WIDE


def _ears_in_view(view):
    """The best pair of ear masks in one look from above -> ((u, v) of each ear's centre in the full image, score) or (None, info)."""
    m = np.asarray(view.mask, dtype=bool)
    rgb = getattr(view, "rgb", None)
    if rgb is None:
        return None, {"why": "no image"}
    ys, xs = np.nonzero(m)
    if len(ys) < 200:
        return None, {"why": "small mask"}
    H, W = m.shape
    side = int(min(H, W, math.ceil(CROP * max(np.ptp(ys) + 1, np.ptp(xs) + 1))))
    x0 = int(np.clip((xs.max() + xs.min() - side) / 2, 0, W - side))
    y0 = int(np.clip((ys.max() + ys.min() - side) / 2, 0, H - side))
    crop = cv2.resize(np.ascontiguousarray(rgb[y0:y0 + side, x0:x0 + side]), (320, 320), interpolation=cv2.INTER_LINEAR)
    scores, masks = SG.segmenter().many(crop, ("ear",), 0.15, 20)["ear"]
    A = float(len(ys))
    k = side / 320.0
    near = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    thing = cv2.resize(m.astype(np.uint8)[y0:y0 + side, x0:x0 + side], (320, 320), interpolation=cv2.INTER_NEAREST).astype(bool)
    ears = []
    for s, e in zip(scores, masks):
        if s < SCORE:
            continue
        ey, ex = np.nonzero(e)
        u, v = x0 + (ex.mean() + 0.5) * k, y0 + (ey.mean() + 0.5) * k
        area = len(ey) * k * k
        if not (AREA[0] * A <= area <= AREA[1] * A) or not near[int(min(H - 1, v)), int(min(W - 1, u))]:
            continue
        ears.append((float(s), u, v, area, e, np.median(lab[e.reshape(-1)], axis=0)))
    if len(ears) < 2:
        return None, {"why": "under two ears", "n_ears": len(ears)}
    rest = thing.copy()
    for e in ears:
        rest &= ~e[4]
    if rest.sum() < 50:
        return None, {"why": "no rest of the thing", "n_ears": len(ears)}
    body = np.median(lab[rest.reshape(-1)], axis=0)  # the thing's own appearance where no "ear" mask lies
    # SAM 3's "ear" also takes paws and the like: the two ears are the pair that look alike and unlike the rest of the thing (a paw is
    # the body's own colour); of such pairs the one furthest apart (two ears sit on either side of the head)
    best = None
    for i in range(len(ears)):
        for j in range(i + 1, len(ears)):
            a, b = ears[i], ears[j]
            d = math.hypot(a[1] - b[1], a[2] - b[2])
            if d < APART * math.sqrt(A) or max(a[3], b[3]) > SIMILAR * min(a[3], b[3]):
                continue
            if (a[4] & b[4]).sum() > 0.1 * min(a[4].sum(), b[4].sum()):
                continue
            alike = float(np.linalg.norm(a[5] - b[5]))
            unlike = min(float(np.linalg.norm(a[5] - body)), float(np.linalg.norm(b[5] - body)))
            if unlike < LOOK_APART or unlike < 2.0 * alike:
                continue
            if best is None or d > best[0]:
                best = (d, (a[1], a[2]), (b[1], b[2]), a[0] + b[0], round(alike, 1), round(unlike, 1))
    if best is None:
        return None, {"why": "no pair of ears", "n_ears": len(ears)}
    return (best[1], best[2], best[3]), {"n_ears": len(ears), "alike": best[4], "unlike": best[5]}


def orient(views, v, t_ref, est):
    """views: the thing's whole looks from above [(View, step)]; v: belt velocity (m / step); est: its shape (frame of step t_ref).
    -> ({"close": closing heading (rad), "mid": (x, y) between the ears at t_ref, "gap": ears' distance (m), "n": looks}, info)
    or (None, info)."""
    z = TZ + EAR_H * float(est.height)
    found, why = [], []
    for view, t_img in list(views)[-3:]:
        got, info = _ears_in_view(view)
        if got is None:
            why.append(info)
            continue
        (ua, va), (ub, vb), score = got
        P = np.asarray(view.cam.to_plane(np.array([ua, ub]), np.array([va, vb]), z), dtype=np.float64)
        if P.shape[0] != 2 or not np.isfinite(P).all():
            why.append({"why": "ears' rays miss the plane"})
            continue
        d = P[1, :2] - P[0, :2]
        mid = 0.5 * (P[0, :2] + P[1, :2]) + np.asarray(v, dtype=np.float64)[:2] * (t_ref - t_img)  # carried with the belt to step t_ref
        found.append((math.atan2(d[1], d[0]) % math.pi, mid, float(np.linalg.norm(d)), score, int(t_img)))
    info = {"looks": len(list(views)[-3:]), "pairs": len(found), "misses": why[:3]}
    if not found:
        return None, info
    c2 = np.mean([math.cos(2 * f[0]) for f in found])
    s2 = np.mean([math.sin(2 * f[0]) for f in found])
    ear_line = 0.5 * math.atan2(s2, c2)
    spread = max(abs((f[0] - ear_line + math.pi / 2) % math.pi - math.pi / 2) for f in found)
    info.update(ear_line_deg=round(math.degrees(ear_line) % 180.0, 1), spread_deg=round(math.degrees(spread), 1),
                gaps_mm=[round(1000 * f[2], 1) for f in found], steps=[f[4] for f in found])
    if spread > AGREE:
        info["why"] = "the looks disagree"
        return None, info
    mid = np.mean([f[1] for f in found], axis=0)
    out = {"close": (ear_line + math.pi / 2) % math.pi, "mid": mid, "gap": float(np.mean([f[2] for f in found])), "n": len(found)}
    info["mid"] = np.round(mid, 4).tolist()
    return out, info


def cands(est, ears):
    """Top grasps that close across the ears (heading within ALIGN of the wanted one, closing line within OFF_LINE of their middle),
    best first: the grasp search with its grid of closing directions turned onto the wanted heading and its centre at the middle
    between the ears; then one built on that line itself, fingers fully open (the measured shape is deeper front to back than the head
    is: its looks from the side see the body behind the head, so the search often finds no grasp there that the open hand spans)."""
    close = float(ears["close"])
    mid = np.asarray(ears["mid"], dtype=np.float64)
    aim = np.array([mid[0], mid[1], float(est.table_z) + 0.6 * float(est.height)])
    out = []
    for g in G.candidates(est, n=20, side=False, aim=aim, axis_yaw=close):
        if g.side or g.kind != "top":
            continue
        dev = abs((g.ang - close + math.pi / 2) % math.pi - math.pi / 2)
        if dev > ALIGN:
            continue
        uu = np.array([math.cos(g.ang), math.sin(g.ang)])
        if abs(float((np.asarray(g.pos, dtype=np.float64)[:2] - mid) @ np.array([-uu[1], uu[0]]))) > OFF_LINE:
            continue
        g.cost += TURN_COST * dev
        out.append(g)
    best = {}  # the best searched grasp of each closing heading
    for g in sorted(out, key=lambda g: g.cost):
        best.setdefault(round(math.degrees(g.ang)) % 180, g)
    out = list(best.values())
    zt = max(ZT_MIN, float(est.height) - ZT_UNDER)
    for off in BUILT_OFFS:
        a = close + math.radians(off)
        out.append(G.Grasp(np.array([mid[0], mid[1], float(est.table_z) + zt + calib.TIP]), a, 0.5 * calib.OPEN_GAP - 0.001, float(min(est.size)),
                           BUILT_COST + TURN_COST * math.radians(abs(off)), zt, False, "top"))
    out.sort(key=lambda g: g.cost)
    for g in out:
        g.info = dict(g.info or {}, lifts=LIFTS)
    return out
