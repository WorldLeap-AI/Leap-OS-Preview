"""Tracking things on a conveyor from the fixed head camera, the belt's speed from observation, and a thin bar measured from two views.

  contact_point(cam, mask)      where a thing touches the belt: the lowest part of its mask cast onto the belt plane. Whatever its height,
                                that point lies on the belt, so its motion is the belt's motion.
  Track, Belief (Belief.fit_velocity)
                                detections joined into tracks; the belt speed is the weighted median of the tracks' slopes (held-out:
                                3.95-4.1 mm per step for a true 4.0). Observations touching the robot's own mask or another thing's mask
                                do not update a position; detections that do not move (the board, the gripper) take no part; once a
                                long track has fixed the speed, later corrections are limited to +-5 %.
  look_job, belt_depth, basket_geometry, held_basket_job          the task's per-step look and its basket (merged whole with the file).
  bar_two_views_job(hcam, hrgb, bmask, wcam, wrgb, wself, ...)
                                a thin horizontal bar (a handle) from the head view and a wrist view of the same instant: the bar's upper
                                edge in the head image back-projects to a plane through the camera; the rays of the bar's pixels in the
                                wrist image meet that plane; the highest point is the bar's top. It does not depend on how the wrist
                                image is turned. Monocular depth on such a bar: median 15 mm in height and 28 mm in depth; this:
                                median 2.7 / 7.7 / 3.8 mm (x / y / z) offline over 62 probes, basket centre 5-10 mm online.

Merged 2026-11-11 from acct2-pick_from_conveyor_by_image (_pick_from_conveyor_by_image_track.py, the whole file; identical to its frozen V2R). It was the first of the
two conveyor ports to validate this on held-out layouts, so its names stand; the other port's variants are merged next to it later.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import calib
from . import seg as SG
from . import conveyor_see as V

TZ = calib.TABLE_Z
BAR_ABOVE = 0.012  # the hand's centre line over the handle bar's top (see Belief.bar_at)


def contact_point(cam, mask, band=0.12):
    """The mask's lowest pixels (the bottom `band` of its height, at least 2 rows) cast onto the belt plane -> (x, y) or None."""
    vs, us = np.nonzero(mask)
    if len(vs) < 10:
        return None
    v1, v0 = int(vs.max()), int(vs.min())
    lo = v1 - max(2, int(band * (v1 - v0)))
    sel = vs >= lo
    u = float(np.median(us[sel])) + 0.5
    v = float(np.median(vs[sel])) + 0.5
    p = cam.to_plane(np.array([u]), np.array([v]), TZ)[0]
    return np.asarray(p[:2], dtype=np.float64) if np.isfinite(p).all() else None


def touches(mask, other, px=4):
    """Whether `mask` borders on `other` (within px pixels): the thing is partly hidden behind it (an arm), so its outline, and the
    contact point taken from it, are not its own."""
    if other is None:
        return False
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    near = cv2.dilate(other.astype(np.uint8), k).astype(bool)
    return bool((mask & near).any())


def on_border(mask, px=2):
    return bool(mask[:px].any() or mask[-px:].any() or mask[:, :px].any() or mask[:, -px:].any())


class Track:
    def __init__(self, tid):
        self.id = tid
        self.t, self.p = [], []  # contact points
        self.sims, self.descs = [], []
        self.mask, self.area, self.t_mask = None, 0, -1
        self.lost = 0

    def add(self, t, p, mask=None):
        self.t.append(int(t))
        self.p.append(np.asarray(p, dtype=np.float64))
        if mask is not None:
            self.mask, self.area, self.t_mask = mask, int(mask.sum()), int(t)
        self.lost = 0

    def slope(self):
        """Least-squares velocity of this track (m / step) and its time span, or (None, 0)."""
        if len(self.t) < 2:
            return None, 0
        t = np.array(self.t[-12:], dtype=np.float64)
        P = np.array(self.p[-12:])
        span = float(t.max() - t.min())
        if span < 3:
            return None, span
        A = np.stack((t - t.mean(), np.ones_like(t)), 1)
        sol = np.linalg.lstsq(A, P, rcond=None)[0]
        return sol[0], span

    def at(self, k, v):
        """Contact point predicted for step k."""
        if not self.p:
            return None
        if v is None:
            return self.p[-1].copy()
        n = min(4, len(self.p))
        anchors = [self.p[-j] - v * self.t[-j] for j in range(1, n + 1)]
        return np.median(np.array(anchors), 0) + v * k

    def score(self, n=10):
        s = [x["total"] for x in self.sims[-n:]]
        return float(np.mean(s)) if s else None


class Belief:
    """Shared by the watcher and the two arms' sub-scripts (one per env)."""

    GATE = 0.05  # m: an observation this far from a track's prediction belongs to another thing

    def __init__(self):
        self.v = None  # belt velocity, m per control step (x, y)
        self.tracks = []
        self.next_id = 0
        self.basket = Track(-1)
        self.basket_frozen = False  # the arm is at the basket: its mask is no longer a clean contact point
        self.bar = None  # handle top bar relative to the basket's contact point: dict(dx, dy, z_top, rim_drop, long, short, source)
        self.photo = None
        self.belt = None
        self.target = None  # track id
        self.target_why = ""
        self.t_last = -1
        self.log = []
        self.depth = None
        self.frozen = set()  # track ids not updated any more (a hand is reaching them)
        self.passed = set()  # tracks that rode past the left hand's reach

    # -------------------------------------------------------------------------------------------- velocity
    def fit_velocity(self):
        """The belt's velocity: the weighted median (per component) of the slopes of the tracks that move at all, the basket's counted
        twice (one big thing that certainly rides the belt). Nothing about the speed or direction is assumed; a false detection on the
        robot or the board stands still and drops out; observations of things partly hidden by an arm were never added."""
        rows = []
        for tr in self.tracks:
            s_, span = tr.slope()
            if s_ is not None:
                rows.append((s_, span * (len(tr.t) - 1)))
        if not self.basket_frozen:
            sb, spanb = self.basket.slope()
            if sb is not None:
                rows.append((sb, 2.0 * spanb * (len(self.basket.t) - 1)))
                if spanb >= 10:
                    self.v_basket = (sb, 2.0 * spanb * (len(self.basket.t) - 1))
        elif getattr(self, "v_basket", None) is not None:  # the hand is at the basket: its last clean track still votes
            rows.append(self.v_basket)
        moving = [r for r in rows if float(np.linalg.norm(r[0])) > 1e-3]
        rows = moving or rows
        if not rows:
            return
        S = np.array([r[0] for r in rows])
        w = np.array([r[1] for r in rows]) + 1e-6
        v = []
        for c in range(2):
            o = np.argsort(S[:, c])
            cw = np.cumsum(w[o])
            v.append(S[o[np.searchsorted(cw, 0.5 * cw[-1])], c])
        v = np.array(v)
        # a belt runs at one speed: once the basket's own track is long enough the estimate is locked, and later tracks (things half
        # hidden under the held basket, a hand at them) may only nudge it by a few percent
        lock = getattr(self, "v_lock", None)
        if lock is not None:
            if float(np.linalg.norm(v - lock)) < 0.05 * float(np.linalg.norm(lock)):
                self.v_lock = 0.9 * lock + 0.1 * v
            self.v = self.v_lock.copy()
            return
        self.v = v
        sb, spanb = self.basket.slope()
        if not self.basket_frozen and sb is not None and spanb >= 15 and len(self.basket.t) >= 5:
            self.v_lock = v.copy()

    def on_belt(self, tr):
        """False once the track has shown it does not move with the belt (a detection on the robot, the board or the frame)."""
        if self.v is None:
            return True
        s, span = tr.slope()
        if s is None or span < 6 or len(tr.t) < 3:
            return True
        return float(np.linalg.norm(s - self.v)) < 0.4 * float(np.linalg.norm(self.v)) + 5e-4

    # -------------------------------------------------------------------------------------------- one look
    def update(self, t, look, photo_desc):
        """look: the result of look_job at step t."""
        self.t_last = t
        cam_items = look["items"]
        if look.get("basket") is not None and not self.basket_frozen:
            p = look["basket"]["contact"]
            if p is not None:
                pred = self.basket.at(t, self.v)
                if pred is None or np.linalg.norm(p - pred) < 2 * self.GATE:
                    self.basket.add(t, p, look["basket"]["mask"])
        # items -> tracks (greedy by distance to the prediction)
        preds = [(tr, tr.at(t, self.v)) for tr in self.tracks]
        used = set()
        pairs = []
        for i, it in enumerate(cam_items):
            if it["contact"] is None:
                continue
            for tr, pr in preds:
                gate = self.GATE if self.v is not None else 0.08
                d = float(np.linalg.norm(it["contact"] - pr))
                if d < gate:
                    pairs.append((d, i, tr))
        pairs.sort(key=lambda r: r[0])
        taken_tr = set()
        for d, i, tr in pairs:
            if i in used or tr.id in taken_tr:
                continue
            used.add(i)
            taken_tr.add(tr.id)
            self._observe(tr, t, cam_items[i], photo_desc)
        for i, it in enumerate(cam_items):
            if i in used or it["contact"] is None or it["border"]:
                continue
            tr = Track(self.next_id)
            self.next_id += 1
            self.tracks.append(tr)
            self._observe(tr, t, it, photo_desc)
        for tr in self.tracks:
            if tr.id not in taken_tr and tr.t and tr.t[-1] != t:
                tr.lost += 1
        self.fit_velocity()

    def _observe(self, tr, t, it, photo_desc):
        if tr.id in self.frozen:  # a hand is at it: the mask is partly the hand; keep predicting from the belt's motion
            return
        if not it["border"]:
            pr = tr.at(t, self.v)
            if self.v is None or len(tr.t) < 3 or np.linalg.norm(it["contact"] - pr) < 0.03:
                tr.add(t, it["contact"], it["mask"])
        if photo_desc is not None and it.get("desc") is not None and not it["border"]:
            tr.sims.append(V.similarity(photo_desc, it["desc"]))
            tr.descs.append(it["desc"])

    # -------------------------------------------------------------------------------------------- target
    def choose_target(self, t, x_commit, min_obs=3, sure=0.64, lead=0.02, late=0.58, x_gone=-0.08):
        """The track that matches the photo. Commit when the best on-belt track scores at least `sure` and leads every other by `lead`;
        or, when the best so far rides past x_commit (late in the pick zone), at a lower `late` score. The thresholds are from held-out
        runs (seed 101, 18 layouts): the true target scored 0.58-0.82 (14 of 15 at >= 0.64), wrongly chosen things 0.48-0.66 (1 of 13
        at >= 0.64). Returns (track, why) or (None, why)."""
        scored = [(tr.score(), tr) for tr in self.tracks if len(tr.sims) >= min_obs and tr.score() is not None and self.on_belt(tr)
                  and tr.id not in self.passed and tr.at(t, self.v)[0] < x_gone]
        if not scored:
            return None, "nothing scored yet"
        scored.sort(key=lambda r: -r[0])
        best_s, best = scored[0]
        second = scored[1][0] if len(scored) > 1 else None
        gap = best_s - second if second is not None else 1.0
        x = best.at(t, self.v)[0]
        if best_s >= sure and gap >= lead:
            return best, f"score {best_s:.3f} leads by {gap:.3f}"
        if x > x_commit and best_s >= late and gap > 0.0:
            return best, f"best so far ({best_s:.3f}, lead {gap:.3f}) at the pick zone"
        return None, f"best {best.id} {best_s:.3f} lead {gap:.3f}: not sure yet"

    def track(self, tid):
        return next((tr for tr in self.tracks if tr.id == tid), None)

    def bar_drop(self):
        """How far the hand goes down from its way-in height (BAR_ABOVE over the bar's top) to close on the bar's middle, once the
        cross beam is past the rim. The bar's thickness is not measured: a slim handle's ~1.2 cm is assumed (6 mm either way is well
        inside the fingers' opening)."""
        return BAR_ABOVE + 0.5 * (self.bar.get("thick") or 0.012) if self.bar is not None else 0.0

    def bar_at(self, k):
        """Centre of the handle's top bar at step k (x, y, z) while the basket rides the belt, or None."""
        if self.bar is None:
            return None
        p = self.basket.at(k, self.v)
        if p is None:
            return None
        # where the hand's centre line goes: BAR_ABOVE over the bar's top. With the closing axis vertical the gripper's cross beam reaches
        # ~9 cm below the hand's centre line (robot model), and a basket's rim sits ~10 cm under its handle's top: centred on the bar the
        # beam scrapes the near rim on the way in and turns the basket (held-out s101, most misses). The fingers open wide enough to pass
        # below the bar; closing, the lower one lifts the bar onto the centre line.
        return np.array([p[0] + self.bar["dx"], p[1] + self.bar["dy"], self.bar["z_top"] + BAR_ABOVE])


# ------------------------------------------------------------------------------------------------ jobs (worker threads)

LOOK_PROMPTS = ("object", "item", "basket", "basket handle")


def look_job(cam, rgb, exclude, belt, photo_desc, want_photo=False, want_depth=False, robot=None):
    """One head look: belt items (contact points, appearance), the basket and its handle; the board's photo and the belt outline on the
    first look; the monocular depth map rescaled to the belt plane when asked."""
    seg = SG.segmenter()
    prompts = list(LOOK_PROMPTS) + (["conveyor belt"] if belt is None else [])
    res = seg.many(rgb, prompts, 0.1, 30)
    out = {"belt": belt}
    if belt is None:
        out["belt"] = belt = V.belt_region(seg, rgb, res)
    if want_photo:
        out["photo"] = V.find_photo(seg, cam, rgb, exclude, belt)
    ex = exclude.copy() if exclude is not None else np.zeros(rgb.shape[:2], bool)
    if out.get("photo") is not None:
        ex |= out["photo"].board_mask
    # basket
    bmask, bscore = None, 0.0
    sc, ms = res["basket"]
    for s, m in zip(sc, ms):
        a = int(m.sum())
        if s > 0.5 and a > 2500 and (m & ex).sum() < 0.5 * a:
            bmask, bscore = m, float(s)
            break
    hmask = None
    if bmask is not None:
        sc, ms = res["basket handle"]
        bb = cv2.dilate(bmask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        for s, m in zip(sc, ms):
            a = int(m.sum())
            if s > 0.4 and 150 < a < 0.5 * bmask.sum() and (m & bb).sum() > 0.8 * a:
                hmask = m
                break
        occl = touches(bmask, robot)
        out["basket"] = {"mask": bmask, "handle": hmask, "score": bscore, "contact": None if occl else contact_point(cam, bmask),
                         "border": on_border(bmask), "occluded": occl}
    else:
        out["basket"] = None
    items = V.belt_items(seg, cam, rgb, ex, belt=belt, basket=bmask, res=res)
    rows = []
    for it in items:
        # cut by the image edge, or partly behind an arm or the (held) basket: not its whole outline
        border = on_border(it.mask) or touches(it.mask, robot) or (bmask is not None and touches(it.mask, bmask, 3))
        row = {"mask": it.mask, "score": it.score, "uv": it.uv, "contact": contact_point(cam, it.mask), "border": border, "desc": None}
        if photo_desc is not None and not border:
            row["desc"] = V.describe(rgb, it.mask)
        rows.append(row)
    out["items"] = rows
    if want_depth:
        out["depth"] = belt_depth(cam, rgb, [r["mask"] for r in rows] + ([bmask] if bmask is not None else []), ex, belt)
    return out


def belt_depth(cam, rgb, masks, exclude, belt):
    """Monocular metric depth rescaled so that bare belt pixels land on the belt plane (coarse heights only)."""
    from . import depth as D

    raw = D.mono("da2").raw(rgb, cam)
    occ = np.zeros(rgb.shape[:2], np.uint8)
    for m in masks:
        occ |= m.astype(np.uint8)
    if exclude is not None:
        occ |= exclude.astype(np.uint8)
    occ = cv2.dilate(occ, np.ones((25, 25), np.uint8)).astype(bool)
    bare = (belt if belt is not None else np.ones(rgb.shape[:2], bool)) & ~occ
    if bare.sum() < 2000:
        return None
    a, b, share = D.table_fit(raw, cam, bare)
    return a * raw + b


def basket_geometry(cam, depth, bmask, hmask, contact):
    """Coarse basket geometry from the head mask and the rescaled monocular depth: the handle's top bar (height of its top, its centre
    relative to the basket's contact point), the rim's drop below the bar, the footprint's long and short sides. -> dict or None."""
    from . import depth as D

    if depth is None or bmask is None or contact is None:
        return None
    P = D.points_of_mask(depth, cam, bmask)
    P = P[np.isfinite(P).all(1) & (P[:, 2] > TZ + 0.005)]
    if len(P) < 50:
        return None
    if hmask is not None and hmask.sum() > 60:
        H = D.points_of_mask(depth, cam, hmask)
        H = H[np.isfinite(H).all(1)]
    else:
        H = P[P[:, 2] > np.percentile(P[:, 2], 90)]
    if len(H) < 20:
        return None
    z_top = float(np.percentile(H[:, 2], 90))
    top = H[H[:, 2] > z_top - 0.02]
    # centre of the bar along x: middle of the handle's extent (the arch is symmetric about the basket's middle)
    x_c = 0.5 * (np.percentile(H[:, 0], 5) + np.percentile(H[:, 0], 95))
    y_bar = float(np.median(top[:, 1]))
    walls = P
    if hmask is not None:
        hm = cv2.dilate(hmask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        W = D.points_of_mask(depth, cam, bmask & ~hm)
        W = W[np.isfinite(W).all(1) & (W[:, 2] > TZ + 0.005)]
        if len(W) > 50:
            walls = W
    z_rim = float(np.percentile(walls[:, 2], 85))
    xs, ys = walls[:, 0], walls[:, 1]
    ext_x = float(np.percentile(xs, 97) - np.percentile(xs, 3))
    ext_y = float(np.percentile(ys, 97) - np.percentile(ys, 3))
    return {"dx": float(x_c - contact[0]), "dy": float(y_bar - contact[1]), "z_top": z_top, "rim_drop": float(np.clip(z_top - z_rim, 0.04, 0.16)),
            "ext": (ext_x, ext_y), "source": "mono"}


# ------------------------------------------------------------------------------------------------ the handle's top bar from two views

def _edge_pixels(mask, lo=0.33, hi=0.67, top=True):
    """Top (or bottom) edge pixels of a mask over the middle columns of its extent -> (N, 2) pixel centres."""
    vs, us = np.nonzero(mask)
    if len(us) < 20:
        return None
    u0, u1 = np.percentile(us, 100 * lo), np.percentile(us, 100 * hi)
    out = []
    for u in range(int(u0), int(u1) + 1):
        col = np.nonzero(mask[:, u])[0]
        if len(col):
            out.append((u + 0.5, (col.min() if top else col.max()) + 0.5))
    return np.array(out) if len(out) >= 4 else None


def _edge_plane(cam, pix):
    """The plane through the camera centre containing the image line fitted to edge pixels: (unit normal n, offset d) with n.X = d."""
    A = np.stack((pix[:, 0], np.ones(len(pix))), 1)
    a, b = np.linalg.lstsq(A, pix[:, 1], rcond=None)[0]
    u0, u1 = pix[:, 0].min(), pix[:, 0].max()
    r = cam.rays(np.array([u0, u1]), np.array([a * u0 + b, a * u1 + b]))
    n = np.cross(r[0], r[1])
    n = n / (np.linalg.norm(n) + 1e-12)
    return n, float(n @ cam.pos), float(np.abs(pix[:, 1] - (a * pix[:, 0] + b)).mean())


def _handle_mask(seg, rgb, region=None, self_mask=None, prompts=("basket handle", "handle")):
    res = seg.many(rgb, list(prompts), 0.2, 50)
    best = None
    for p in prompts:
        sc, ms = res[p]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            a = int(m.sum())
            if a < 80:
                continue
            if region is not None and (m & region).sum() < 0.7 * a:
                continue
            if best is None or s > best[0]:
                best = (float(s), m, p)
        if best is not None:
            break
    return best


def bar_two_views_job(hcam, hrgb, bmask, wcam, wrgb, wself, min_wrist_sam=0.6, head_prev=None, near=None):
    """The handle's top bar from the head image and a wrist image taken at the same moment (the wrist camera roughly level with the bar).
    - The head image's top edge of the handle (middle of the arch) back-projects to a plane through the head camera that contains the bar.
    - Every wrist pixel of the handle casts a ray; where the rays meet that plane, the highest points are the bar's top (pixels on the
      arch's legs land lower on the plane, so the top is the upper end of what the wrist sees). Nothing assumes how the wrist image is
      turned.
    - The bar's middle along its length: the arch's two ends in the head image, cast onto the vertical plane of the bar.
    -> (dict(x, y, z_top) or None, info)."""
    seg = SG.segmenter()
    region = None
    if bmask is not None:
        region = cv2.dilate(bmask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    hb = _handle_mask(seg, hrgb, region)
    shift = None
    if hb is None and head_prev is not None:
        # the arm hides the handle from the head camera now: the last head view of it that was clear, its plane moved along the belt
        # by the belt's travel since (head_prev = (mask, displacement (3,)))
        hb = (0.0, head_prev[0], "earlier view")
        shift = np.asarray(head_prev[1], dtype=np.float64)
    if hb is None:
        return None, {"why": "no handle in the head image"}
    wb = _handle_mask(seg, wrgb, None, wself)
    if wb is None:
        return None, {"why": "no handle in the wrist image"}
    info = {"head_sam": round(hb[0], 2), "wrist_sam": round(wb[0], 2), "head_view": "earlier" if shift is not None else "now"}
    if wb[0] < min_wrist_sam:
        return None, dict(info, why="weak handle in the wrist image")
    if on_border(wb[1], 3):
        # cut by the image's edge: only a cut on the side where the world's up points hides the top of the arch
        cut_up = True
        if near is not None:
            from .hull import up_cut

            cut_up = bool(up_cut(wcam, wb[1], np.asarray(near, dtype=np.float64)))
        info["wrist_cut"] = "up" if cut_up else "side"
        if cut_up:
            return None, dict(info, why="the handle runs out of the wrist image")
    hp = _edge_pixels(hb[1], 0.35, 0.65)
    if hp is None:
        return None, dict(info, why="head handle mask too small")
    n1, d1, r1 = _edge_plane(hcam, hp)
    if shift is not None:
        d1 = d1 + float(n1 @ shift)
    info["head_fit_px"] = round(r1, 1)
    vs, us = np.nonzero(wb[1])
    if len(vs) > 6000:
        sel = np.random.default_rng(0).choice(len(vs), 6000, replace=False)
        vs, us = vs[sel], us[sel]
    R = wcam.rays(us + 0.5, vs + 0.5)
    den = R @ n1
    ok = np.abs(den) > 1e-3
    t = (d1 - wcam.pos @ n1) / np.where(ok, den, 1.0)
    ok &= (t > 0.03) & (t < 1.5)
    P = wcam.pos[None] + R * t[:, None]
    P = P[ok]
    if len(P) < 30:
        return None, dict(info, why="wrist rays miss the head plane")
    z_top = float(np.percentile(P[:, 2], 98))
    top = P[P[:, 2] > z_top - 0.006]
    y = float(np.median(top[:, 1]))
    # the arch's ends in the head image (left and right extremes of its mask) on the bar's vertical plane y
    hv, hu = np.nonzero(hb[1])
    ends = []
    y0 = y - (float(shift[1]) if shift is not None else 0.0)  # the bar's plane when the head image was taken
    for sel in (hu <= np.percentile(hu, 2), hu >= np.percentile(hu, 98)):
        r = hcam.rays(hu[sel] + 0.5, hv[sel] + 0.5)
        tt = (y0 - hcam.pos[1]) / np.where(np.abs(r[:, 1]) > 1e-6, r[:, 1], 1e-6)
        ends.append(float(np.median((hcam.pos[None] + r * tt[:, None])[:, 0])))
    x = 0.5 * (ends[0] + ends[1]) + (float(shift[0]) if shift is not None else 0.0)
    out = {"x": x, "y": y, "z_top": z_top}
    info.update({k: round(v, 4) for k, v in out.items()}, n_top=int(len(top)), span=round(ends[1] - ends[0], 3))
    if not (TZ + 0.06 < z_top < TZ + 0.45):
        return None, dict(info, why="height out of range")
    return out, info


def held_basket_job(hcam, hrgb, robot, H, d, thick, half, rim_z=None):
    """The basket as it hangs now (a basket held by its bar can turn about the vertical in the fingers: a two-finger pinch is a hinge
    about its closing axis, so where it hangs is measured, not assumed). Its head-image mask cast onto the plane of its rim gives its
    outline seen from above; the outline's long axis is the basket's (the handle spans the short side), its centre the basket's. The free
    half's centre is a quarter of the length from the centre, on the side the fingers point to (d).
    -> (dict(free (2,), yaw_long, centre, size) or None, info)."""
    seg = SG.segmenter()
    res = seg.many(hrgb, ["basket"], 0.4, 1000)
    sc, ms = res["basket"]
    bmask = None
    for s_, m in zip(sc, ms):
        if s_ > 0.5 and m.sum() > 2500:
            bmask = m & ~robot if robot is not None else m
            break
    if bmask is None:
        return None, {"why": "no basket in the head image"}
    zr = float(rim_z) if rim_z is not None else float(H[2] - 0.09)
    vs, us = np.nonzero(bmask)
    P = hcam.to_plane(us + 0.5, vs + 0.5, zr)
    P = P[np.isfinite(P).all(1)][:, :2]
    if len(P) < 200:
        return None, {"why": "basket outline too small"}
    (cx, cy), (w, h), ang = cv2.minAreaRect((P * 1000).astype(np.float32))
    a = math.radians(ang)
    ax_w = np.array([math.cos(a), math.sin(a)])
    ax_h = np.array([-math.sin(a), math.cos(a)])
    L, W, ax = (w, h, ax_w) if w >= h else (h, w, ax_h)
    L, W = L / 1000.0, W / 1000.0
    c = np.array([cx, cy]) / 1000.0
    if ax @ np.asarray(d)[:2] < 0:
        ax = -ax
    free = c + ax * (0.25 * L)
    info = {"centre": np.round(c, 3).tolist(), "size": [round(L, 3), round(W, 3)], "long_dir": np.round(ax, 3).tolist(), "free": np.round(free, 3).tolist(),
            "hand_to_centre_mm": round(1000 * float(np.linalg.norm(c - np.asarray(H)[:2])), 1)}
    if not (0.15 < L < 0.6) or float(np.linalg.norm(c - np.asarray(H)[:2])) > 0.12:
        return None, dict(info, why="outline implausible for a basket held at the hand")
    return {"free": free, "yaw_long": float(math.atan2(ax[1], ax[0])), "centre": c, "size": (L, W)}, info
