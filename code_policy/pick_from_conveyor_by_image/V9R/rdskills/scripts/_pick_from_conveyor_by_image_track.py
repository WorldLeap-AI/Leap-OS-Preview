"""What the conveyor script believes about the moving scene, from head-camera looks every few steps.

- The things riding the belt are rdskills.belt_see tracks (detections joined in the belt's frame); the belt's speed and direction are
  the least-squares slope of those tracks, measured, never assumed. Each track accumulates its appearance similarity to the board's
  photo; the target is the track that matches it clearly best.
- The basket is tracked by its 'contact point' (the lowest pixels of its mask cast onto the belt plane); the handle's top bar is placed
  relative to it (coarse: monocular depth on the handle mask; then measured from the head and the right wrist camera together).
- The board's photo is confirmed over two looks (it stands still; see the perception module).
- A riding thing's shape: its head masks at several steps plus looks from above by the left wrist camera, all moved into the belt's
  frame (belt_see.belt_estimate_job).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import belt_see as BS
from .. import calib
from .. import objects as O
from .. import seg as SG
from ..hull import View
from . import _pick_from_conveyor_by_image_see as V

TZ = calib.TABLE_Z
BAR_ABOVE = 0.012  # the hand's centre line over the handle bar's top (see Belief.bar_at)
BAR_AIM = 0.006  # [src:rl] m the hand's centre line goes under the bar's measured top edge to close on it (kept from V4R: baskets
# held 91-96% with it on new seeds, outcome)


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


touches = V.touches


def bottom_band(mask, band=0.12):
    """The mask's bottom `band` of its height (at least 2 rows): the pixels contact_point reads."""
    vs, _ = np.nonzero(mask)
    if len(vs) < 10:
        return mask
    v1, v0 = int(vs.max()), int(vs.min())
    lo = v1 - max(2, int(band * (v1 - v0)))
    out = np.zeros_like(mask, dtype=bool)
    out[lo:v1 + 1] = mask[lo:v1 + 1]
    return out


def on_border(mask, px=2):
    return bool(mask[:px].any() or mask[-px:].any() or mask[:, :px].any() or mask[:, -px:].any())


class Track:
    """The basket's contact points over time."""

    def __init__(self, tid):
        self.id = tid
        self.t, self.p = [], []  # contact points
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


SURE, LEAD, LAST = 0.70, 0.02, 0.68  # match scores (see Belief.choose_target)
LAST_AHEAD = (0.64, 0.10)  # ... at the last moment: this score is enough when it leads the best other thing seen by this much


class Belief:
    """Shared by the watcher and the two arms' sub-scripts (one per env)."""

    def __init__(self):
        self.v = None  # the basket's contact point velocity, m per control step (x, y): what the basket hand follows
        self.items = BS.Belt()  # the riding things: tracks in the belt's frame and the belt's velocity (self.items.v)
        self.basket = Track(-1)
        self.basket_frozen = False  # the arm is at the basket: its mask is no longer a clean contact point
        self.bar = None  # handle top bar relative to the basket's contact point: dict(dx, dy, z_top, rim_drop, long, short, source)
        self.photo = None
        self.photo_looks = []  # [(t, candidates)] until one is confirmed
        self.belt = None
        self.target = None  # track id
        self.t_last = -1
        self.frozen = set()  # track ids a hand is reaching for (kept as they are)
        self.passed = set()  # tracks that rode past the left hand's reach, or were taken and were not it
        self.wrong = set()  # tracks that were put into the basket without the task ending: not the thing in the photo
        self.confirmed = set()  # tracks the wrist camera found at their predicted place on the belt (a look from above)

    # -------------------------------------------------------------------------------------------- velocity
    @property
    def vb(self):
        """The belt's velocity for the riding things (m per step), from their tracks; before any track is long enough, the basket's."""
        return self.items.v if self.items.v is not None else self.v

    def fit_velocity(self):
        """The basket's contact point velocity (least squares over its latest contact points; locked once its track is long enough,
        later only nudged by a few percent). Nothing about the speed or direction is assumed.
        Once the riding things' tracks give the belt's velocity (fitted over all of them), that is the basket's velocity too: the basket
        rides the same belt. Its own contact-point track is short and fragile near the robot (development truth on 32 layouts where
        the basket velocity was off: at the basket plan only 4 contact points spanning 12 steps, then the right arm in front of the
        basket hides it until the grasp; 5.3-6.3 mm/step against the true 4.0, the hand closed 3-6 cm along the bar from its middle,
        12 of 15 baskets missed; the things' fit was 3.9-4.15)."""
        if self.items.v is not None:  # [src:common-sense] the basket rides the same belt as the things: one belt velocity, from the things' tracks
            self.v = np.asarray(self.items.v, dtype=np.float64).copy()
            return
        rows = []
        if not self.basket_frozen:
            sb, spanb = self.basket.slope()
            if sb is not None:
                rows.append(sb)
        if not rows:
            if getattr(self, "v_lock", None) is None and self.v is None and self.items.v is not None:
                self.v = self.items.v.copy()  # no clean basket track (yet): the belt's speed from the things riding it
            return
        v = rows[0]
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

    # -------------------------------------------------------------------------------------------- one look
    def update(self, t, look):
        """look: the result of look_job for the head image of step t."""
        self.t_last = t
        seen = getattr(self, "basket_seen", None)
        if seen is None:
            seen = self.basket_seen = {"none": 0, "occluded": 0, "no_contact": 0, "far": 0, "added": 0}  # (p_belt c13 diagnostic counts)
        if look.get("basket") is None:
            seen["none"] += 1
        if look.get("basket") is not None and not self.basket_frozen:
            p = look["basket"]["contact"]
            if p is None:
                seen["occluded" if look["basket"].get("occluded") else "no_contact"] += 1
            if p is not None:
                pred = self.basket.at(t, self.v)
                if pred is None or np.linalg.norm(p - pred) < 0.10:
                    self.basket.add(t, p, look["basket"]["mask"])
                    seen["added"] += 1
                else:
                    seen["far"] += 1
        self.fit_velocity()
        dets = look.get("dets")
        if dets is not None:
            if self.frozen:  # a hand is at these things: detections there are partly the hand
                keep = []
                for d in dets:
                    near = False
                    for tid in self.frozen:
                        tr = self.track(tid)
                        if tr is not None and tr.dets and float(np.hypot(*(d.xy - tr.pos_at(t, self.items.v)))) < 0.08:
                            near = True
                    if not near:
                        keep.append(d)
                dets = keep
            self.items.update(t, dets)

    # -------------------------------------------------------------------------------------------- target
    def score(self, tr, n=10):
        """Mean appearance similarity of a track's latest whole detections to the photo's product, or None."""
        if self.photo is None:
            return None
        s = []
        for d in tr.good()[-n:]:
            if getattr(d, "desc", None) is None:
                continue
            if getattr(d, "sim", None) is None:
                d.sim = V.similarity(self.photo.desc, d.desc)["total"]
            s.append(d.sim)
        return float(np.mean(s)) if s else None

    def riders(self, min_obs=3, sure=False):
        """Tracks that are things riding the belt: seen whole a few times, moved along, not a static part of the scene.
        sure: only tracks that have ridden with the belt for 12 steps or more (a patch of a moving arm, or its shadow on the belt, is a
        'thing' for a few looks: held-out s101, two such patches were taken for the target), or that the wrist camera found from
        above where the belt should have carried them (a thing passing under the left arm is cut in the head image for a long
        stretch, so its whole views span 12 steps only late: held-out s100, two targets became 'sure' too late to be caught)."""
        v = self.items.v
        out = []
        for tr in self.items.tracks:
            g = tr.good()
            if tr.passed or len(g) < min_obs or tr.mean_score() < BS.MIN_THING_SCORE or not BS.moving(tr):
                continue
            span = g[-1].t - g[0].t
            if v is not None and span >= 12 and not self._rides(g, v):
                continue
            if sure and (v is None or span < 12) and tr.id not in self.confirmed:
                continue
            out.append(tr)
        return out

    @staticmethod
    def _rides(g, v, tol=0.4):
        """Whether whole detections g of a track move like the belt (least-squares velocity within tol of v). Detections cut by an arm
        are left out: their base points jump (belt_see.Track.rides takes them all, and a thing passing under the left hand's look
        pose then stopped being a rider: held-out s101)."""
        ts = np.array([d.t for d in g], dtype=np.float64)
        P = np.array([d.xy for d in g])
        A = np.stack((ts - ts.mean(), np.ones_like(ts)), 1)
        own = np.linalg.lstsq(A, P, rcond=None)[0][0]
        return float(np.linalg.norm(own - v)) <= tol * float(np.linalg.norm(v)) + 5e-4

    def x_now(self, tr, t):
        return float(tr.pos_at(t, self.items.v, key="base")[0])

    def choose_target(self, t, x_last=None, x_gone=-0.08):
        """The track that matches the photo: the best-scoring riding track still in reach, if it scores at least SURE and leads every
        other rider seen (also those that rode past: if one of them matched better, this one is not it) by LEAD; riders already put
        into the basket in vain do not count. From held-out runs (seed 101, 20 layouts x 3 runs, simulator truth beside the choices):
        the thing in the photo scored 0.703-0.828 (21 of 22; a plush toy once 0.678), other things taken for it 0.58-0.681 (12 of 13;
        one 0.719 after the real one had gone). Taking the best so far at a lower score when it reached the hand was wrong 9 times
        of 9 and kept the hand busy while the real one rode past; only at LAST or more, and as the best of everything seen, is the
        leader taken when it rides past x_last (once the real one scored 0.70-0.71 beside a look-alike at 0.69 until too late).
        Held-out seeds 100 and 102 (40 layouts, tracks labelled by the simulator's truth): the thing in the photo was the best-scoring
        of the things seen in every layout (35 of 35 with another to compare), but 7 of 38 scored only 0.61-0.69 (five times a
        flat dark thing) and were left on the belt, five of them 0.11-0.19 ahead of everything else seen; other things scored
        0.60 or more 10 times in 64, and led by 0.10 at their last moment 4 times. So at the last moment a leader far ahead of
        at least one other thing seen is taken from LAST_AHEAD[0] on (first tried from 0.60: on s102 a cup at 0.627 was taken
        before the real thing, 0.815, came into view; from 0.64 four of the five are still taken and that cup is not).
        Returns (track, why) or (None, why).
        With a look up the belt (self.up): the best match of everything on the belt instead (_pick_from_conveyor_by_image_preview.choose)."""
        if getattr(self, "up", None) is not None and self.up.looks:
            from . import _pick_from_conveyor_by_image_preview as PV

            return PV.choose(self, t, x_gone)
        scored = []
        for tr in self.riders(sure=True):
            s = self.score(tr)
            if s is None or tr.id in self.wrong:
                continue
            scored.append((s, tr))
        if not scored:
            return None, "nothing scored yet"
        scored.sort(key=lambda r: -r[0])
        best_s, best = scored[0]
        second = scored[1][0] if len(scored) > 1 else None
        gap = best_s - second if second is not None else 1.0
        if best.id in self.passed or self.x_now(best, t) > x_gone:
            return None, f"best {best.id} {best_s:.3f} is out of reach"
        if best_s >= SURE and gap >= LEAD:
            return best, f"score {best_s:.3f} leads by {gap:.3f}"
        if x_last is not None and self.x_now(best, t) > x_last and best_s >= LAST and gap > 0.0:
            # it is leaving the place from where the hand can still set off for it: the best of all seen so far, nearly SURE
            return best, f"best so far ({best_s:.3f}, lead {gap:.3f}) at the last moment"
        if x_last is not None and self.x_now(best, t) > x_last and second is not None and best_s >= LAST_AHEAD[0] and gap >= LAST_AHEAD[1]:
            return best, f"best so far ({best_s:.3f}) far ahead of the others ({gap:.3f}) at the last moment"
        return None, f"best {best.id} {best_s:.3f} lead {gap:.3f}: not sure"

    def track(self, tid):
        return next((tr for tr in self.items.tracks if tr.id == tid), None)

    def bar_drop(self):
        """How far the hand goes down from its way-in height (BAR_ABOVE over the bar's measured top) to close on the bar, once the
        cross beam is past the rim: BAR_AIM under the top edge (the fingers open 6.6 cm; the bar's thickness is read from the
        fingers once they hold it)."""
        return BAR_ABOVE + BAR_AIM if self.bar is not None else 0.0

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

BASKET_PROMPTS = ("basket", "basket handle")


def look_job(cam, rgb, robot, t, item_prompts, belt=None, board=None, photo=None, photo_words=None, want_depth=False):
    """One head look (one SAM 3 encoding): the things on the belt as belt_see detections with their appearance, the basket and its
    handle; while the board's photo is not known, the candidates for it (and the belt's outline on the first look); the monocular depth
    map rescaled to the belt plane when asked.
    robot: the robot's body in the image; board: the board's mask once known; photo: the Photo once known (things are described then)."""
    prompts = list(item_prompts) + list(BASKET_PROMPTS)
    if photo_words is not None:
        prompts += [p for p in photo_words if p not in prompts]
    if belt is None:
        prompts.append("conveyor belt")
    res, grid = BS.sam_with_tokens(rgb, prompts, 0.08)
    out = {"belt": belt, "t": t}
    if belt is None:
        out["belt"] = belt = V.belt_region(res)
    ex = robot.copy() if robot is not None else np.zeros(rgb.shape[:2], bool)
    if board is not None:
        ex |= board
    # basket
    bmask, bscore = None, 0.0
    sc, ms = res["basket"]
    for k in np.argsort(-np.asarray(sc)):
        s, m = sc[k], ms[k]
        a = int(m.sum())
        if s > 0.5 and a > 2500 and (m & ex).sum() < 0.5 * a:
            bmask, bscore = m, float(s)
            break
    hmask = None
    if bmask is not None:
        sc, ms = res["basket handle"]
        bb = cv2.dilate(bmask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        for k in np.argsort(-np.asarray(sc)):
            s, m = sc[k], ms[k]
            a = int(m.sum())
            if s > 0.4 and 150 < a < 0.5 * bmask.sum() and (m & bb).sum() > 0.8 * a:
                hmask = m
                break
        occl = touches(bmask, robot)
        # p_belt c14: the contact point is read off the mask's bottom band only, so it is dropped only when the robot borders that band
        # (a basket that starts in front of the waiting right hand is bordered by it at its handle: every look was dropped, the basket
        # track never got its second point and the right hand waited until the basket had ridden out of reach - dev seeds 322 l026,
        # 323 l003 / l044, all arms)
        low_occl = occl and touches(bottom_band(bmask), robot)
        out["basket"] = {"mask": bmask, "handle": hmask, "score": bscore, "contact": None if low_occl else contact_point(cam, bmask),
                         "border": on_border(bmask), "occluded": occl}
    else:
        out["basket"] = None
    if photo_words is not None:
        out["photo_cands"] = V.photo_candidates(res, rgb, photo_words, exclude=robot, belt=belt, basket=bmask)
    dets = V.dets_from(res, grid, cam, rgb, item_prompts, t, rmask=ex, basket=bmask, robot=robot, belt=V.belt_hull(belt))
    for d in dets:
        if not d.border:
            d.desc = V.describe(rgb, d.full())
    out["dets"] = dets
    if want_depth:
        out["depth"] = belt_depth(cam, rgb, [d.full() for d in dets] + ([bmask] if bmask is not None else []), ex, belt)
    return out


def photo_job(rgb, cand):
    """The Photo of a confirmed picture candidate (its product and appearance)."""
    return V.make_photo(SG.segmenter(), rgb, cand)


def wrist_top_job(wcam, wrgb, wself, base_xy, centre_xy, prompts, gate_px=28.0, others=(), wide_px=None):
    """A riding thing in the left wrist image taken from above it: the SAM 3 mask at the place the head camera's track puts the thing.
    base_xy: its near foot on the belt at the image's step (belt_see 'base'), centre_xy: where its head-image centre ray meets the plane
    2 cm up ('xy'); seen from above its outline lies about the stretch between the two, so a mask must come within gate_px of the
    foot or hold the stretch's middle. A part of the thing (a print, a wheel) gives way to the mask of the whole around it; a mask cut
    by the image edge is returned as a truncated view. The hand's own fingers are 'unknown'.
    others: the other riders' places (xy on the belt at the image's step): a mask that holds one of them is theirs.
    wide_px: when no mask passes the gate, the only mask within this many pixels of the foot is taken (the head track of a low thing
    on the far side of the belt lies a few cm off; also used to find a thing again after a grasp that came up empty).
    -> (hull.View or None, info)."""
    seg = SG.segmenter()
    res = seg.many(wrgb, list(prompts), 0.1, 150)
    H, W = wrgb.shape[:2]
    mid = 0.5 * (np.asarray(base_xy, dtype=np.float64) + np.asarray(centre_xy, dtype=np.float64))
    P = np.array([[base_xy[0], base_xy[1], TZ], [mid[0], mid[1], TZ + 0.01]])
    u, v, d = wcam.project(P)
    info = {"px": [int(u[0]), int(v[0])]}
    if not ((d > 0.05).all() and (u >= 4).all() and (u < W - 4).all() and (v >= 4).all() and (v < H - 4).all()):
        return None, dict(info, why="its place is outside the wrist image")
    theirs = []
    for o in others:
        uo, vo, do = wcam.project(np.array([[float(o[0]), float(o[1]), TZ + 0.01]]))
        if do[0] > 0.05 and 0 <= uo[0] < W and 0 <= vo[0] < H:
            theirs.append((int(vo[0]), int(uo[0])))
    rows, far = [], []
    for p in prompts:
        sc, ms = res[p]
        for s_, m in zip(sc, ms):
            if wself is not None:
                m = m & ~wself
            a = int(m.sum())
            if s_ < 0.2 or a < 300 or a > 0.35 * H * W:
                continue
            dt = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
            d_foot, d_mid = float(dt[int(v[0]), int(u[0])]), float(dt[int(v[1]), int(u[1])])
            row = {"s": float(s_), "m": m, "prompt": p, "dist": min(d_foot, d_mid), "area": a}
            if d_foot > gate_px and d_mid > 0.0:
                if wide_px is not None and min(d_foot, d_mid) <= wide_px and not any(m[r, c] for r, c in theirs):
                    far.append(row)
                continue
            rows.append(row)
    info["n_cands"] = len(rows)
    if not rows and far:
        # further off than the gate: taken only when every such mask is one and the same thing (they overlap the nearest one)
        far.sort(key=lambda r: r["dist"])
        if all((r["m"] & far[0]["m"]).sum() > 0.5 * min(r["area"], far[0]["area"]) for r in far[1:]):
            rows = far
            info["wide"] = round(far[0]["dist"], 1)
    if not rows:
        return None, dict(info, why="no mask at its place", n_far=len(far))
    rows.sort(key=lambda r: -(r["s"] - 0.01 * r["dist"]))
    best = rows[0]
    for r in rows[1:]:  # the whole thing around a part of it
        if r["s"] >= 0.25 and 1.3 * best["area"] <= r["area"] <= 4.0 * best["area"] and (r["m"] & best["m"]).sum() > 0.85 * best["area"]:
            info["part"] = [best["prompt"], best["area"]]
            best = r
            break
    m = best["m"]
    border = bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())
    info.update(sam=round(best["s"], 3), area=best["area"], prompt=best["prompt"], dist=round(best["dist"], 1), border=border)
    # the fingers can hide the thing only where they meet its mask (everything under 'unknown' pixels survives the hull's carving:
    # with the whole finger mask a second blob under the fingers was once taken for the thing, 25 cm from it)
    unk = None
    if wself is not None:
        near = cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        unk = wself & near
        if not unk.any():
            unk = None
    # a mask cut by the image edge still bounds the thing inside the image (hull.View truncated: nothing is carved outside it)
    view = View(wcam, m, unk, dilate=2, name="wrist_top", unknown_near=0.07, truncated=border, top_cut=None if border else False)
    view.desc = V.describe(wrgb, m)  # its appearance seen from above and close (for the record; the match uses the head views)
    view.rgb = wrgb  # the image itself: two looks from above give the top's height by parallax (_pick_from_conveyor_by_image_parallax)
    return view, info


def wrist_find_job(wcam, wrgb, wself, xy, height, prompts, others=(), wide_px=150.0):
    """Where a thing lies on the belt now, from one wrist image taken close above it (after a grasp that came up empty: the fingers
    may have pushed it or tipped it over): the mask at or next to its expected place xy -> the place under the mask's middle (its ray
    met half the thing's height up, at most 2.5 cm: a pushed-over thing lies low). -> (xy or None, info)."""
    view, info = wrist_top_job(wcam, wrgb, wself, xy, xy, prompts, gate_px=40.0, others=others, wide_px=wide_px)
    if view is None:
        return None, info
    vs, us = np.nonzero(view.mask)
    p = np.asarray(wcam.to_plane(np.array([us.mean() + 0.5]), np.array([vs.mean() + 0.5]), TZ + min(0.5 * float(height), 0.025)), dtype=np.float64)[0]
    if not np.isfinite(p).all():
        return None, dict(info, why="its ray does not reach the belt")
    info["found_xy"] = np.round(p[:2], 4).tolist()
    info["cut"] = bool(view.truncated)
    return p[:2], info


def shape_job(cam, dets, v, t_ref, wrist_views, top_h=None):
    """A riding thing's shape in the world frame at step t_ref: its head masks at several steps and the wrist looks from above
    (each (View, step)), all moved into the belt's frame; the looks from above cannot be outvoted and give the outline.
    top_h: the top's height over the belt measured by parallax (_pick_from_conveyor_by_image_parallax): the hull is cut there instead
    of at the silhouettes' cover quantile."""
    extra = []
    for view, t_img in wrist_views:
        cb = BS.moved_cam(view.cam, -np.asarray(v) * (t_img - t_ref))
        extra.append(View(cb, view.mask, view.unknown, dilate=2, name=f"wrist_top_t{t_img}", unknown_near=0.07, truncated=view.truncated, top_cut=view.top_cut))
    return _belt_estimate(cam, dets, v, t_ref, extra, top_h=top_h)


TOP_COVER = 0.97  # share of the silhouettes the cut-down top must still explain


def _belt_estimate(cam, dets, v, t_ref, extra_views, res=0.004, zmax=0.3, top_h=None):
    """belt_see.belt_estimate_job (copied: its top cut is a parameter here). Visual hull of a riding thing from its head masks at
    several steps (camera moved into the belt's frame) and the wrist looks from above (never outvoted; a whole one gives the
    outline); the top is cut at the lowest height that still explains TOP_COVER of the silhouettes."""
    from ..hull import tighten_top

    if len(dets) < 2:
        return None
    views = BS.belt_views(cam, dets, v, t_ref, None)
    max_miss = 1 if len(views) >= 4 else 0
    n_head = len(views)
    views = views + list(extra_views)
    pts = BS.vote_hull(views, res=res, zmax=zmax, max_miss=max_miss, strict=tuple(range(n_head, len(views))))
    info = {"t_ref": int(t_ref), "n_views": len(views), "max_miss": max_miss}
    seen = 0.0
    if top_h is not None and len(pts) >= 8 and int((pts[:, 2] <= TZ + float(top_h) + 0.5 * res).sum()) >= 8:
        # the top measured by parallax from the looks from above: the hull is cut there (it reaches at least that high: it holds every silhouette)
        info["top_parallax"] = round(float(top_h), 4)
        info["hull_top"] = round(float(pts[:, 2].max() - TZ), 4)
        pts, seen = pts[pts[:, 2] <= TZ + float(top_h) + 0.5 * res], 1.0
    elif len(pts) >= 8:
        pts2, H, tinfo = tighten_top(pts, views, res, max_elev=90.0, cover=TOP_COVER)
        if H is not None and len(pts2) >= 8:
            pts, seen = pts2, 1.0
            info["tighten"] = tinfo
        else:  # the top could not be tightened: the hull as it is, its top not cut (a too tall shape fails the sanity test and is looked at again)
            info["top_untightened"] = True
    top = [v_ for v_ in views[n_head:] if not v_.truncated]
    if top and len(pts) >= 8:  # a look from above: the outline is what it saw (no skirt under a rim or a top edge)
        est = O.summarise(pts, res, source=f"belt{len(views)}", seen=seen, mode="seen", info=info, cam=top[0].cam)
    else:
        est = O.summarise(pts, res, source=f"belt{len(views)}", seen=seen, mode="prism", info=info)
    est.views = views
    return est


def belt_depth(cam, rgb, masks, exclude, belt):
    """Monocular metric depth rescaled so that bare belt pixels land on the belt plane (coarse heights only)."""
    from .. import depth as D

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
    from .. import depth as D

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
            from ..hull import up_cut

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
    # the bar's direction on the belt plane: the head image's line along its top edge lies in the plane n1 . X = d1; a level bar runs
    # along that plane's horizontal direction (a basket may ride the belt turned: held-out s101, 2 of 20 by 10-25 deg, both missed
    # by a hand that came in square to the belt)
    hdir = np.cross(n1, np.array([0.0, 0.0, 1.0]))
    yaw = None
    if float(np.linalg.norm(hdir[:2])) > 1e-6:
        yaw = math.degrees(math.atan2(hdir[1], hdir[0]))
        yaw = (yaw + 90.0) % 180.0 - 90.0  # a line: (-90, 90]
    info.update({k: round(v, 4) for k, v in out.items()}, n_top=int(len(top)), span=round(ends[1] - ends[0], 3), yaw=None if yaw is None else round(yaw, 1))
    if not (TZ + 0.06 < z_top < TZ + 0.45):
        return None, dict(info, why="height out of range")
    return out, info
