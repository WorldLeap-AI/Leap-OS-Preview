"""Seeing things that ride a moving surface (a conveyor belt) with the head camera: detection, tracking in the belt's own frame, the
belt's velocity measured from the tracks, appearance descriptors for remembering one thing and recognising it later, and the
visual hull of a moving thing from head images taken at different times (in the belt frame the head camera is a moving camera,
so one fixed camera gives many viewpoints).

Inputs: head RGB, the robot model (self mask), the camera calibration and the calibrated work-surface height. Generic SAM 3 prompts
come from the instruction's own words (the surface it names). Nothing here knows an asset, a layout or the belt's speed: the speed
and direction are measured from the tracks. Written for match_and_pick_from_conveyor (proposed as a shared skill, requests/).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2

import numpy as np
import torch

from .. import calib, objects as O, seg as SG
from ..cameras import Cam
from ..hull import View

TZ = calib.TABLE_Z
SURFACE_XY = calib.TABLE_XY  # the calibrated work surface in front of the robot (loose)
MIN_AREA, MAX_AREA = 40, 15000  # px; a thing on the belt is never a quarter of the image (the belt itself is)
MIN_SCORE = 0.2
MAX_SELF = 0.25  # a mask this much on the robot's own body (robot model) is the robot
MIN_THING_SCORE = 0.45  # a track whose SAM scores average below this is not taken for a thing (held-out: things 0.8+, the belt's frame and edges 0.1-0.46)


def surface_prompts(surface):
    """SAM 3 prompts for 'a thing on <surface>' from the instruction's word for the surface ('conveyor' -> conveyor belt)."""
    w = " ".join(str(surface).lower().split()) or "table"
    words = [w]
    if w.startswith("conveyor") and "belt" not in w:
        words.append(w + " belt")
    out = []
    for s in words[::-1]:
        out.append(f"item on {s}")
    out.append(f"object on the {w}")
    out.append("object")
    return out


class _Emb:
    """Stands in for the text-embedding output SAM 3's forward expects (pooler_output only)."""

    def __init__(self, x):
        self.pooler_output = x


@torch.no_grad()
def sam_with_tokens(rgb, prompts, threshold=0.08):
    """SAM 3 on one image for several prompts with one image encoding; also returns the encoder's token grid (Hg, Wg, C) for
    appearance descriptors (generic pretrained features pooled over a mask). -> ({prompt: (scores, masks)}, grid)."""
    seg = SG.segmenter()
    out = {}
    with seg.lock:
        inputs = seg.proc(images=rgb, return_tensors="pt").to(seg.dev)
        vis = seg.model.get_vision_features(pixel_values=inputs["pixel_values"])
        for text in prompts:
            tf = seg.text_features(text)
            t = seg.proc(text=text, return_tensors="pt").to(seg.dev)
            o = seg.model(vision_embeds=vis, text_embeds=tf if hasattr(tf, "pooler_output") else _Emb(tf), attention_mask=t.get("attention_mask"))
            r = seg.proc.post_process_instance_segmentation(o, threshold=threshold, mask_threshold=0.5, target_sizes=[rgb.shape[:2]])[0]
            out[text] = (r["scores"].float().cpu().numpy(), r["masks"].cpu().numpy().astype(bool))
        tok = vis.last_hidden_state[0].float()
    n = int(round(tok.shape[0] ** 0.5))
    grid = tok[: n * n].view(n, n, -1).cpu().numpy()
    return out, grid


def lab_hist(rgb, m, bins=(6, 10, 10)):
    """Normalised Lab colour histogram of the masked pixels (eroded by a pixel: edges mix with the belt)."""
    me = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if me.sum() < 15:
        me = m
    if me.sum() < 5:
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)
    h, _ = np.histogramdd(lab[me].astype(np.float32), bins=bins, range=((0, 256), (0, 256), (0, 256)))
    h = cv2.GaussianBlur(h.astype(np.float32).reshape(bins[0], -1), (3, 3), 0).reshape(bins)  # soft binning (lighting shifts)
    return (h / max(1e-9, h.sum())).astype(np.float32)


def pooled(grid, m):
    """Mean of the encoder tokens under the mask (mask shrunk to the token grid), unit length."""
    g = cv2.resize(m.astype(np.float32), (grid.shape[1], grid.shape[0]), interpolation=cv2.INTER_AREA)
    if g.sum() < 1e-3:
        return None
    f = (grid * g[..., None]).sum((0, 1)) / g.sum()
    n = np.linalg.norm(f)
    return (f / n).astype(np.float32) if n > 0 else None


@dataclass
class Det:
    """One thing in one head image."""

    t: int
    score: float
    box: tuple  # (v0, v1, u0, u1) of the mask's bounding box
    crop: np.ndarray  # mask inside the box
    xy: np.ndarray  # where the mask's centre ray meets the plane TZ + 2 cm (coarse)
    base: np.ndarray  # mid-point of the mask's lowest image rows on the surface plane (the near foot of the thing: on the surface)
    area: int
    border: bool
    lab: np.ndarray | None = None
    feat: np.ndarray | None = None
    hsv: tuple | None = None
    prompt: str = ""

    def full(self, shape=calib.IMAGE_SHAPE):
        m = np.zeros(shape, bool)
        v0, v1, u0, u1 = self.box
        m[v0:v1, u0:u1] = self.crop
        return m


def _base_point(cam, m, rows=4):
    vs, us = np.nonzero(m)
    vmax = vs.max()
    sel = vs >= vmax - rows
    u = float(np.median(us[sel])) + 0.5
    p = cam.to_plane(np.array([u]), np.array([float(vmax) + 0.5]), TZ)[0]
    return p[:2]


PART_TOUCH = int(15)  # [src:hand-set] (conveyor_rl V3Rc1; dev set 910 frames with truth: 78 % of part pairs joined, no different things) px: the two masks lie against each other over at least this many pixels
PART_IN = float(0.5)  # [src:hand-set] (conveyor_rl V3Rc1) share of the upper mask's lowest rows that lie inside the lower mask
PART_DEPTH = float(0.7)  # [src:hand-set] (conveyor_rl V3Rc1) ... and no higher than this share of the lower mask's height above its bottom


def stands_in(a, b, touch=None, share=None, depth=None):
    """Whether the higher of two masks stands in the lower one (its lowest rows lie inside the lower mask, below the lower mask's
    top edge): a figure on its own base. A thing behind another one is cut along the front one's top edge instead (its lowest
    rows lie on that edge, at the top of the front mask), and things side by side on the belt end on the belt, outside each other."""
    touch = PART_TOUCH if touch is None else touch
    share = PART_IN if share is None else share
    depth = PART_DEPTH if depth is None else depth
    k = np.ones((5, 5), np.uint8)
    if int((cv2.dilate(a.astype(np.uint8), k).astype(bool) & b).sum()) < touch:
        return False
    (va, ua), (vb, ub) = np.nonzero(a), np.nonzero(b)
    (vu, uu), (vl, ul), low = ((va, ua), (vb, ub), b) if va.mean() < vb.mean() else ((vb, ub), (va, ua), a)
    bot = vu >= vu.max() - 3
    inside = float(cv2.dilate(low.astype(np.uint8), k).astype(bool)[vu[bot], uu[bot]].mean())
    up = float(vl.max() - vu.max()) / max(1.0, float(vl.max() - vl.min()))
    return inside >= share and up <= depth


def join_parts(cands):
    """De-duplicated candidates [(score, mask, text, point)], best first -> the same with the parts of one thing joined.
    SAM 3 gives a thing that stands on its own base (a figure on a round stand) as two masks, each a good 'object', and they overlap
    too little to be de-duplicated; the track then follows the base and the shape comes out as high as the base. Two kept masks of
    which one stands in the other (stands_in) are one thing: their union, with the better score and prompt (the point on the surface
    is found again by the caller). Dev set 910, frames along the pass with simulator truth: 78 % of the part pairs are joined;
    pairs of different things that touch in the image (one behind the other, side by side) are not."""
    if PART_TOUCH <= 0 or len(cands) < 2:
        return list(cands), 0
    n = len(cands)
    lab = list(range(n))

    def find(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]
            i = lab[i]
        return i

    boxes = []
    for c in cands:
        vs, us = np.nonzero(c[1])
        boxes.append((vs.min() - 3, vs.max() + 3, us.min() - 3, us.max() + 3))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            if a[0] > b[1] or b[0] > a[1] or a[2] > b[3] or b[2] > a[3]:
                continue
            if stands_in(cands[i][1], cands[j][1]):
                lab[find(j)] = find(i)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out, joined = [], 0
    for g in groups.values():
        if len(g) == 1:
            out.append(cands[g[0]])
            continue
        joined += 1
        best = min(g)  # (best first: the lowest index has the best score)
        m = np.any([cands[i][1] for i in g], 0)
        out.append((cands[best][0], m, cands[best][2], None))
    out.sort(key=lambda c: -c[0])
    return out, joined


def detect_job(cam: Cam, rgb, rmask, prompts, t, weights=None, threshold=0.08):
    """Everything on the work surface in one head image: [Det], best first, de-duplicated; the robot's own body masked out."""
    res, grid = sam_with_tokens(rgb, prompts, threshold)
    cands = []
    for k, text in enumerate(prompts):
        sc, ms = res[text]
        w = 1.0 if weights is None else weights[k]
        for s, m in zip(sc, ms):
            if float(s) * w < MIN_SCORE:
                continue
            if rmask is not None:
                a0 = int(m.sum())
                m = m & ~rmask
                if m.sum() < (1.0 - MAX_SELF) * a0:  # mostly the robot or its camera stand
                    continue
            a = int(m.sum())
            if a < MIN_AREA or a > MAX_AREA:
                continue
            m = SG.refine_mask(m, open_px=1)
            if m.sum() < MIN_AREA:
                continue
            ok, p = SG.on_table(cam, m, z=TZ + 0.02, xy=SURFACE_XY)
            if not ok:
                continue
            cands.append((float(s) * w, m, text, p))
    cands.sort(key=lambda c: -c[0])
    out = []
    kept, _ = join_parts(SG.dedup(cands, overlap=0.6))
    for s, m, text, p in kept:
        if p is None:  # parts joined: where the whole mask's centre ray meets the surface
            ok, p = SG.on_table(cam, m, z=TZ + 0.02, xy=SURFACE_XY)
            if not ok:
                continue
        vs, us = np.nonzero(m)
        v0, v1, u0, u1 = int(vs.min()), int(vs.max()) + 1, int(us.min()), int(us.max()) + 1
        border = bool(v0 <= 1 or u0 <= 1 or v1 >= m.shape[0] - 1 or u1 >= m.shape[1] - 1)
        d = Det(t, s, (v0, v1, u0, u1), m[v0:v1, u0:u1].copy(), np.asarray(p[:2]), _base_point(cam, m), int(m.sum()), border, prompt=text)
        d.lab = lab_hist(rgb, m)
        d.feat = pooled(grid, m)
        d.hsv = SG.median_hsv(rgb, m)
        out.append(d)
    return out


# ---------------------------------------------------------------------- tracks in the belt frame


@dataclass
class Track:
    id: int
    dets: list = field(default_factory=list)
    misses: int = 0
    passed: bool = False  # gone past the robot / out of view for good
    info: dict = field(default_factory=dict)

    @property
    def last(self):
        return self.dets[-1]

    def good(self, max_n=None):
        """Detections whose mask is not cut by the image border (the whole thing seen)."""
        g = [d for d in self.dets if not d.border]
        return g if max_n is None else g[-max_n:]

    def span(self):
        return self.dets[-1].t - self.dets[0].t if self.dets else 0

    def mean_score(self):
        return float(np.mean([d.score for d in self.dets])) if self.dets else 0.0

    def own_velocity(self, n=4, key="base"):
        """This track's own velocity from its latest n detections (m/step), None with fewer than two."""
        ds = self.dets[-n:]
        if len(ds) < 2 or ds[-1].t == ds[0].t:
            return None
        ts = np.array([d.t for d in ds], dtype=np.float64)
        P = np.array([getattr(d, key) for d in ds])
        A = np.stack((ts - ts.mean(), np.ones_like(ts)), 1)
        sol, *_ = np.linalg.lstsq(A, P, rcond=None)
        return sol[0]

    def pos_at(self, t, v, key="xy"):
        """Predicted surface position at step t from the latest detections and the belt velocity v (m/step); before the belt's
        velocity is known, from the track's own motion."""
        if v is None:
            v = self.own_velocity(key=key)
        ds = self.dets[-4:]
        P = np.array([getattr(d, key) - (v if v is not None else 0.0) * d.t for d in ds])
        p0 = np.median(P, 0)
        return p0 + (v if v is not None else 0.0) * t

    def belt_pos(self, v, key="base"):
        """Where the thing sits on the belt: its surface position carried back to step 0 along the belt (median over detections)."""
        ds = self.good() or self.dets
        return np.median(np.array([getattr(d, key) - v * d.t for d in ds]), 0)

    def rides(self, v, min_span=12, tol=0.35):
        """Moves like the belt: its own velocity over its whole life within tol (relative) of the belt's."""
        if v is None or self.span() < min_span:
            return False
        own = self.own_velocity(n=len(self.dets))
        sp = float(np.linalg.norm(v))
        return own is not None and float(np.linalg.norm(own - v)) <= tol * sp

    def appearance(self, n=12):
        """Mean colour histogram and mean pooled feature over the latest good detections (fallback: any)."""
        ds = self.good(n) or self.dets[-n:]
        labs = [d.lab for d in ds if d.lab is not None]
        feats = [d.feat for d in ds if d.feat is not None]
        lab = np.mean(labs, 0) if labs else None
        f = None
        if feats:
            f = np.mean(feats, 0)
            f = f / max(1e-9, np.linalg.norm(f))
        return lab, f


def _wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def moving(tr, min_move=0.015):
    """Whether a track has moved on the surface (things riding the belt move; a shadow or a fixed part of the scene does not)."""
    if len(tr.dets) < 2:
        return False
    return float(np.hypot(*(tr.dets[-1].base - tr.dets[0].base))) >= min_move


class Belt:
    """Tracks of the things on the moving surface and its velocity (m/step in the surface plane), all from head detections."""

    GATE = 0.07  # m: a detection joins the track predicted within this
    GATE_NOV = 0.05

    def __init__(self):
        self.tracks: list[Track] = []
        self.v = None
        self.v_info = {}
        self._next = 0

    def update(self, t, dets):
        live = [tr for tr in self.tracks if not tr.passed]
        pred = [(tr, tr.pos_at(t, self.v)) for tr in live]
        pairs = []
        for di, d in enumerate(dets):
            for tr, p in pred:
                dist = float(np.hypot(*(d.xy - p)))
                if dist < (self.GATE if self.v is not None else self.GATE_NOV):
                    pairs.append((dist, di, tr))
        pairs.sort(key=lambda x: x[0])
        used_d, used_t = set(), set()
        for dist, di, tr in pairs:
            if di in used_d or tr.id in used_t:
                continue
            used_d.add(di)
            used_t.add(tr.id)
            tr.dets.append(dets[di])
            tr.misses = 0
        for tr in live:
            if tr.id not in used_t:
                tr.misses += 1
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks.append(Track(self._next, [d]))
                self._next += 1
        self.fit_velocity()
        self.merge()

    def merge(self, near=0.045, min_age=8):
        """Tracks of the same thing (a gap in the detections, a jump of the mask) sit at the same place on the belt: once the belt's
        velocity is known, a younger track whose belt position is within `near` of an older one's, with no detections at the same
        steps, is folded into the older one."""
        if self.v is None:
            return
        live = [tr for tr in self.tracks if not tr.passed and len(tr.dets) >= 1]
        gone = set()
        for i, a in enumerate(live):
            if a.id in gone:
                continue
            pa = a.belt_pos(self.v)
            for b in live[i + 1:]:
                if b.id in gone or b.dets[-1].t - b.dets[0].t < 0 or (self.dets_age(b) < min_age and len(b.dets) < 2):
                    continue
                if float(np.hypot(*(b.belt_pos(self.v) - pa))) > near:
                    continue
                ta, tb = {d.t for d in a.dets}, {d.t for d in b.dets}
                if len(ta & tb) > 1:
                    continue
                keep, drop = (a, b) if a.dets[0].t <= b.dets[0].t else (b, a)
                keep.dets = sorted(keep.dets + [d for d in drop.dets if d.t not in {x.t for x in keep.dets}], key=lambda d: d.t)
                drop.passed = True
                drop.info["merged_into"] = keep.id
                gone.add(drop.id)
                if drop is a:
                    break

    @staticmethod
    def dets_age(tr):
        return tr.dets[-1].t - tr.dets[0].t

    def fit_velocity(self, min_span=16, min_n=3, min_move=0.04):
        """Belt velocity: least-squares slope of each track's surface position over time (the near foot 'base' and the centre ray
        'xy' both) for tracks that ride steadily along a line (moved at least min_move, residual under a fifth of that), weighted by
        their number of detections, combined as the inliers around the weighted median. Only detections whose whole mask was seen."""
        rows = []
        for tr in self.tracks:
            g = [d for d in tr.dets if not d.border]
            if len(g) < min_n or g[-1].t - g[0].t < min_span or not moving(tr, min_move):
                continue
            ts = np.array([d.t for d in g], dtype=np.float64)
            for key in ("xy", "base"):
                P = np.array([getattr(d, key) for d in g])
                A = np.stack((ts - ts.mean(), np.ones_like(ts)), 1)
                sol, *_ = np.linalg.lstsq(A, P, rcond=None)
                res = P - A @ sol
                rms = float(np.sqrt((res ** 2).sum(1).mean()))
                disp = float(np.linalg.norm(sol[0])) * float(np.ptp(ts))
                if disp < min_move or rms > 0.2 * disp:  # not a steady straight ride (a static thing that jumps now and then)
                    continue
                rows.append((sol[0], float(len(g)), tr.id, key, rms))
        if not rows:
            return self.v
        V = np.array([r[0] for r in rows])
        W = np.array([r[1] for r in rows])
        med = np.array([_wmedian(V[:, k], W) for k in range(2)])
        keep = np.linalg.norm(V - med, axis=1) < max(0.0006, 0.25 * float(np.linalg.norm(med)))
        if keep.sum() == 0:
            keep[:] = True
        self.v = (V[keep] * W[keep, None]).sum(0) / W[keep].sum()
        self.v_info = {"n": int(keep.sum()), "tracks": sorted({r[2] for r, k in zip(rows, keep) if k})}
        return self.v

    def direction(self):
        if self.v is None or np.linalg.norm(self.v) < 1e-5:
            return None
        return self.v / np.linalg.norm(self.v)


# ---------------------------------------------------------------------- appearance match


def bhattacharyya(h1, h2):
    if h1 is None or h2 is None:
        return 0.0
    return float(np.sqrt(np.clip(h1, 0, None) * np.clip(h2, 0, None)).sum())


def match_score(mem, cand, w_col=0.5, w_feat=0.5):
    """How much a track looks like the remembered thing, 0..1 (colour histogram overlap and pooled-feature cosine)."""
    (l1, f1), (l2, f2) = mem, cand
    col = bhattacharyya(l1, l2)
    cos = float(f1 @ f2) if f1 is not None and f2 is not None else 0.0
    return w_col * col + w_feat * max(0.0, cos), {"col": round(col, 3), "cos": round(cos, 3)}


# ---------------------------------------------------------------------- shape of a moving thing


def moved_cam(cam: Cam, shift_xy):
    """The same camera translated by shift_xy in the surface plane (its pose in a frame that moves with the belt)."""
    E = cam.E.copy()
    E[0, 3] += shift_xy[0]
    E[1, 3] += shift_xy[1]
    return Cam(cam.K, E, (cam.H, cam.W), name=cam.name)


def belt_views(cam: Cam, dets, v, t_ref, others=None):
    """hull.View list for detections of one thing at different steps, with the head camera moved into the belt frame aligned with
    the world at step t_ref (a thing at rest on the belt is static there). others: {t: [masks of other things in that image]} that
    can hide this one (they are marked unknown when they stand nearer to the camera)."""
    views = []
    for d in dets:
        c = moved_cam(cam, -np.asarray(v) * (d.t - t_ref))
        m = d.full()
        unk = None
        if others and d.t in others:
            unk = O.occluders(c, [(1.0, om) for om in others[d.t]], m)
        views.append(View(c, m, unk, dilate=1, name=f"head_t{d.t}"))
    return views


def vote_hull(views, res=0.004, zmax=0.3, max_miss=1, table_z=TZ, pad=0.03, strict=()):
    """A visual hull that tolerates a bad silhouette: a voxel stays if at most `max_miss` of the views that see it put it outside
    their (dilated) mask. SAM sometimes cuts a thing short in one image (a dark end on the dark belt, the image edge): with the strict
    hull that one view carves away the real part (held-out s110: a phone and a plate came out half as wide). The bounds are the
    views' cone boxes intersected, leaving out the max_miss tightest on each side. strict: indices of views that cannot be outvoted.
    -> (N, 3) voxel centres, the largest connected part that touches the surface."""
    from scipy import ndimage

    from ..hull import cone_bounds, dil

    boxes = [cone_bounds(v, zmax=zmax, pad=pad, table_z=table_z) for v in views]
    LO = np.sort(np.array([b[0] for b in boxes]), 0)
    HI = np.sort(np.array([b[1] for b in boxes]), 0)
    k = min(max_miss, len(views) - 1)
    lo, hi = LO[len(views) - 1 - k], HI[k]
    if np.any(hi <= lo):
        return np.zeros((0, 3))
    xs = np.arange(lo[0] + res / 2, hi[0], res)
    ys = np.arange(lo[1] + res / 2, hi[1], res)
    zs = np.arange(table_z + res / 2, table_z + zmax, res)
    if len(xs) * len(ys) * len(zs) > 3_000_000:
        return np.zeros((0, 3))
    P = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    miss = np.zeros(len(P), np.int32)
    hard = np.zeros(len(P), bool)
    for vi, v in enumerate(views):
        m = dil(v.mask, v.dilate)
        if v.unknown is not None:
            m = m | v.unknown
        u, w, d = v.cam.project(P)
        ok = (d > 0.02) & (u >= 0) & (u < m.shape[1]) & (w >= 0) & (w < m.shape[0])
        out = np.zeros(len(P), bool)
        out[ok] = ~m[w[ok].astype(int), u[ok].astype(int)]
        if vi in strict:  # a view that cannot be outvoted (a close look from above)
            hard |= out
        else:
            miss += out
    keep = (miss <= k) & ~hard
    grid = keep.reshape(len(xs), len(ys), len(zs))
    lab, n = ndimage.label(grid)
    if n == 0:
        return np.zeros((0, 3))
    on_table = np.unique(lab[:, :, 0][lab[:, :, 0] > 0])
    sizes = ndimage.sum(grid, lab, index=np.arange(1, n + 1))
    cand = on_table if len(on_table) else np.arange(1, n + 1)
    best = cand[np.argmax(sizes[cand - 1])]
    return P[(lab == best).reshape(-1)]


def belt_estimate_job(cam: Cam, dets, v, t_ref, others=None, res=0.004, guess_height=0.06, zmax=0.3, max_miss=None, extra_views=()):
    """Visual hull of a thing riding the belt from its head masks at several steps (the camera moved into the belt frame); the
    estimate is in the world frame at step t_ref. Views spread along the belt see the thing from different azimuths, which bounds
    its footprint; the top is cut at the lowest height that still explains the silhouettes (hull.tighten_top: the views at the two
    ends of the belt look at it from ~40 deg, which bounds the top). One bad head silhouette is outvoted (vote_hull).
    extra_views: wrist views already moved into the same belt frame (e.g. a look from above at the hover pose); they are never outvoted
    and a steep one gives the outline.
    -> objects.Estimate (or None)."""
    from ..hull import tighten_top

    if len(dets) < 2:
        return None
    views = belt_views(cam, dets, v, t_ref, others)
    if max_miss is None:
        max_miss = 1 if len(views) >= 4 else 0
    n_head = len(views)
    views = views + list(extra_views)
    pts = vote_hull(views, res=res, zmax=zmax, max_miss=max_miss, strict=tuple(range(n_head, len(views))))
    info = {"t_ref": int(t_ref), "n_views": len(views), "max_miss": max_miss}
    seen = 0.0
    if len(pts) >= 8:
        pts2, H, tinfo = tighten_top(pts, views, res, max_elev=90.0, cover=0.97)
        if H is not None and len(pts2) >= 8:
            pts, seen = pts2, 1.0
            info["tighten"] = tinfo
        else:
            pts = pts[pts[:, 2] <= TZ + guess_height]
            info["height_guess"] = guess_height
    top = [v_ for v_ in views[n_head:] if not v_.truncated]
    if top and len(pts) >= 8:  # a look from above: the outline is what it saw (no skirt under a rim or a top edge)
        est = O.summarise(pts, res, source=f"belt{len(views)}", seen=seen, mode="seen", info=info, cam=top[0].cam)
    else:
        est = O.summarise(pts, res, source=f"belt{len(views)}", seen=seen, mode="prism", info=info)
    est.views = views
    return est


WHOLE_FRAC = float(0.6)  # [src:hand-set] (conveyor_rl V3Rc1) a view whose mask is lower in the image than this share of the tall ones shows a part


def whole_views(dets, frac=None):
    """The detections of a track that show the whole thing: a look in which only a part was found (the base of a figure, the low
    half of a tall thing) has a mask much lower in the image than the others. The mask's height in the image changes little along
    the belt (the camera looks down from the front), so views lower than `frac` of the third-tallest whole view are left out; all are
    kept when fewer than three are tall (nothing to compare with)."""
    frac = WHOLE_FRAC if frac is None else frac
    g = [d for d in dets if not d.border]
    if frac <= 0 or len(g) < 4:
        return list(dets)
    h = sorted((d.box[1] - d.box[0] for d in g), reverse=True)
    ref = h[2]
    keep = [d for d in dets if d.border or (d.box[1] - d.box[0]) >= frac * ref]
    return keep if len([d for d in keep if not d.border]) >= 2 else list(dets)


def pick_views(dets, n=6, min_gap=6):
    """Up to n detections spread over the track (whole masks only), the newest kept."""
    g = [d for d in dets if not d.border]
    if len(g) <= n:
        return g
    out = [g[-1]]
    for d in reversed(g[:-1]):
        if len(out) >= n:
            break
        if out[-1].t - d.t >= min_gap:
            out.append(d)
    idx = np.linspace(0, len(g) - 1, n).round().astype(int)
    spread = [g[i] for i in sorted(set(idx))]
    return spread if spread[-1].t - spread[0].t > out[0].t - out[-1].t else out[::-1]


# ---------------------------------------------------------------------- which track is what


def memory_track(belt, t_first=30):
    """The first thing on the belt: of the tracks seen in the first t_first steps that ride with the belt, the most downstream one."""
    d = belt.direction()
    if d is None:
        return None
    firsts = [tr for tr in belt.tracks if not tr.passed and tr.dets[0].t <= t_first and tr.rides(belt.v) and len(tr.good()) >= 3
              and tr.mean_score() >= MIN_THING_SCORE]
    if not firsts:
        return None
    return max(firsts, key=lambda tr: float(tr.belt_pos(belt.v) @ d))


def candidate_tracks(belt, mem, behind=0.05, min_dets=2):
    """Things that come after the first one: tracks that sit upstream of it on the belt (by at least `behind`) and ride with the
    belt (a track too short to tell is kept). Fragments of the first thing's own track sit where it sits and are left out."""
    d = belt.direction()
    if d is None or mem is None:
        return []
    x_mem = float(mem.belt_pos(belt.v) @ d)
    out = []
    for tr in belt.tracks:
        if tr is mem or tr.passed or len(tr.good()) < min_dets or tr.mean_score() < MIN_THING_SCORE:
            continue  # (a track seen only cut by the image edge is not a whole thing: fragments of the first one leaving the view)
        if float(tr.belt_pos(belt.v) @ d) > x_mem - behind:
            continue
        if tr.span() >= 12 and not tr.rides(belt.v):
            continue
        out.append(tr)
    return out
