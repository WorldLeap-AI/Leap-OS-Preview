"""Perception for 'put <kind> objects into the <left|middle|right> <container>' (helper module of classify_objects_by_language.py).

One worker job over the images of one moment (head + both wrist cameras; wrist poses from FK x hand-eye):
- containers: SAM 3 with the container noun of the instruction; each container's footprint (centre, sides, heading) and rim height
  from a multi-view visual hull, ordered left to right in the robot's frame;
- objects: SAM 3 with every named kind's prompts plus a generic one; the masks of one thing are merged across prompts; a thing's kind
  is decided by its text scores competing between the named kinds, summed over every view that sees it (head and wrists); its shape
  is a multi-view visual hull (head mask + the wrist masks associated with it through the head cone).
Inputs: RGB images, calibrated cameras, the instruction's words. No meshes, no asset data, no layout or configuration facts."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .. import calib, objects as O, seg as S
from ..hull import View, dil

from . import _classify_objects_by_language_rl as K

TZ = calib.TABLE_Z
GENERIC = "object"
CONTAINER = "container"
HEAD_NOUN_W = 0.25
# [src:hand-set] search bounds of the hulls (not size estimates): containers up to 30 cm, things up to 20 cm tall; a hull whose top no
# view bounded is cut there (its height is then not a measurement: height_seen 0)
ZMAX_CONT, ZMAX_THING = 0.3, 0.2
# [src:hand-set] head cones for associating the wrist masks with a head mask: generous cut heights, never used as the thing's height
ASSOC_CONT, ASSOC_THING = 0.15, 0.09
MASK_SCORE = 0.3  # [src:model] SAM 3 score of the masks taken off the head image to find the bare table for the monocular depth's scale


def kind_prompts(phrase):
    """A kind as the instruction names it -> [(SAM 3 prompt, weight)]: the phrase in plain words (folder-style names such as
    'chocolate_bar' become 'chocolate bar'), then its head noun at a quarter weight: it helps find the thing, but a head noun is
    often a broader word that fits other kinds too (a toy car is a 'toy' as well), so it must not outvote another kind's full phrase."""
    p = " ".join(str(phrase).replace("_", " ").replace("-", " ").split()).lower()
    out = [(p, 1.0)]
    w = p.split()
    if len(w) > 1 and w[-1] != p:
        out.append((w[-1], HEAD_NOUN_W))
    return out


STOP = {"a", "an", "the", "of", "and", "or", "with", "small", "big", "large", "little"}


def kind_attrs(phrase):
    """The modifier words of a kind phrase as attribute prompts: 'wooden toy' -> ['wooden object'], 'chocolate bar' ->
    ['chocolate object']. SAM 3 scores a phrase mostly by its head noun (a plastic toy van scores 0.72 for 'wooden toy' and 0.5-0.6
    for 'car' on held-out head images), so the modifier is checked on its own: 'wooden object' scores real wooden toys 0.39-0.83 and
    the van 0.09-0.14."""
    w = [x for x in " ".join(str(phrase).replace("_", " ").replace("-", " ").split()).lower().split() if x not in STOP]
    return [f"{x} object" for x in w[:-1]]


def _attr_factor(at, active):
    """Kind score multiplier from its attribute score: 1 when the attribute is clearly there, down to 0.5 when it is absent; 1 when the
    attribute prompt fires nowhere in the image (then it says nothing about this scene, e.g. a modifier SAM 3 does not know)."""
    return np.where(active, np.minimum(1.0, 0.5 + at), 1.0)


@dataclass
class Img:
    """One image and its camera. exclude: pixels to ignore (the robot's own body / fingers)."""

    name: str
    cam: object
    rgb: np.ndarray
    exclude: np.ndarray | None = None
    max_area: int = 60000


@dataclass
class Container:
    centre: np.ndarray  # footprint centre (x, y)
    size: tuple  # (long, short)
    yaw: float  # heading of the long side
    height: float  # rim above the table
    score: float
    mask: np.ndarray  # head-image mask
    source: str = ""
    info: dict = field(default_factory=dict)

    @property
    def rim_z(self):
        return TZ + self.height

    def contains(self, xy, margin=0.0):
        """Whether the table point xy is inside the footprint (grown by margin)."""
        d = np.asarray(xy[:2], dtype=np.float64) - self.centre
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        u, v = d[0] * c + d[1] * s, -d[0] * s + d[1] * c
        return abs(u) <= 0.5 * self.size[0] + margin and abs(v) <= 0.5 * self.size[1] + margin

    def axes(self):
        """Unit vectors along the long and the short side."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c, s]), np.array([-s, c])


@dataclass
class Thing:
    """One object seen on the table."""

    mask: np.ndarray  # head-image mask
    xy: np.ndarray  # where the head mask's centre ray meets the table (coarse)
    est: object  # objects.Estimate (multi-view hull, or the coarse head cone)
    scores: np.ndarray  # (K,) summed kind scores over the views that see it
    n_views: int
    kind: int  # index into the instruction's kinds, -1 = undecided
    margin: float  # (best - second) / n_views
    views: list = field(default_factory=list)  # hull.View list the hull was built from
    info: dict = field(default_factory=dict)


def _things(res, kinds, exclude, min_area, max_area, same_iou=0.5, attrs=None):
    """All masks of one image for every kind prompt and the generic prompt, merged into things:
    [{'mask', 'area', 'ks': (K,) best weighted score per kind (times its attribute factor), 'gen': generic score, 'src': kind index of
    the mask kept (-1 generic), 'at': (K,) attribute scores}]. attrs: per kind, its attribute prompts (kind_attrs)."""
    items = []
    for k, kd in enumerate(kinds):
        for text, w in kd:
            sc, ms = res[text]
            for s, m in zip(sc, ms):
                if s >= 0.08:
                    items.append((float(s) * w, k, m))
    sc, ms = res[GENERIC]
    for s, m in zip(sc, ms):
        if s >= 0.08:
            items.append((float(s), -1, m))
    items.sort(key=lambda t: -t[0])
    things = []
    for s, k, m in items:
        if exclude is not None:
            m = m & ~exclude
        a = int(m.sum())
        if a < min_area or a > max_area:
            continue
        hit = None
        for th in things:
            inter = int((m & th["mask"]).sum())
            if inter / max(1, a + th["area"] - inter) > same_iou:
                hit = th
                break
        if hit is None:
            hit = {"mask": m, "area": a, "ks": np.zeros(len(kinds)), "gen": 0.0, "src": k, "at": np.zeros(len(kinds))}
            things.append(hit)
        if k >= 0:
            hit["ks"][k] = max(hit["ks"][k], s)
            if hit["src"] < 0:  # a kind prompt's mask outlines the thing better than the generic one
                hit["mask"], hit["area"], hit["src"] = m, a, k
        else:
            hit["gen"] = max(hit["gen"], s)
    if attrs:
        active = np.zeros(len(kinds), bool)
        for k, texts in enumerate(attrs):
            for text in texts:
                sc, ms = res[text]
                for s, m in zip(sc, ms):
                    if s >= 0.3:
                        active[k] = True
                    if exclude is not None:
                        m = m & ~exclude
                    a = int(m.sum())
                    for th in things:
                        inter = int((m & th["mask"]).sum())
                        if inter / max(1, a + th["area"] - inter) > same_iou:
                            th["at"][k] = max(th["at"][k], float(s))
        has = np.array([bool(t) for t in attrs])
        for th in things:
            th["ks"] = th["ks"] * _attr_factor(th["at"], active & has)
    return things


def _container_masks(res, texts, exclude, rel=0.3, floor=0.04, min_area=400, max_area=150000):
    """Masks for the container words (the instruction's noun and the generic 'container'), one per thing, scored by the best word.
    SAM 3's absolute score for a specific noun can be low for a correct mask (plastic crates called 'basket' score 0.06-0.16 on
    held-out head images, 'container' 0.97), so the masks scoring at least `rel` of the best one are kept; the geometry decides
    later (a footprint larger than the things, walls)."""
    items = []
    for text in texts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            items.append((float(s), m))
    items.sort(key=lambda t: -t[0])
    best = items[0][0] if items else 0.0
    out = []
    for s, m in items:
        if s < max(floor, rel * best):
            continue
        if exclude is not None:
            m = m & ~exclude
        a = int(m.sum())
        if min_area <= a <= max_area:
            out.append((float(s), m))
    return S.dedup(out, overlap=0.6)


def _truncated(m, border=2):
    return bool(m[:border].any() or m[-border:].any() or m[:, :border].any() or m[:, -border:].any())


def _associate(img: Img, coarse_pts, cands, min_inside=0.6):
    """The mask in img among cands [(score, mask, ...)] that is the thing whose coarse points are coarse_pts. -> (index, inside) or (None, 0)."""
    region = O.cone_region(img.cam, coarse_pts, img.rgb.shape)
    if region.sum() < 20:
        return None, 0.0
    return O.associate(cands, region, min_inside=min_inside)


def containers_from(imgs, res_by_img, texts, n_want=3, res=0.005, depth=None):
    """Containers seen in the head image (imgs[0]), each a hull with the wrist views where it is found. -> [Container] left to right.
    A hull that disagrees with the head view's own footprint (a wrist mask cut by the fingers or by another container) is not used:
    the head footprint at the height the other containers' hulls measured is used instead. When no container's rim height was
    measured, none is returned (the script looks again; no prior height)."""
    head = imgs[0]
    found = _container_masks(res_by_img[head.name], texts, head.exclude)
    wrist_c = {im.name: _container_masks(res_by_img[im.name], texts, im.exclude, rel=0.2, max_area=250000) for im in imgs[1:]}
    out = []
    for s, m in found:
        ok, xy = S.on_table(head.cam, m, z=TZ + 0.04)
        if not ok:
            continue
        coarse = O.from_head(head.cam, m, height=ASSOC_CONT, res=0.01)
        views = [View(head.cam, m, None, dilate=1, name=head.name)]
        for im in imgs[1:]:
            cands = wrist_c[im.name]
            if not cands:
                continue
            k, inside = _associate(im, coarse.points, cands, min_inside=0.6)
            if k is None:
                continue
            wm = cands[k][1]
            unk = im.exclude & ~wm if im.exclude is not None else None
            views.append(View(im.cam, wm, unk, dilate=2, name=im.name, unknown_near=0.07, truncated=_truncated(wm)))
        est = O.from_views(views, res=res, zmax=ZMAX_CONT, guess_height=ZMAX_CONT) if len(views) > 1 else None
        seen = est is not None and est.ok and est.height_seen > 0.0
        # the head view's own footprint, to check the hull against: the head cone cut at the container's height from the monocular depth
        # ([src:model], independent of the hull; V3R cut it at a fixed 8 cm), else at the lowest rim any hull measured. Checked against
        # itself, a wrong hull passes (development seed 170: 17 cm tall baskets with shrunk footprints)
        h_m = None
        if depth is not None:
            e_m = O.from_depth(head.cam, m, depth)
            if e_m.ok and np.isfinite(e_m.height) and e_m.height > 0:
                h_m = float(e_m.height)
        out.append({"s": s, "m": m, "est": est, "seen": seen, "h_m": h_m, "n_views": len(views)})
    # no monocular height: the check's footprint is cut at the lowest rim any hull measured (not at the hull being checked)
    h_low = min((float(o["est"].height) for o in out if o["seen"]), default=None)
    for o in out:
        est, m = o["est"], o["m"]
        h_flat = o["h_m"] or h_low
        flat = O.from_head(head.cam, m, height=h_flat, res=res) if h_flat else None
        good = (o["seen"] and flat is not None and flat.ok and np.hypot(est.centre[0] - flat.centre[0], est.centre[1] - flat.centre[1]) < 0.04
                and est.size[0] > 0.6 * flat.size[0])
        o.update(est=est if good else None, flat=flat, h=float(est.height) if good else None)
    # the rim height where no hull measured it: the highest rim measured on these containers (a too-low rim makes the carry scrape it:
    # held-out col_h3, the left and right baskets were given 5 cm instead of 7.7 by a median that counted a discarded partial mask)
    hs = [o["h"] for o in out if o["h"] is not None]
    if not hs:
        return []  # no rim measured at all: no containers from this look (the script looks again)
    h_ref = float(max(hs))  # [src:measured]
    for o in out:
        if o["flat"] is None:
            o["flat"] = O.from_head(head.cam, o["m"], height=h_ref, res=res)
    # which masks are containers: larger than things, one per footprint (judged on the head view's own footprint, measured for all)
    def fp(o):
        return o["est"] if o["est"] is not None else o["flat"]

    out = [o for o in out if fp(o).ok and fp(o).size[0] >= 0.10]
    out.sort(key=lambda o: -fp(o).size[0] * fp(o).size[1])
    keep = []
    for o in out:
        c = np.array(fp(o).centre)
        if any(np.hypot(*(c - np.array(fp(k).centre))) < 0.5 * min(fp(o).size[1], fp(k).size[1]) for k in keep):
            continue
        keep.append(o)
    keep = sorted(keep, key=lambda o: -o["s"])[:max(n_want, 1)]
    hs = [o["est"].height for o in keep if o["est"] is not None]
    h_ref = float(max(hs)) if hs else h_ref  # [src:measured] the kept containers' highest measured rim (else that of all seen)
    conts = []
    for o in keep:
        e = o["est"]
        src = e.source if e is not None else "head"
        if e is None:
            e = O.from_head(head.cam, o["m"], height=h_ref, res=res)
        if not e.ok:
            continue
        conts.append(Container(np.array(e.centre, dtype=np.float64), tuple(e.size), float(e.yaw), float(e.height if src != "head" else h_ref), o["s"], o["m"], src,
                               {"n_views": o["n_views"]}))
    conts = [c for c in conts if c.height >= 0.02]  # something to put things into has walls
    conts.sort(key=lambda c: c.centre[0])
    return conts


def objects_from(imgs, res_by_img, kinds, containers, head_max=8000, res=0.003, max_unsure=3, attrs=None, depth=None):
    """Things of the named kinds on the table (not inside a container) in the head image, each with its kind scores summed over the
    views that see it and a multi-view hull. -> [Thing]."""
    head = imgs[0]
    hthings = _things(res_by_img[head.name], kinds, head.exclude, 25, head_max, attrs=attrs)
    wthings = {im.name: _things(res_by_img[im.name], kinds, im.exclude, 40, im.max_area, attrs=attrs) for im in imgs[1:]}
    cont_px = np.zeros(head.rgb.shape[:2], bool)
    for c in containers:
        cont_px |= c.mask
    near_robot = dil(head.exclude, 8) if head.exclude is not None else None
    out = []
    for th in hthings:
        m = th["mask"]
        if near_robot is not None and (m & near_robot).sum() > 0.15 * th["area"]:  # an edge of the robot's own body or stand
            continue
        ok, xy = S.on_table(head.cam, m, z=TZ + 0.02)
        if not ok:
            continue
        if any(c.contains(xy, margin=float(K.PARAMS["cont_margin"])) for c in containers):  # a container itself, or something already inside one
            continue
        if (m & cont_px).sum() > 0.6 * th["area"] and th["ks"].max() < 0.3:
            continue
        if th["ks"].max() < 0.2 and th["gen"] < 0.5:  # weak hits of one prompt only: table texture, the robot's own edges
            continue
        coarse = O.from_head(head.cam, m, height=ASSOC_THING, res=0.004)
        if not coarse.ok:
            continue
        scores = th["ks"].copy()
        views = [View(head.cam, m, None, dilate=1, name=head.name)]
        info = {"head": [round(float(v), 3) for v in th["ks"]], "gen": round(th["gen"], 3)}
        for im in imgs[1:]:
            cands = [(max(float(t["ks"].max()), t["gen"]), t["mask"], t) for t in wthings[im.name]]
            if not cands:
                continue
            k, inside = _associate(im, coarse.points, cands, min_inside=0.7)
            if k is None:
                continue
            t = cands[k][2]
            wm = t["mask"]
            others = [(c[0], c[1]) for j, c in enumerate(cands) if j != k]
            unk = O.occluders(im.cam, others, wm, im.exclude)
            views.append(View(im.cam, wm, unk, dilate=2, name=im.name, unknown_near=0.07, truncated=_truncated(wm)))
            scores = scores + t["ks"]
            info[im.name] = [round(float(v), 3) for v in t["ks"]]
        # a top no view bounds is cut at the monocular height (head image, depth model rescaled to the table: [src:model], with the margin
        # skills.inspect uses), else at the search bound; height_seen stays 0 and the script looks closely before it grasps
        h_mono = None
        if depth is not None:
            e_m = O.from_depth(head.cam, m, depth)
            if e_m.ok and np.isfinite(e_m.height) and e_m.height > 0:
                h_mono = float(e_m.height)
        guess = min(ZMAX_THING, 1.25 * h_mono + 0.01) if h_mono else ZMAX_THING
        est = O.from_views(views, res=res, zmax=ZMAX_THING, guess_height=guess) if len(views) > 1 else None
        if est is None or not est.ok or est.size[0] > 0.3:
            continue  # no multi-view shape: not used from this look (the next look sees it again; no prior height)
        n = len(views)
        order = np.argsort(-scores)
        best = int(order[0])
        second = float(scores[order[1]]) if len(order) > 1 else 0.0
        kind = best if scores[best] / n >= 0.08 else -1
        out.append(Thing(m, np.asarray(xy, dtype=np.float64), est, scores, n, kind, (float(scores[best]) - second) / n, views, info))
    # one physical thing seen as two (e.g. a part and the whole): keep the better-scored where footprints nearly coincide
    out.sort(key=lambda t: -float(t.scores.max()) / t.n_views)
    keep = []
    for t in out:
        if any(np.hypot(*(np.asarray(t.est.centre) - np.asarray(k.est.centre))) < 0.025 for k in keep):
            continue
        keep.append(t)
    # things no named kind claims (only the generic prompt saw them) are looked at closely later; at most a few, best first
    sure = [t for t in keep if t.kind >= 0]
    unsure = sorted([t for t in keep if t.kind < 0], key=lambda t: -t.info.get("gen", 0.0))[:max_unsure]
    return sure + unsure


def _head_depth(head, res):
    """Metric depth of the head image: the monocular model (skills.MONO) rescaled to the calibrated table plane, as skills.scene does.
    -> (H, W) or None (no model, or the fit failed)."""
    from .. import depth as D, skills as SK

    if not SK.MONO:
        return None
    try:
        raw = D.mono(SK.MONO).raw(head.rgb, head.cam)
        # the bare table: the head image without the confident masks (the low-score ones cover the table itself)
        masks = [m for sc, ms in res.values() for s_, m in zip(sc, ms) if float(s_) >= MASK_SCORE and m.sum() < 0.25 * m.size]
        tm = D.bare_table_mask(head.cam, masks, head.exclude)
        a, b, _ = D.table_fit(raw, head.cam, tm)
        return a * raw + b
    except Exception as ex:  # noqa: BLE001  (no depth: unbounded tops are cut at the search bound)
        print(f"[classify] monocular depth unavailable: {ex!r}", flush=True)
        return None


def perceive(imgs, kind_phrases, container_text, n_containers=3):
    """The whole scene from one set of images (imgs[0] = head). -> (containers left to right, things, info).
    Containers are looked for with the instruction's noun and the generic word 'container'."""
    kinds = [kind_prompts(p) for p in kind_phrases]
    attrs = [kind_attrs(p) for p in kind_phrases]
    cont_texts = list(dict.fromkeys([container_text, CONTAINER]))
    texts = list(dict.fromkeys(cont_texts + [GENERIC] + [t for kd in kinds for t, _ in kd] + [t for a in attrs for t in a]))
    seg = S.segmenter()
    res_by_img = {im.name: seg.many(im.rgb, texts, 0.04, 20) for im in imgs}
    depth = _head_depth(imgs[0], res_by_img[imgs[0].name])
    conts = containers_from(imgs, res_by_img, cont_texts, n_containers, depth=depth)
    things = objects_from(imgs, res_by_img, kinds, conts, attrs=attrs, depth=depth)
    info = {"containers": [[round(float(c.centre[0]), 3), round(float(c.centre[1]), 3), round(c.size[0], 3), round(c.size[1], 3),
                            round(math.degrees(c.yaw), 1), round(c.height, 3), c.source] for c in conts],
            "things": [[round(float(t.est.centre[0]), 3), round(float(t.est.centre[1]), 3), round(t.est.height, 3), t.kind, round(t.margin, 2),
                        t.n_views, t.est.source] for t in things]}
    return conts, things, info


def kind_scores_in(img: Img, coarse_pts, kinds, min_inside=0.6):
    """A close look at one thing: its mask in img (through the coarse points' projection) and its kind scores there.
    -> (mask or None, (K,) scores, info)."""
    seg = S.segmenter()
    kd = [kind_prompts(p) for p in kinds]
    attrs = [kind_attrs(p) for p in kinds]
    texts = list(dict.fromkeys([GENERIC] + [t for k in kd for t, _ in k] + [t for a in attrs for t in a]))
    res = seg.many(img.rgb, texts, 0.08, 20)
    things = _things(res, kd, img.exclude, 40, img.max_area, attrs=attrs)
    cands = [(max(float(t["ks"].max()), t["gen"]), t["mask"], t) for t in things]
    k, inside = _associate(img, coarse_pts, cands, min_inside=min_inside) if cands else (None, 0.0)
    if k is None:
        return None, np.zeros(len(kinds)), {"n_cands": len(cands)}
    t = cands[k][2]
    others = [(c[0], c[1]) for j, c in enumerate(cands) if j != k]
    return t["mask"], t["ks"].copy(), {"n_cands": len(cands), "inside": round(float(inside), 2), "others": others}
