"""Perception for 'Hang the headphones on the headphone stand, close the laptop, then place it into the vertical laptop stand.'

Everything here works on the head image, the wrist images (camera poses from forward kinematics x hand-eye calibration) and the
calibrated table height; nothing reads an asset, a mesh or a layout.

identify_job: which head-image mask is which of the four named things. The instruction names a headphone stand and a vertical laptop
stand; the laptop itself sits on a third, unnamed stand. SAM 3 mixes the three up (all are 'stands'), so the roles come from what is
seen, not from one prompt's score: the stand under the laptop touches the laptop's mask; of the other stand-like masks the tall one
(monocular depth rescaled to the table, later the hull) is the headphone stand - a stand that holds headphones up has to be tall - and
the low one with the best 'laptop holder' scores is the vertical laptop stand.

Shape readers (from a visual hull = Estimate.points):
  cradle_shape headphone stand: the top bar (cradle) - its top height, centre, long axis; the pole below it (which side is the back).
  lid_shape    open laptop: the deck height, the screen's plane (hinge line, opening angle, length, side edges).
  slab_shape   closed laptop lying flat: footprint rectangle (front edge, width, depth) and its top height.
  rack_shape   vertical laptop stand: footprint rectangle, long axis, top height.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import calib, objects as O, seg as SG
from ..hull import View

TZ = calib.TABLE_Z


# ---------------------------------------------------------------------------------------------------- helpers


def dil(m, r):
    if r <= 0:
        return m
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return cv2.dilate(m.astype(np.uint8), k).astype(bool)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def wrap_half(a):
    """Angle modulo pi into (-pi/2, pi/2]."""
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return a if a > -math.pi / 2 + 1e-9 else a + math.pi


def rect_of(xy):
    """Minimum-area rectangle of points (N, 2) -> (centre (2,), long, short, yaw of the long side)."""
    pts = np.asarray(xy, np.float32).reshape(-1, 1, 2)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    a = math.radians(ang)
    if w < h:
        w, h, a = h, w, a + math.pi / 2
    return np.array([cx, cy]), float(w), float(h), wrap_half(a)


def pca2(xy):
    c = xy.mean(0)
    C = np.cov((xy - c).T)
    w, V = np.linalg.eigh(C)
    return c, V[:, 1], math.sqrt(max(w[1], 0.0)), math.sqrt(max(w[0], 0.0))


def grid_of(points, res):
    """Column grid of hull points: (mins (2,), occupancy (H, W) bool, top z (H, W), bottom z (H, W))."""
    xy = points[:, :2]
    lo = xy.min(0) - 2 * res
    ij = np.floor((xy - lo) / res).astype(int)
    W, H = ij[:, 0].max() + 3, ij[:, 1].max() + 3
    occ = np.zeros((H, W), bool)
    top = np.full((H, W), -np.inf)
    bot = np.full((H, W), np.inf)
    occ[ij[:, 1], ij[:, 0]] = True
    np.maximum.at(top, (ij[:, 1], ij[:, 0]), points[:, 2])
    np.minimum.at(bot, (ij[:, 1], ij[:, 0]), points[:, 2])
    return lo, occ, top, bot


def _cands(res, prompts, exclude, min_area=60, max_area=60000, thr=0.0):
    out = []
    for text in prompts:
        sc, ms = res.get(text, ([], []))
        for s, m in zip(sc, ms):
            if s < thr:
                continue
            if exclude is not None:
                m = m & ~exclude
            a = int(m.sum())
            if min_area <= a <= max_area:
                out.append((float(s), m, text))
    out.sort(key=lambda c: -c[0])
    return out


# ---------------------------------------------------------------------------------------------------- which mask is which


GENERIC_STANDS = ("stand", "holder", "rack", "laptop holder")


def role_prompts(phrases):
    """SAM 3 prompts per role from the instruction's phrases."""
    from ..ground import phrase_prompts

    hp = phrase_prompts(phrases["hp"])
    lap = phrase_prompts(phrases["lap"])
    stand = phrase_prompts(phrases["stand"])
    rack = phrase_prompts(phrases["rack"])
    return {"hp": hp, "lap": lap, "stand": stand, "rack": rack}


def identify_job(head, rgb, excl, phrases, mono_name="da2"):
    """-> dict(hp=, lap=, support=, stand=, rack=: {mask, score, prompt, h_mono} or None; depth: monocular depth map rescaled to the
    table or None; info)."""
    seg = SG.segmenter()
    P = role_prompts(phrases)
    allp = []
    for k in ("hp", "lap", "stand", "rack"):
        allp += [p for p in P[k] if p not in allp]
    allp += [p for p in GENERIC_STANDS if p not in allp]
    res = seg.many(rgb, allp, 0.08, 60)
    info = {}
    out = {}

    def best(prompts, thr):
        c = _cands(res, prompts, excl, thr=thr)
        return c[0] if c else None

    b = best(P["hp"], 0.3)
    out["hp"] = None if b is None else {"mask": b[1], "score": b[0], "prompt": b[2]}
    b = best(P["lap"], 0.3)
    out["lap"] = None if b is None else {"mask": b[1], "score": b[0], "prompt": b[2]}
    taken = np.zeros(rgb.shape[:2], bool)
    for k in ("hp", "lap"):
        if out[k] is not None:
            taken |= out[k]["mask"]
    # stand-like masks: union over the stand prompts, one entry per object with its best score per prompt
    sp = [p for p in P["stand"] + P["rack"] + list(GENERIC_STANDS)]
    sp = list(dict.fromkeys(sp))
    raw = _cands(res, sp, excl, min_area=120, max_area=40000, thr=0.1)
    objs = []
    for s, m, t in raw:
        a = float(m.sum())
        if (m & taken).sum() > 0.4 * a:
            continue
        if excl is not None and (m & dil(excl, 2)).sum() > 0.3 * a:
            continue
        if m[:3].any() or m[-3:].any() or m[:, :3].any() or m[:, -3:].any():
            continue  # cut by the image border: not one of the things on the table (they are all well inside the head view)
        for o in objs:
            inter = float((m & o["mask"]).sum())
            if inter > 0.6 * min(a, o["area"]):
                o["scores"][t] = max(o["scores"].get(t, 0.0), s)
                break
        else:
            objs.append({"mask": m, "area": a, "scores": {t: s}, "prompt": t})
    # the stand under the laptop: the one touching the laptop's mask most
    support = None
    if out["lap"] is not None and objs:
        L = dil(out["lap"]["mask"], 6)
        touch = [float((o["mask"] & L).sum()) / o["area"] for o in objs]
        k = int(np.argmax(touch))
        if touch[k] > 0.05:
            support = objs.pop(k)
            support["touch"] = touch[k]
    out["support"] = support
    depth = None
    if mono_name:
        try:
            from .. import depth as D

            raw_d = D.mono(mono_name).raw(rgb, head)
            masks = [o["mask"] for o in objs] + [out[k]["mask"] for k in ("hp", "lap") if out[k] is not None]
            if support is not None:
                masks.append(support["mask"])
            tm = D.bare_table_mask(head, masks, excl)
            if tm.sum() > 2000:
                a_, b_, _ = D.table_fit(raw_d, head, tm)
                depth = a_ * raw_d + b_
        except Exception as ex:  # heights then come only from the hulls
            info["mono_error"] = repr(ex)[:120]
    for o in objs:
        o["h_mono"] = None
        if depth is not None:
            e = O.from_depth(head, o["mask"], depth)
            if e.ok:
                o["h_mono"] = float(e.height)
                o["size_mono"] = (float(e.size[0]), float(e.size[1]))
    for k in ("hp", "lap"):
        if out[k] is not None:
            out[k]["h_mono"] = None
            if depth is not None:
                e = O.from_depth(head, out[k]["mask"], depth)
                out[k]["h_mono"] = float(e.height) if e.ok else None

    def sc(o, prompts, generic_w=0.5):
        own = max([o["scores"].get(p, 0.0) for p in prompts] + [0.0])
        gen = max([o["scores"].get(p, 0.0) for p in GENERIC_STANDS if p not in prompts] + [0.0])
        return own + generic_w * gen

    # the headphone stand: tall (it holds headphones up in the air); of the tall ones the best 'headphone stand' match
    tall = [o for o in objs if o["h_mono"] is not None and o["h_mono"] >= 0.14]
    pool = tall if tall else objs
    stand = max(pool, key=lambda o: sc(o, P["stand"]) + 0.0002 * o["area"] ** 0.5) if pool else None
    if stand is not None:
        objs = [o for o in objs if o is not stand]
    out["stand"] = stand
    # the vertical laptop stand: low and smaller than a laptop; best laptop-holder match
    low = [o for o in objs if (o["h_mono"] is None or o["h_mono"] <= 0.13) and o.get("size_mono", (0.0, 0.0))[0] <= 0.32]
    pool = low if low else objs
    rack = max(pool, key=lambda o: sc(o, P["rack"], 0.7)) if pool else None
    out["rack"] = rack
    info["n_stands"] = len(objs) + (stand is not None) + (support is not None)
    info["others"] = [{"area": int(o["area"]), "h": None if o["h_mono"] is None else round(o["h_mono"], 3),
                       "s": {k: round(v, 2) for k, v in o["scores"].items()}} for o in objs if o is not rack][:6]
    for k in ("stand", "rack", "support"):
        o = out[k]
        if o is not None:
            info[k] = {"area": int(o["area"]), "h": None if o.get("h_mono") is None else round(o["h_mono"], 3),
                       "s": {kk: round(v, 2) for kk, v in o["scores"].items()}}
            o["score"] = max(o["scores"].values())
    return out, depth, info


# ---------------------------------------------------------------------------------------------------- hulls


def wrist_view_job(cam, rgb, prompts, region_pts, self_mask, name, min_inside=0.6, generic=("object",), union=False):
    """The object's mask in a wrist image: SAM 3 candidates for its prompts (then generic ones) that lie mostly inside the projection
    of the current estimate; nearer things and the hand's own fingers are 'unknown'. -> (View or None, info)."""
    seg = SG.segmenter()
    texts = list(prompts) + [g for g in generic if g not in prompts]
    res = seg.many(rgb, texts, 0.1, 30)
    cands = _cands(res, texts, self_mask, min_area=30, max_area=200000)
    region = O.cone_region(cam, region_pts, rgb.shape)
    info = {"n_cands": len(cands), "region_px": int(region.sum())}
    if region.sum() < 20 or not cands:
        return None, info
    own = [c for c in cands if c[2] in prompts]
    k, inside = O.associate(own, region, min_inside=min_inside)
    pool = own
    if k is None:
        pool = [c for c in cands if c[2] not in prompts]
        k, inside = O.associate(pool, region, min_inside=min_inside, min_cover=0.15)
    if k is None:
        return None, info
    s, m, text = pool[k]
    if union:
        # a thing SAM 3 cuts into parts (a stand: base, pole, top bar): every candidate lying mostly inside the projection joins it
        for c in cands:
            a_ = float(c[1].sum())
            if a_ >= 150 and float((c[1] & region).sum()) >= 0.75 * a_:
                m = m | c[1]
        info["union_area"] = int(m.sum())
    unk = O.occluders(cam, SG.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.8), m, self_mask)
    border = bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())
    from ..hull import up_cut

    top_cut = up_cut(cam, m, np.asarray(region_pts).mean(0)) if border else False
    info.update(sam=round(s, 3), inside=round(inside, 2), area=int(m.sum()), prompt=text, border=border, top_cut=top_cut)
    return View(cam, m, unk, dilate=2, name=name, unknown_near=0.07, truncated=border, top_cut=top_cut), info


def hull_job(views, res=0.003, zmax=0.25, guess_height=0.06, mode="auto"):
    return O.from_views(list(views), res=res, zmax=zmax, guess_height=guess_height, mode=mode)


def coarse(head, mask, h_mono, prior=0.25, margin=0.03):
    h = prior if h_mono is None else min(prior, h_mono + margin)
    return O.from_head(head, mask, height=h, res=0.004)


# ---------------------------------------------------------------------------------------------------- headphones


# ---------------------------------------------------------------------------------------------------- headphone stand


def cradle_shape(est, band=0.02):
    """Headphone stand from its hull: dict(top (3,) the top bar's highest point above its centre, centre (2,), axis (2,) unit along the
    bar, yaw, length, depth, back (2,) unit towards the pole side or None, info). The top bar = the hull above (top - band)."""
    P = est.points
    if len(P) < 30:
        return None
    ztop = float(np.percentile(P[:, 2], 99.7))
    bar = P[P[:, 2] > ztop - band]
    if len(bar) < 10:
        return None
    c, L, S, yaw = rect_of(bar[:, :2])
    if L < 1.3 * S:  # a bar is long and narrow: a squarish top slice has caught more than the bar; take a thinner one
        bar2 = P[P[:, 2] > ztop - 0.6 * band]
        if len(bar2) >= 10:
            c2, L2, S2, yaw2 = rect_of(bar2[:, :2])
            if L2 > L * 0.6 and L2 >= 1.3 * S2:
                bar, c, L, S, yaw = bar2, c2, L2, S2, yaw2
    ax = np.array([math.cos(yaw), math.sin(yaw)])
    # the top surface height at the bar's middle (an arch: highest at the middle)
    mid = np.linalg.norm(bar[:, :2] - c, axis=1) < 0.02
    zmid = float(np.percentile(bar[mid, 2], 95)) if mid.sum() >= 3 else ztop
    # the pole: hull points in the middle height range (between base and bar), their centre relative to the bar's centre
    zlo = TZ + 0.06
    mids = P[(P[:, 2] > zlo) & (P[:, 2] < ztop - band - 0.03)]
    back, pole = None, None
    if len(mids) >= 10:
        pole = np.median(mids[:, :2], 0)
        n = np.array([-ax[1], ax[0]])
        off = float((pole - c) @ n)
        if abs(off) > 0.008:
            back = n * np.sign(off)
    # the base: the lowest band of the hull
    base = P[P[:, 2] < TZ + 0.03]
    bc = np.median(base[:, :2], 0) if len(base) >= 10 else None
    return {"top": np.array([c[0], c[1], zmid]), "centre": c, "axis": ax, "yaw": yaw, "length": L, "depth": S, "back": back, "pole": pole,
            "base": bc, "info": {"top": [round(float(c[0]), 4), round(float(c[1]), 4), round(zmid - TZ, 4)], "len": round(L, 3), "depth": round(S, 3),
                                 "yaw": round(math.degrees(yaw), 1), "pole": None if pole is None else np.round(pole, 3).tolist(),
                                 "back": None if back is None else np.round(back, 2).tolist(), "base": None if bc is None else np.round(bc, 3).tolist()}}


# ---------------------------------------------------------------------------------------------------- laptop


LAST = {}


def lid_shape(est, yaw_hint=None):
    """Open laptop from its hull. Frame: x along the laptop's width (heading `yaw`), y from its front edge towards the hinge (away from
    the robot), z up. -> dict(yaw, ex, ey (2,) unit axes, deck_z, front (2,) front edge middle, hinge (3,) hinge line middle, hinge_y
    (along ey from front), angle (opening from closed, rad), L (lid length), half_w, top (3,) lid top edge middle, info) or None.

    The deck is the low flat part; the screen is everything well above it; in the laptop's side plane (ey, z) the screen points lie on a
    line from the hinge to the top edge."""
    P = est.points
    LAST.clear()
    if len(P) < 60:
        LAST["why"] = "few points"
        return None
    zs = P[:, 2]
    zhi = float(np.percentile(zs, 99.5))
    # the deck: the lowest strong horizontal layer of column tops
    lo, occ, top, bot = grid_of(P, est.res)
    tops = top[occ]
    hist, edges = np.histogram(tops, bins=np.arange(TZ, zhi + 0.004, 0.004))
    if hist.sum() == 0:
        LAST["why"] = "no tops"
        return None
    k = int(np.argmax(hist))
    deck_z = float(0.5 * (edges[k] + edges[k + 1]))
    LAST["deck"] = round(deck_z - TZ, 4)
    LAST["hist"] = [int(h) for h in hist]
    screen = P[zs > deck_z + 0.03]
    if len(screen) < 20:
        LAST["why"] = "no screen"
        return None
    # width axis: the screen's long horizontal direction
    _, L_, S_, yaw = rect_of(screen[:, :2])
    ex = np.array([math.cos(yaw), math.sin(yaw)])
    if ex[0] < 0:
        ex = -ex
        yaw = math.atan2(ex[1], ex[0])
    ey = np.array([-ex[1], ex[0]])
    deck = P[(zs > deck_z - 0.01) & (zs < deck_z + 0.012)]
    # y points from the deck towards the screen (the hinge is at the screen's foot)
    if len(deck) >= 10 and float((screen[:, :2].mean(0) - deck[:, :2].mean(0)) @ ey) < 0:
        ex, ey = -ex, -ey
        yaw = math.atan2(ex[1], ex[0])
    o = np.median(P[:, :2], 0)
    sd = (deck[:, :2] - o) @ ey if len(deck) else np.zeros(1)
    front_s = float(np.percentile(sd, 1)) if len(deck) else float(np.percentile((P[:, :2] - o) @ ey, 1))
    # screen line in (s along ey, z): PCA
    s = (screen[:, :2] - o) @ ey
    z = screen[:, 2]
    A = np.stack([s, z], 1)
    cA = A.mean(0)
    w, V = np.linalg.eigh(np.cov((A - cA).T))
    d = V[:, 1]
    if d[1] < 0:
        d = -d
    # hinge: where the line meets the deck top
    if abs(d[1]) < 1e-3:
        LAST["why"] = "flat line"
        return None
    lam = (deck_z - cA[1]) / d[1]
    hinge_s = float(cA[0] + lam * d[0])
    # top edge: the screen's highest points
    ztop = float(np.percentile(z, 99))
    lam_t = (ztop - cA[1]) / d[1]
    top_s = float(cA[0] + lam_t * d[0])
    Lid = math.hypot(top_s - hinge_s, ztop - deck_z)
    angle = math.pi - math.atan2(ztop - deck_z, top_s - hinge_s)  # from closed (lying towards the front, -ey) to open
    tx = (screen[:, :2] - o) @ ex
    xl, xr = float(np.percentile(tx, 1)), float(np.percentile(tx, 99))
    xm = 0.5 * (xl + xr)
    cx = o + ex * xm
    front = cx + ey * front_s
    hinge = np.r_[cx + ey * hinge_s, deck_z]
    topp = np.r_[cx + ey * top_s, ztop]
    return {"yaw": yaw, "ex": ex, "ey": ey, "deck_z": deck_z, "front": front, "hinge": hinge, "depth": hinge_s - front_s, "angle": angle,
            "L": Lid, "half_w": 0.5 * (xr - xl), "top": topp,
            "info": {"yaw": round(math.degrees(yaw), 1), "deck": round(deck_z - TZ, 4), "front": np.round(front, 3).tolist(),
                     "hinge": np.round(hinge[:2], 3).tolist(), "depth": round(hinge_s - front_s, 3), "angle": round(math.degrees(angle), 1),
                     "L": round(Lid, 3), "w": round(xr - xl, 3), "top_z": round(ztop - TZ, 3)}}


def slab_shape(est, z_hint=None):
    """A flat thing (the closed laptop) from its hull: footprint rectangle of the top layer. -> dict(centre, long, short, yaw, top) ."""
    P = est.points
    if len(P) < 30:
        return None
    zt = float(np.percentile(P[:, 2], 99)) if z_hint is None else z_hint
    layer = P[P[:, 2] > zt - 0.012]
    c, L, S, yaw = rect_of(layer[:, :2])
    return {"centre": c, "long": L, "short": S, "yaw": yaw, "top": zt}


# ---------------------------------------------------------------------------------------------------- vertical laptop stand


def rack_shape(est):
    P = est.points
    if len(P) < 20:
        return None
    c, L, S, yaw = rect_of(P[:, :2])
    ztop = float(np.percentile(P[:, 2], 99))
    return {"centre": c, "long": L, "short": S, "yaw": yaw, "axis": np.array([math.cos(yaw), math.sin(yaw)]), "top": ztop,
            "info": {"c": np.round(c, 4).tolist(), "L": round(L, 3), "S": round(S, 3), "yaw": round(math.degrees(yaw), 1), "h": round(ztop - TZ, 3)}}


