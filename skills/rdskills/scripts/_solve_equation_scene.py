"""The scene of "complete the equation" from images (helper of the solve_equation script): the row of pads and what lies on each, the
loose pieces and what each one reads. Inputs are RGB images with their camera poses (wrist camera = forward kinematics x hand-eye
calibration) and the calibrated table plane; SAM 3 finds the things, _solve_equation_read reads them. No benchmark assets, no layout.

Kinds of things, found by generic prompts: numerals ("number"), symbol discs ("button": a round token with a symbol printed on it),
pads (a round coaster; the equation is written on a row of them, one symbol per pad, one pad left empty).
A piece about to be picked (or a numeral on a pad read unsurely) is looked at again from straight above it and read with the library's
glyphs_flat (close_read_job): from a centred top-down look that reader is far surer than any reading of the survey's off-centre views.
- SAM 3's masks of small things are filled in (the holes of 0 6 8 9 vanish) and soft at the edges: each mask is redrawn from colour
  inside a margin around it (a piece is one colour: the pixels nearer the piece's own median colour than the surroundings).
- A mask that touches the image border or the robot's own fingers may be cut: it is used only when no whole view exists.
- Outlines are taken as the footprint of an upright body (planar.footprint: the side walls a camera sees off its axis are cut away).
- Pads: the round coaster detections of one common size that lie on one line (the row); symbol discs: round dark detections.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import calib
from .. import glyphs_flat as GF
from .. import planar as PL
from .. import seg as SG
from ..cameras import topview
from . import _solve_equation_read as RD

TZ = calib.TABLE_Z
# generic object words only (no colour or material: random mode re-randomises them); "button" is the word SAM 3 ties to the symbol
# tokens best (held-out survey images: 48 symbol tokens, 1 pad), the rest is told apart by roundness, size and place
PROMPTS = {"num": ("number",), "disc": ("button",), "pad": ("coaster",)}
# heights of thin flat things used to take their outlines (toy numerals ~1.5 cm, tokens and coasters thinner). Only the outline's
# scale (a few %) and small offsets depend on them; the grasp and the place measure the real heights.
ZK = {"num": 0.013, "disc": 0.007, "pad": 0.004}
SCORE = {"num": 0.25, "disc": 0.45, "pad": 0.3}  # "button" also finds a pad now and then, at 0.35-0.4 (symbol tokens: 0.5-0.85)
BORDER = 4  # px: a mask this close to the image border is cut


class Thing:
    """One physical thing seen in one or more images."""

    def __init__(self, kind, xy):
        self.kind, self.xy = kind, np.asarray(xy, dtype=np.float64)
        self.obs = []  # [(view index, mask, score, cut, px area)]
        self.r = None  # radius (pads, discs)
        self.on = None  # index of the pad it lies on (pieces)
        self.reading = None  # numerals: {digit: (score, angle)}; discs: (name, conf, yaw)
        self.probs = None  # {symbol: probability}
        self.angle = 0.0  # deg, counter-clockwise from upright as seen from above
        self.box_centre = None  # where its centre is (numerals: centre of the glyph's box in the upright frame), world xy
        self.up = None  # the outline that was read (rows: far at the top)
        self.info = {}

    def best(self):
        """The observation to measure from: whole (not cut), largest in pixels."""
        if not self.obs:
            return None
        return max(self.obs, key=lambda o: (not o[3], o[4]))

    def summary(self):
        d = {"kind": self.kind, "xy": [round(float(v), 4) for v in self.xy]}
        if self.r is not None:
            d["r"] = round(float(self.r), 4)
        if self.on is not None:
            d["on"] = self.on
        if self.probs:
            top = sorted(self.probs.items(), key=lambda kv: -kv[1])[:3]
            d["read"] = [(k, round(v, 3)) for k, v in top]
            d["angle"] = round(float(self.angle), 1)
        d.update(self.info)
        return d


# ---------------------------------------------------------------------------------------------------------------- masks
def refine(rgb, m, margin=5):
    """Redraw a mask from colour: inside `margin` px around it, a pixel belongs to the piece when its colour is nearer the piece's own
    (median of the mask's core) than the surroundings' (median of a ring just outside the mask) — CIELAB chroma, lightness at a
    quarter weight (shading changes lightness most). Holes of the piece show the surroundings and come back; dark shading on the piece
    stays piece. Parts of at least a tenth of the biggest are kept (a highlight can split a glossy piece)."""
    m8 = m.astype(np.uint8)
    core = cv2.erode(m8, np.ones((3, 3), np.uint8)).astype(bool)
    if core.sum() < 20:
        core = m
    ring = cv2.dilate(m8, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)).astype(bool)
    outside = cv2.dilate(m8, np.ones((2 * margin + 7, 2 * margin + 7), np.uint8)).astype(bool) & ~ring
    if outside.sum() < 20:
        return m
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    w = np.array([0.25, 1.0, 1.0], np.float32)
    ref_p, ref_b = np.median(lab[core], 0), np.median(lab[outside], 0)
    d_p = np.linalg.norm((lab - ref_p) * w, axis=-1)
    d_b = np.linalg.norm((lab - ref_b) * w, axis=-1)
    out = ring & (d_p < d_b)
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(out, 8)
    if n <= 1:
        return m
    big = st[1:, cv2.CC_STAT_AREA].max()
    out = np.isin(lab_, [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.1 * big])
    if out.sum() < 0.5 * m.sum() or out.sum() > 1.6 * m.sum():
        return m  # the colour split failed (the piece's colour is not apart from its surroundings): keep SAM's mask
    return out


def _cut(m, self_mask, b=BORDER):
    if m[:b].any() or m[-b:].any() or m[:, :b].any() or m[:, -b:].any():
        return True
    if self_mask is not None:
        near = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        return bool((near & self_mask).any())
    return False


def _detect(views, seg):
    """SAM 3 on every view; masks of each kind with their table-plane centres. -> [(kind, view index, mask, score, xy, cut, area)]"""
    texts = sorted({t for ps in PROMPTS.values() for t in ps})
    dets = []
    for vi, (cam, rgb, self_mask) in enumerate(views):
        res = seg.many(rgb, texts, 0.1, 40)
        for kind, ps in PROMPTS.items():
            cands = []
            for t in ps:
                sc, ms = res[t]
                for s, m in zip(sc, ms):
                    if s < SCORE[kind]:
                        continue
                    if self_mask is not None:
                        m = m & ~self_mask
                    a = int(m.sum())
                    if a < 40 or a > 0.25 * m.size:
                        continue
                    cands.append((float(s), m))
            cands.sort(key=lambda c: -c[0])
            for s, m in SG.dedup(cands, 0.6):
                P = cam.mask_points_on_plane(m, TZ + ZK[kind])
                P = P[np.isfinite(P).all(1)]
                if len(P) < 20:
                    continue
                if np.ptp(P[:, 0]) > 0.16 or np.ptp(P[:, 1]) > 0.16:
                    continue  # bigger than anything a hand moves here: the table edge, a shadow, an arm
                xy = np.median(P, 0)[:2]
                dets.append((kind, vi, m, s, xy, _cut(m, self_mask), a))
    return dets


def _merge(dets, kind, radius):
    """Detections of one kind in all views -> Things (one per place)."""
    things = []
    for d in sorted([d for d in dets if d[0] == kind], key=lambda d: (d[5], -d[6])):  # whole and big first
        k, vi, m, s, xy, cut, a = d
        hit = next((t for t in things if np.linalg.norm(t.xy - xy) < radius), None)
        if hit is None:
            hit = Thing(kind, xy)
            things.append(hit)
        hit.obs.append((vi, m, s, cut, a))
    return things


def _filled(m):
    m8 = m.astype(np.uint8)
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(m8), cnts, -1, 1, -1).astype(bool)


def _circle_of(cam, m, z, centre):
    """(centre xy, radius, fill) of a mask's filled outline on the plane z."""
    r = PL.plane_raster(cam, _filled(m), z, centre, 0.22, 0.001)
    cnts, _ = cv2.findContours(r.img.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 8:
        return None
    (u, v), rad = cv2.minEnclosingCircle(c)
    fill = cv2.contourArea(c) / max(math.pi * rad * rad, 1e-6)
    return r.to_world(np.array([u]), np.array([v]))[0], rad * r.res, float(fill)


def _lightness(rgb, m):
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)
    px = lab[m]
    return float(np.median(px[:, 0])) if len(px) else 0.0


def _round(things, views, kind, min_fill=0.8):
    """Round things: circle fit from a whole view (fill >= min_fill). -> Things with xy, r, info L (lightness)."""
    out = []
    for t in things:
        whole = [o for o in t.obs if not o[3]]
        if not whole:
            continue
        vi, m, s, cut, a = max(whole, key=lambda o: o[4])
        c = _circle_of(views[vi][0], m, TZ + ZK[kind], t.xy)
        if c is None or c[2] < min_fill:
            continue
        t.xy, t.r = np.asarray(c[0], dtype=np.float64), float(c[1])
        t.info.update(fill=round(c[2], 2), L=round(_lightness(views[vi][1], m), 1), sam=round(s, 2))
        out.append(t)
    return out


def _same_size(things, tol=0.10):
    """The largest group of things of one size (pads of a row are all alike; so are symbol discs)."""
    if not things:
        return []
    best = []
    for t in things:
        g = [u for u in things if abs(u.r - t.r) <= tol * t.r]
        if len(g) > len(best):
            best = g
    return best


def _row(pads, tol=0.02):
    """The pads on one line (most pads within tol of a line through two of them), ordered along it (left to right as the robot
    reads: the direction with +x). -> (pads, unit direction)."""
    if len(pads) < 2:
        return pads, np.array([1.0, 0.0])
    C = np.array([p.xy for p in pads])
    best = None
    for i in range(len(pads)):
        for j in range(i + 1, len(pads)):
            u = C[j] - C[i]
            if np.linalg.norm(u) < 1e-6:
                continue
            u = u / np.linalg.norm(u)
            nrm = np.array([-u[1], u[0]])
            inl = np.abs((C - C[i]) @ nrm) < tol
            if best is None or inl.sum() > best[0].sum():
                best = (inl, u)
    inl, u = best
    P = C[inl]
    c0 = P.mean(0)
    _, _, vt = np.linalg.svd(P - c0)
    u = vt[0] if vt[0][0] >= 0 else -vt[0]
    row = [p for p, k in zip(pads, inl) if k]
    row.sort(key=lambda p: float((p.xy - c0) @ u))
    return row, u


# ---------------------------------------------------------------------------------------------------------------- reading
HOLES_PX = 40  # a glyph at least this tall in the image shows its holes reliably


def _outline(obs, views, height, xy, z0):
    """One observation's outline on the table (or pad): colour-refined mask, footprint of an upright body of `height` standing on the
    plane z0. -> (Raster, glyph height in image px)."""
    vi, m, s, cut, a = obs
    cam, rgb, self_mask = views[vi]
    mr = refine(rgb, m)
    F = PL.footprint([(cam, mr, None)], height, xy, span=0.11, res=0.0005, table_z=z0)
    ys, xs = np.nonzero(mr)
    (_, _), (w, h), _ = cv2.minAreaRect(np.stack((xs, ys), 1).astype(np.float32))
    return F, max(w, h)


def _read_numeral(t, views, z0):
    """Read a numeral from every whole view it has (or its best cut one), the scores weighted by how large it is in each image; the
    angles and the outline come from the largest view."""
    obs = [o for o in t.obs if not o[3]] or [t.best()]
    outs = [(o,) + _outline(o, views, ZK["num"], t.xy, z0) for o in obs]
    amax = max(float(F.img.sum()) for _, F, _ in outs)
    acc, wsum, best = {}, 0.0, None
    for o, F, hpx in outs:
        if F.img.sum() < max(50.0, 0.6 * amax):
            continue  # much smaller than in another view: a partial mask
        up = F.img[::-1]  # rows: far (+y) at the top, as the robot reads
        rd = RD.read_digit(up, use_holes=hpx >= HOLES_PX)
        if not rd:
            continue
        w = float(np.clip(hpx, 10.0, 80.0))
        wsum += w
        for d, (sc, a) in rd.items():
            acc[d] = acc.get(d, 0.0) + w * sc
        if best is None or hpx > best[0]:
            best = (hpx, o, F, up, rd)
    if best is None:
        return
    hpx, o, F, up, rd = best
    t.reading = {d: (acc[d] / wsum, rd[d][1]) for d in acc}
    t.up = up
    rk = RD.digit_ranking(t.reading)
    t.probs = RD.digit_probs(t.reading)
    d, adj, raw, ang = rk[0]
    t.angle = ang
    t.info.update(view=int(o[0]), cut=bool(o[3]), n_views=len(obs), hpx=round(float(hpx)),
                  top2=[(int(x[0]), round(x[2], 3), round(x[3], 1)) for x in rk[:2]])
    # the centre of the glyph's box once turned upright (world xy): what goes on the centre of a pad
    ys, xs = np.nonzero(up)
    P = np.stack((xs, -ys), 1).astype(np.float64)  # px, y up
    c0 = P.mean(0)
    th = math.radians(-ang)
    Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    Q = (P - c0) @ Rm.T
    bc = Rm.T @ (0.5 * (Q.min(0) + Q.max(0))) + c0
    n = up.shape[0]
    t.box_centre = F.to_world(np.array([bc[0]]), np.array([n - 1 + bc[1]]))[0]
    t.xy = F.centroid()


def _read_disc(t, views, z_top):
    vi, m, s, cut, a = t.best()
    cam, rgb = views[vi][0], views[vi][1]
    rad = t.r or 0.03
    res = 0.0005
    patch, valid = topview(rgb, cam, t.xy, 0.0, z_top, (2.2 * rad, 2.2 * rad), res)
    patch, valid = patch[::-1].copy(), valid[::-1].copy()
    n = patch.shape[0]
    disc = np.zeros((n, n), np.uint8)
    cv2.circle(disc, (n // 2, n // 2), int(0.80 * rad / res), 1, -1)
    disc = disc.astype(bool) & valid
    name, conf, yaw = RD.symbol_on_disc(RD.light_marks(patch, disc), disc)
    t.reading = (name, conf, yaw)
    t.probs = {name: 1.0} if name else {}
    t.angle = float(yaw)
    t.box_centre = t.xy.copy()
    t.info.update(view=int(vi), cut=bool(cut))


def _complete_row(pads, u, pieces, max_end=2):
    """Pads carrying a piece are sometimes not found as coasters (a dark disc covers most of one). Where the row's own spacing puts a
    pad (in a gap of the row, or one or two steps beyond its ends) and a disc or numeral lies there on the row's line, that piece is
    taken to be on a pad there. -> the pads with these added (info virtual), ordered along the row."""
    if len(pads) < 2:
        return pads
    c0 = pads[0].xy
    pr = np.array([float((p.xy - c0) @ u) for p in pads])
    gaps = np.diff(pr)
    s = float(np.median(gaps[gaps < 1.4 * gaps.min()]))
    nrm = np.array([-u[1], u[0]])
    rad = float(np.median([p.r for p in pads]))
    free = [t for t in pieces if t.on is None]

    def piece_at(c, near, off):
        best = None
        for t in free:
            d = np.linalg.norm(t.xy - c)
            if d < near * s and abs(float((t.xy - c0) @ nrm)) < off and (best is None or d < best[0]):
                best = (d, t)
        return None if best is None else best[1]

    def virtual(c, end):
        v = Thing("pad", c)
        v.r = rad
        v.info["virtual"] = end or "gap"
        return v

    out = list(pads)
    for k in range(len(pads) - 1):
        n = int(round(gaps[k] / s))
        for j in range(1, n):
            c = pads[k].xy + u * (gaps[k] * j / n)
            if piece_at(c, 0.35, 0.02) is not None:
                out.append(virtual(c, None))
    for sign, end, name in ((-1.0, pads[0], "left"), (1.0, pads[-1], "right")):
        for j in range(1, max_end + 1):  # beyond the ends a loose piece may lie near the line by chance: stricter
            c = end.xy + sign * j * s * u
            if piece_at(c, 0.2, 0.012) is None:
                break
            out.append(virtual(c, name))
    out.sort(key=lambda p: float((p.xy - c0) @ u))
    return out


def detect_job(views):
    """SAM 3 on all views (the GPU part of the parse)."""
    return _detect(views, SG.segmenter())


def scene_job(views, dets, pad_h=0.005):
    """The rest of the parse (CPU): merge, fit, read. views: [(Cam, rgb, self mask or None)]; dets from detect_job.
    -> dict(pads, row, pieces, row_dir, info): pads ordered along the row (left to right as the robot reads); row: per pad the Thing
    on it or None; pieces: loose Things."""
    discs = _same_size(_round(_merge(dets, "disc", 0.03), views, "disc"))
    pads = _round(_merge(dets, "pad", 0.035), views, "pad")
    # a round thing the size of a symbol disc where a disc is, is that disc (the coaster prompt finds the discs too)
    pads = [p for p in pads if not any(np.linalg.norm(p.xy - d.xy) < 0.5 * d.r and p.r < 1.15 * d.r for d in discs)]
    pads = _same_size(pads)
    pads, u = _row(pads)
    if pads and discs and np.median([p.r for p in pads]) < 1.1 * np.median([d.r for d in discs]):
        pads = []  # the "pads" are the discs themselves: no row seen
    nums = _merge(dets, "num", 0.03)
    # the light symbol printed on a disc is not a numeral
    nums = [t for t in nums if not any(np.linalg.norm(t.xy - d.xy) < 0.8 * d.r for d in discs)]
    n_found = len(pads)
    pads = _complete_row(pads, u, nums + discs)
    info = {"n_det": len(dets), "n_num": len(nums), "n_disc": len(discs), "n_pad": n_found, "n_virtual": len(pads) - n_found,
            "row_deg": round(math.degrees(math.atan2(u[1], u[0])), 1)}
    if pads:
        info["pad_r"] = round(float(np.median([p.r for p in pads])), 4)
    row = [None] * len(pads)
    for k, p in enumerate(pads):
        best = None
        for t in nums + discs:
            dd = np.linalg.norm(t.xy - p.xy)
            if t.on is None and dd < 0.6 * p.r and (best is None or dd < best[0]):
                best = (dd, t)
        if best is not None:
            row[k] = best[1]
            best[1].on = k
    for t in nums:
        _read_numeral(t, views, TZ + (pad_h if t.on is not None else 0.0))
    for t in discs:
        _read_disc(t, views, TZ + (pad_h if t.on is not None else 0.0) + ZK["disc"])
    pieces = [t for t in nums + discs if t.on is None and t.probs]
    return {"pads": pads, "row": row, "pieces": pieces, "row_dir": u, "info": info}


def variants(scene):
    """The scene, and the scene without the pads added beyond the row's ends (their pieces loose again), most complete first."""
    out = [scene]
    ends = {p.info.get("virtual") for p in scene["pads"]} & {"left", "right"}
    for drop in [{"left"}, {"right"}, {"left", "right"}]:
        if not drop <= ends:
            continue
        keep = [k for k, p in enumerate(scene["pads"]) if p.info.get("virtual") not in drop]
        freed = [t for k, t in enumerate(scene["row"]) if k not in keep and t is not None and t.probs]
        out.append(dict(scene, pads=[scene["pads"][k] for k in keep], row=[scene["row"][k] for k in keep], pieces=scene["pieces"] + freed))
    return out


def parse_job(views, pad_h=0.005):
    """detect_job + scene_job in one call (development tools)."""
    return scene_job(views, detect_job(views), pad_h)


def look_job(view, kind, xy, pad_h=0.0):
    """A close look at one piece: the detection of `kind` nearest xy in this one view, read. -> Thing (obs view index 0) or None."""
    dets = _detect([view], SG.segmenter())
    things = _merge(dets, kind, 0.03)
    if kind == "disc":
        things = _round(things, [view], "disc")
    things = [t for t in things if np.linalg.norm(t.xy - np.asarray(xy)) < 0.05]
    if not things:
        return None
    t = min(things, key=lambda t: (all(o[3] for o in t.obs), np.linalg.norm(t.xy - np.asarray(xy))))  # a whole one first
    if kind == "num":
        _read_numeral(t, [view], TZ + pad_h)
    else:
        _read_disc(t, [view], TZ + pad_h + ZK["disc"])
    return t if t.probs else None


def row_dists(scene):
    """Per pad: {symbol: probability} of what is on it ({} = empty)."""
    return [dict(t.probs) if t is not None and t.probs else {} for t in scene["row"]]


def choose(scene, k=6, skip=()):
    """choose_row on the scene and on its variants without the pads added beyond the row's ends; the first variant whose row reads
    as an equation with an answer that some loose piece can be. -> (candidates, info)."""
    last = None
    for v in variants(scene):
        out, info = choose_row(v, k, skip)
        if out:
            if v is not scene:
                info["variant"] = len(v["pads"])
                scene.update(pads=v["pads"], row=v["row"], pieces=v["pieces"])
            return out, info
        last = last or (out, info)
    return last


def choose_row(scene, k=6, skip=()):
    """The loose pieces that would complete the row, best first: [(probability, Thing, symbol, slot)]. The probability combines the
    readings of the row (the most probable readings that have an answer) and the piece's own reading; symbol is the answer the piece
    most probably is."""
    empty = [k_ for k_, t in enumerate(scene["row"]) if t is None]
    if len(empty) != 1:
        return [], {"empty": empty}
    miss = empty[0]
    rows = RD.best_rows(row_dists(scene), miss, k=k)
    if not rows:
        return [], {"empty": empty, "rows": 0}
    tot = sum(p for p, _, _ in rows)
    out = []
    for t in scene["pieces"]:
        if any(t is x for x in skip):
            continue
        contrib = {}
        for p, tokens, ans in rows:
            for a in ans:
                contrib[a] = contrib.get(a, 0.0) + p / tot * t.probs.get(a, 0.0)
        pr = sum(contrib.values())
        if pr > 1e-4:
            out.append((pr, t, max(contrib, key=contrib.get), miss))
    out.sort(key=lambda o: -o[0])
    info = {"miss": miss, "rows": [(round(p / tot, 3), [str(x) for x in tk], [str(a) for a in ans]) for p, tk, ans in rows[:3]]}
    return out, info


# ---------------------------------------------------------------------------------------------------------------- close looks
def close_read_job(cam, rgb, mask, h, centre):
    """A numeral seen from straight above it (a centred top-down wrist look): its outline on the plane of its top face (the mask redrawn
    from colour, which brings back the holes SAM 3 fills) and its reading with glyphs_flat (value, heading of its up, scores of all ten
    values with the reader-facing prior). As the arrange_largest_number port reads its tiles. -> (Raster, reading or None)."""
    m = GF.colour_refine(rgb, mask)
    r = PL.plane_raster(cam, m, TZ + h, np.asarray(centre, dtype=np.float64), 0.12, 0.0005)
    if r.img.sum() < 200:
        return r, None
    g = GF.glyph_of(r)
    rd = GF.read(g)
    if rd is not None:
        rd["up_deg"] = GF.refine_up(g, rd["value"], rd["up_deg"])
        vs, us = np.nonzero(mask)
        rd["centred"] = bool(len(us) and math.hypot(us.mean() - 320.0, vs.mean() - 240.0) < 200.0 and not _cut(mask, None))
    return r, rd


def probs_of_scores(scores, tau=0.025):
    """{digit: probability} from glyphs_flat's ten scores (soft maximum, temperature tau)."""
    sc = np.asarray(scores, dtype=np.float64)
    w = np.exp((sc - sc.max()) / tau)
    w /= w.sum()
    return {d: float(w[d]) for d in range(10)}
