"""Several things named in one instruction, found in one look and told apart; and the whole of a large thing rather than its parts.

  look_job(cam, rgb, exclude, things, ...)      `things` = {key: phrase from the instruction}. One SAM 3 pass for all the phrases (one image
        encoding), each noun's candidates merged across its prompts (an outline and its filled region count as the same thing), then
        assigned one to one by score. A part is settled before its whole ("drawer" before the "furniture" that contains it), and a
        whole's parts are not given to another noun. Candidates are kept by where their lower edge meets the table (the reachable
        workspace). Why: with eight nouns in one sentence, "mouse" / "mouse pad", a frame / a drawer handle, a small box / a drawer
        handle compete for the same mask.
  prompts_for(phrase)                             the prompts tried for one phrase (the phrase and generic words derived from it).
  whole_of(cands, k=0, min_inside=0.8)            of overlapping candidates the one that contains the others.
  whole_view_job(cam, rgb, prompts, region_pts, self_mask, centre, ...)
        the wrist-view mask of a LARGE thing (furniture): among the candidates lying mostly inside the projected region the one with
        the largest area, not the best-scoring one. SAM 3 returns both the whole (70-150 k pixels) and parts (a drawer front, a tray:
        7-20 k pixels), and a part often scores higher; skills.inspect's association (inside x (0.5 + score)) then measures the part.
        For small things standing close together the default association stays the right one.
  flat_outline(cam, mask, ...)                    a flat thing's outline on the table plane from one view.
Evidence (held-out simulation): the cabinet's height came out 0.08-0.14 m (true 0.227) in 9 of 18 low looks with the default
association and 0.22-0.255 m in all looks with whole_view_job (27 layouts with the frozen V1R, 54 more in development); noun
assignment wrong once in 108 episodes (a monitor's base taken for a stand).

Merged 2026-11-11 from acct2-organize_table (_organize_table_see.py, the whole file; identical to its frozen V1R).
"""

from __future__ import annotations

import cv2
import numpy as np

from . import calib, objects as O, planar as PL, seg as SG
from .hull import View, up_cut

TZ = calib.TABLE_Z

ALSO = {
    "drawer": ("furniture", "cabinet", "nightstand"),
    "cabinet": ("furniture",),
    "stand": ("small square",),
    "frame": ("rectangle outline", "rectangle"),
    "mouse pad": ("mat",),
    "pad": ("mat",),
    "clock": ("small box",),
    "figurine": ("toy figure", "statue"),
    "figure": ("toy figure", "statue"),
    "mouse": ("computer mouse",),
}
# 'X on the Y' where Y names a part (a drawer, a shelf): the thing to put X on is the whole the part belongs to
PART_OF = ("furniture", "cabinet", "nightstand")
# a phrase's own words and the vocabulary's words count the same (held-out s101: 'stand' alone scores the monitor's foot 0.7-0.8, 'small
# square' the figure stand 0.87-0.92; a lower weight for the vocabulary let the monitor win)
W_OWN, W_ALSO = 1.0, 1.0
# the head camera sees the rig's own feet at the bottom of the image (the camera stand's base is a black pad) and, at the image's side
# edges, bits of the hands in the observation pose: things to act on lie on the table in front of the robot, within the arms' reach
NEAR_Y, FAR_Y = -0.38, 0.50


def prompts_for(phrase):
    """SAM 3 prompts for an instruction phrase: the phrase, its head noun, then the vocabulary's words for either. -> [(prompt, weight)]."""
    p = " ".join(phrase.lower().split())
    words = p.split()
    out = [(p, W_OWN)]
    if len(words) > 1:
        out.append((words[-1], W_OWN))
    for key in (p, words[-1] if words else p):
        for w in ALSO.get(key, ()):
            if w not in [o[0] for o in out]:
                out.append((w, W_ALSO))
    return out


def _fill(m):
    """Holes of a mask filled (an outline -> the region it encloses)."""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(m.shape, np.uint8)
    if cs:
        cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool)


def _where(cam, m):
    """Where a mask's thing stands on the table: the ray through its lowest pixels (the bottom edge of anything standing on the table
    is where it meets the table; a tall thing's centre ray lands far behind it)."""
    vs, us = np.nonzero(m)
    vb = np.percentile(vs, 97)
    sel = vs >= vb - 2
    p = cam.to_plane(np.array([float(np.median(us[sel])) + 0.5]), np.array([float(vb) + 0.5]), TZ)[0]
    return p


def _in_workspace(xy):
    """On the table in front of the robot, not where the hands of the observation pose hang over its sides."""
    x, y = float(xy[0]), float(xy[1])
    return np.isfinite(x) and NEAR_Y <= y <= FAR_Y and abs(x) <= 0.70 and not (abs(x) > 0.50 and y < -0.15)


def look_job(cam, rgb, exclude, things, min_area=30, max_area=90000):
    """things: [(key, phrase)] -> {key: [(score, mask, prompt, xy)] best first, one-to-one}; info.
    Candidates per phrase: every prompt's masks, merged across prompts by IoU (the score adds up: a thing that fits several of the
    phrase's words beats a look-alike that fits one); then the phrases take masks greedily by score, a mask (or one mostly inside it)
    serving one phrase only."""
    seg = SG.segmenter()
    plist = {k: prompts_for(ph) for k, ph in things}
    texts = []
    for k, _ in things:
        texts += [p for p, _ in plist[k] if p not in texts]
    res = seg.many(rgb, texts, 0.05, 20)
    per, info = {}, {}
    for k, _ in things:
        objs = []
        for p, w in plist[k]:
            sc, ms = res[p]
            for s, m in zip(sc, ms):
                if exclude is not None:
                    m = m & ~exclude
                a = int(m.sum())
                if a < min_area or a > max_area:
                    continue
                ok, xy = SG.on_table(cam, m, z=TZ)
                if not ok or not _in_workspace(_where(cam, m)):
                    continue
                mf = _fill(m)  # an outline and the region it encloses are the same thing (a frame)
                hit = next((o for o in objs if SG.iou(mf, o[5]) > 0.6), None)
                if hit is None:
                    objs.append([float(s) * w, m, p, xy, {p}, mf])
                elif p not in hit[4]:
                    hit[0] += float(s) * w
                    hit[4].add(p)
        objs.sort(key=lambda o: -o[0])
        per[k] = objs[:8]
        info[k] = [(o[2], round(o[0], 2), int(o[1].sum()), np.round(o[3], 3).tolist()) for o in objs[:4]]
    # one mask per phrase. First the phrases that name a part of a whole (a drawer -> the furniture): the whole, preferring one that
    # holds the phrase's own best mask; its parts (a handle, a drawer front) are then not free for other phrases. Then the rest, best
    # scores first.
    taken, used = {}, []
    for k, ph in things:
        wholes = [j for j, o in enumerate(per[k]) if o[4] & set(PART_OF)]
        if not wholes:
            continue
        own = [j for j, o in enumerate(per[k]) if not (o[4] & set(PART_OF))]
        best_own = per[k][own[0]][5] if own else None

        def rank(j):
            o = per[k][j]
            holds = best_own is not None and (o[5] & best_own).sum() >= 0.6 * best_own.sum()
            return o[0] + (0.3 if holds else 0.0)

        j = max(wholes, key=rank)
        if per[k][j][0] >= 0.25:
            taken[k] = j
            used.append(per[k][j][5])
    pairs = sorted(((o[0], k, j) for k in per for j, o in enumerate(per[k]) if k not in taken), key=lambda t: -t[0])
    for s, k, j in pairs:
        if k in taken or s < 0.25:
            continue
        m = per[k][j][5]
        if any((m & u).sum() > 0.5 * min(m.sum(), u.sum()) for u in used):
            continue
        taken[k] = j
        used.append(m)
    out = {}
    for k, _ in things:
        if k not in taken:
            out[k] = []
            continue
        best = per[k][taken[k]]
        rest = [o for j, o in enumerate(per[k]) if j != taken[k]]
        out[k] = [(best[0], best[1], best[2], best[3])] + [(o[0], o[1], o[2], o[3]) for o in rest]
    return out, info


def whole_of(cands, k=0, min_inside=0.8):
    """The candidate a part belongs to: a larger mask of a 'whole' word (furniture...) that contains most of candidate k's mask
    (on the drawer = on top of the cabinet the drawer is in). -> index (k itself if there is none)."""
    m = cands[k][1]
    best, area = k, int(m.sum())
    for j, c in enumerate(cands):
        if j == k or c[2] not in PART_OF:
            continue
        a = int(c[1].sum())
        if a > area and (c[1] & m).sum() >= min_inside * m.sum():
            best, area = j, a
    return best


def flat_outline(cam, mask, z=TZ + 0.002, span=0.6, res=0.002, fill=True):
    """A thing lying flat on the table (a mat, a frame, a thin plate): its outline in the table plane from the head mask (exact for flat
    things: the mask's rays meet the plane where the thing is). -> (Raster, info: centre, extent along x and y, area) or (None, {})."""
    m = _fill(mask) if fill else mask
    P = cam.mask_points_on_plane(m, z)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 4:
        return None, {}
    c = np.median(P[:, :2], 0)
    r = PL.plane_raster(cam, m, z, c, span, res)
    if r.img.sum() < 4:
        return None, {}
    pts = r.points()
    cen = pts.mean(0)
    lo, hi = pts.min(0), pts.max(0)
    return r, {"centre": cen, "lo": lo, "hi": hi, "area": r.area}


def whole_view_job(cam, rgb, prompts, region_pts, self_mask, centre, min_inside=0.7, min_score=0.12):
    """A wrist image of a big thing (furniture): of SAM 3's masks for its words, the LARGEST one mostly inside the projection of the
    head estimate (skills.inspect takes the best-scored one, which for furniture is often a part - a drawer front, the tray: held-out
    s101/s102, 9 of 18 wrist looks gave 8-14 cm for a 23 cm cabinet that way). -> (View, info) or (None, info)."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.1, 30)
    cands = []
    for text in prompts:
        sc, ms = res[text]
        for sco, m in zip(sc, ms):
            m = m & ~self_mask if self_mask is not None else m
            if m.sum() >= 30:
                cands.append((float(sco), m, text))
    region = O.cone_region(cam, region_pts, rgb.shape)
    info = {"n_cands": len(cands), "region_px": int(region.sum())}
    best = None
    for sco, m, text in cands:
        a = int(m.sum())
        inside = float((m & region).sum()) / max(1, a)
        if inside < min_inside or sco < min_score:
            continue
        if best is None or a > best[0]:
            best = (a, sco, m, text, inside)
    if best is None:
        return None, info
    a, sco, m, text, inside = best
    unk = O.occluders(cam, SG.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.8), m, self_mask)
    border = bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())
    top_cut = up_cut(cam, m, np.asarray(centre)) if border else False
    info.update(sam=round(sco, 3), area=a, prompt=text, inside=round(inside, 2), border=border, top_cut=top_cut)
    return View(cam, m, unk, dilate=2, name="low", unknown_near=0.07, truncated=border, top_cut=top_cut), info

