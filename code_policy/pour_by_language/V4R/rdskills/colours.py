"""Colour grounding for an instruction that names things by colour ('the blue block', 'red, green and yellow'): find every thing the
noun fits in the head image and give each named colour word its own thing (one-to-one).

How: SAM 3 on one head image with the plain noun and with '<colour> <noun>' for every named colour (one vision encoding); masks of the
same thing found by several prompts are merged; masks that cover several other masks (two things in one mask) are dropped. Each thing
gets its colour from the lit part of its mask (circular mean hue of the brightest, saturated pixels). The words are then matched to
the things by the cheapest one-to-one assignment, cost = how far the thing's hue is from the word's usual hue (generic colour
knowledge, OpenCV hue units 0-180) minus SAM 3's score for '<colour> <noun>' on it. Matching all words at once instead of naming each
thing on its own makes neighbouring colours safe: an orange thing whose hue is between the usual orange and yellow still gets 'orange'
when the other named thing is the yellow one.

  things, pick, info = yield from ctx.call(ground_job, ctx.head, rgb, "block", ["red", "green", "blue"], robot_mask)

Merged 2026-11-10 from acct2-stack_blocks_by_language's `_stack_blocks_by_language_ground.py`, unchanged, after its held-out
validation (60/60). Nothing here knows a task, an asset or a layout.
"""

from __future__ import annotations

import itertools
import math

import cv2
import numpy as np

from . import seg as SEG

# usual hue of colour words (OpenCV hue 0-180; generic colour knowledge, the centres of seg.COLOUR_HUES' ranges)
HUE = {"red": 0.0, "orange": 15.0, "yellow": 28.0, "golden": 26.0, "gold": 26.0, "green": 60.0, "cyan": 92.0, "blue": 115.0,
       "purple": 140.0, "violet": 140.0, "magenta": 155.0, "pink": 165.0}
# colour words without a hue: (saturation range, value range) they mean
GREYS = {"white": ((0, 60), (170, 256)), "grey": ((0, 50), (60, 190)), "gray": ((0, 50), (60, 190)), "black": ((0, 256), (0, 60)),
         "silver": ((0, 40), (120, 230))}


def hue_of(rgb, mask):
    """(circular mean hue of the lit, coloured pixels, median saturation, median value) of a mask; hue None when it is grey."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    px = hsv[mask].astype(np.float64)
    if len(px) < 10:
        return None, 0.0, 0.0
    s_med, v_med = float(np.median(px[:, 1])), float(np.median(px[:, 2]))
    lit = px[px[:, 2] >= np.percentile(px[:, 2], 50)]  # the lit faces: shading moves hue least there
    col = lit[lit[:, 1] >= 60]
    if len(col) < 5:
        return None, s_med, v_med
    ang = col[:, 0] * (2 * math.pi / 180.0)
    h = math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0
    return h % 180.0, s_med, v_med


def colour_cost(word, hue, sat, val):
    """How badly a thing of this colour fits the word (0 = typical, ~1 = clearly another colour)."""
    w = word.lower()
    if w in HUE:
        if hue is None:
            return 2.0
        d = abs((hue - HUE[w] + 90.0) % 180.0 - 90.0)
        return min(3.0, d / 15.0)
    if w in GREYS:
        (s0, s1), (v0, v1) = GREYS[w]
        return (0.0 if s0 <= sat < s1 else 1.0) + (0.0 if v0 <= val < v1 else 1.0)
    return 0.5  # an unknown word: SAM 3's score decides


def ground_job(cam, rgb, noun, words, exclude, threshold=0.1, min_area=40, max_area=60000, same_iou=0.6):
    """-> (things, pick, info): things = [dict(mask, xy, score (noun), scores {word: SAM score for '<word> <noun>'}, hue, sat, val)],
    pick = {word: index into things or None}. Runs in a worker thread (no agent state)."""
    seg = SEG.segmenter()
    prompts = [noun] + [f"{w} {noun}" for w in words]
    res = seg.many(rgb, prompts, threshold, min_area)

    def cands(text):
        out = []
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if exclude is not None:
                m = m & ~exclude
            a = int(m.sum())
            if a < min_area or a > max_area:
                continue
            ok, xy = SEG.on_table(cam, m)
            if ok:
                out.append((float(s), m, np.asarray(xy)))
        return out

    def same(m, t):
        """m and thing t are the same thing: they overlap a lot, or one lies inside the other (a part of it: SAM 3 gives a colour
        prompt's partial masks of a thing beside its whole mask)."""
        inter = float((m & t["mask"]).sum())
        return inter > same_iou * float((m | t["mask"]).sum()) or inter > 0.8 * min(float(m.sum()), float(t["mask"].sum()))

    things = []
    for s, m, xy in cands(noun):  # the things the noun fits, best first
        hit = next((t for t in things if same(m, t)), None)
        if hit is None:
            things.append({"mask": m, "xy": xy, "score": s, "scores": {}})
        else:
            hit["score"] = max(hit["score"], s)
    for j, w in enumerate(words):  # '<colour> <noun>': a score for the thing it lands on; a new thing only where the noun found none
        for s, m, xy in cands(prompts[j + 1]):
            hits = [t for t in things if same(m, t)]
            if hits:
                for t in hits:
                    t["scores"][w] = max(t["scores"].get(w, 0.0), s)
            else:
                things.append({"mask": m, "xy": xy, "score": 0.0, "scores": {w: s}})
    # a mask over two or more other confident things that hardly overlap each other is several things at once (SAM 3 merged neighbours)
    keep = []
    for i, t in enumerate(things):
        inside = [o for j, o in enumerate(things) if j != i and max(o["score"], max(o["scores"].values(), default=0.0)) >= 0.5
                  and (o["mask"] & t["mask"]).sum() > 0.8 * o["mask"].sum() and o["mask"].sum() < 0.7 * t["mask"].sum()]
        merged = any(SEG.iou(a["mask"], b["mask"]) < 0.2 for k, a in enumerate(inside) for b in inside[k + 1:])
        if not merged:
            keep.append(t)
    things = keep
    for t in things:
        t["hue"], t["sat"], t["val"] = hue_of(rgb, t["mask"])
    # one-to-one: every word gets a different thing (the cheapest total); a word may stay unmatched if nothing fits at all
    n, k = len(things), len(words)
    cost = np.zeros((n, k))
    for i, t in enumerate(things):
        for j, w in enumerate(words):
            cost[i, j] = colour_cost(w, t["hue"], t["sat"], t["val"]) - t["scores"].get(w, 0.0) - 0.3 * t["score"]
    best, choice = None, None
    if n:
        for perm in itertools.permutations(range(n), min(n, k)):
            c = sum(cost[i, j] for j, i in enumerate(perm))
            if best is None or c < best:
                best, choice = c, perm
    pick = {w: None for w in words}
    if choice is not None:
        for j, i in enumerate(choice):
            if cost[i, j] < 1.6:  # a thing that clearly has another colour is not taken for this word
                pick[words[j]] = i
    info = {"n_things": n, "cost": None if best is None else round(float(best), 3),
            "things": [(round(float(t["xy"][0]), 3), round(float(t["xy"][1]), 3), None if t["hue"] is None else round(t["hue"], 1),
                        round(t["score"], 2), {w: round(v, 2) for w, v in t["scores"].items()}) for t in things]}
    return things, pick, info
