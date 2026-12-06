"""Words of an ordered pouring instruction, and which seen thing each colour word names (pour_by_language helpers).

parse_pairs: 'from the first red bottle into the first black bowl, from the second ... and from the third ...' -> ordered
[Pair(order, src=Ref(words, noun), dst=Ref(words, noun))]. Ordinals give the order when present, else the sentence order.
(Adapted from an earlier mesh-based expert's instruction parser; nothing in it knows a task.)

name_things: one head image, SAM 3 for the noun and for '<words> <noun>' (rdskills.colours.ground_job: masks, merged duplicates),
then each phrase gets its own thing by the cheapest one-to-one assignment. The cost of a thing for a phrase is how far the thing's
median colour (CIELAB) is from the usual colour of the phrase's colour word (generic colour-name knowledge: standard sRGB values of
the names, not measured in this simulator) minus SAM 3's score for '<phrase> <noun>' on it. Matching all phrases at once keeps
neighbouring colours apart (a dark brown and a black thing: each goes to the word it is nearest to as a whole).
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import re

import cv2
import numpy as np

from .. import colours as C

ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "sixth": 5, "1st": 0, "2nd": 1, "3rd": 2, "4th": 3, "5th": 4, "6th": 5}
STOP = {"the", "a", "an", "of", "all"}
CLAUSE = re.compile(r"from\s+(.+?)\s+(?:into|in to|onto|to)\s+(.+?)(?=,|;|\.|\band\b|\bfrom\b|$)")

# usual sRGB of colour names (CSS / X11 colour names: generic knowledge, not this renderer's colours)
NAMED_RGB = {"red": (255, 0, 0), "green": (0, 128, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0), "orange": (255, 165, 0),
             "purple": (128, 0, 128), "violet": (238, 130, 238), "pink": (255, 192, 203), "magenta": (255, 0, 255), "cyan": (0, 255, 255),
             "turquoise": (64, 224, 208), "teal": (0, 128, 128), "navy": (0, 0, 128), "lime": (0, 255, 0), "olive": (128, 128, 0),
             "maroon": (128, 0, 0), "brown": (139, 69, 19), "beige": (245, 245, 220), "tan": (210, 180, 140), "gold": (255, 215, 0),
             "golden": (255, 215, 0), "silver": (192, 192, 192), "white": (255, 255, 255), "black": (0, 0, 0), "grey": (128, 128, 128),
             "gray": (128, 128, 128)}


@dataclass
class Ref:
    words: tuple  # the words before the noun ('red',) or ('dark', 'brown')
    noun: str

    @property
    def phrase(self):
        return " ".join(self.words)

    def text(self):
        return " ".join(self.words + (self.noun,))


@dataclass
class Pair:
    order: int
    src: Ref
    dst: Ref


def _ref(words):
    words = [w for w in words if w not in STOP]
    order = None
    if words and words[0] in ORDINALS:
        order = ORDINALS[words[0]]
        words = words[1:]
    if not words:
        return None, None
    return order, Ref(tuple(words[:-1]), words[-1])


def parse_pairs(text):
    """Ordered (source, target) pairs of 'from ... into ...' clauses; [] when there is none."""
    s = str(text).lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9 ,.;]", " ", s)
    pairs = []
    for m in CLAUSE.finditer(s):
        o1, src = _ref(m.group(1).split())
        o2, dst = _ref(m.group(2).split())
        if src is None or dst is None:
            continue
        order = o1 if o1 is not None else (o2 if o2 is not None else 100 + len(pairs))
        pairs.append(Pair(order, src, dst))
    pairs.sort(key=lambda p: p.order)
    return [Pair(k, p.src, p.dst) for k, p in enumerate(pairs)]


def _lab_of_rgb(rgb):
    px = np.asarray(rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0
    return cv2.cvtColor(px, cv2.COLOR_RGB2Lab)[0, 0].astype(np.float64)  # L 0-100, a, b


def lab_of(rgb, mask):
    """Median CIELAB (L 0-100) of the masked pixels."""
    px = np.asarray(rgb)[mask].astype(np.float32) / 255.0
    if len(px) < 10:
        return None
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
    return np.median(lab, 0).astype(np.float64)


def word_cost(words, lab):
    """How badly a colour fits a phrase's colour words (0 = the usual colour; 1 per 25 Lab units, lightness at a third: shading
    changes it most). None when no word of the phrase is a known colour name."""
    refs = [_lab_of_rgb(NAMED_RGB[w]) for w in words if w in NAMED_RGB]
    if not refs or lab is None:
        return None
    d = min(float(np.sqrt(((lab[0] - r[0]) / 3.0) ** 2 + (lab[1] - r[1]) ** 2 + (lab[2] - r[2]) ** 2)) for r in refs)
    return min(4.0, d / 25.0)


def name_things(cam, rgb, noun, phrases, exclude, threshold=0.1):
    """-> (things, pick, info): things from colours.ground_job (dict: mask, xy, score, scores {phrase: SAM score}, lab); pick =
    {phrase: index or None}, one-to-one, cheapest total. Runs in a worker thread."""
    phrases = list(dict.fromkeys(phrases))
    things, _, ginfo = C.ground_job(cam, rgb, noun, phrases, exclude, threshold=threshold)
    for t in things:
        t["lab"] = lab_of(rgb, t["mask"])
    n, k = len(things), len(phrases)
    cost = np.zeros((n, k))
    for i, t in enumerate(things):
        for j, p in enumerate(phrases):
            wc = word_cost(p.split(), t["lab"])
            cost[i, j] = (0.5 if wc is None else wc) - t["scores"].get(p, 0.0) - 0.3 * t["score"]
    best, choice = None, None
    if n:
        for perm in itertools.permutations(range(n), min(n, k)):
            c = sum(cost[i, j] for j, i in enumerate(perm))
            if best is None or c < best:
                best, choice = c, perm
    pick = {p: None for p in phrases}
    if choice is not None:
        for j, i in enumerate(choice):
            if cost[i, j] < 2.5:  # a thing that clearly has another colour is not taken
                pick[phrases[j]] = i
    info = {"n": n, "cost": None if best is None else round(float(best), 3),
            "things": [(np.round(t["xy"], 3).tolist(), None if t["lab"] is None else np.round(t["lab"], 1).tolist(), round(t["score"], 2),
                        {p: round(v, 2) for p, v in t["scores"].items()}) for t in things],
            "costs": np.round(cost, 2).tolist(), "ground": {"n_things": ginfo.get("n_things")}}
    return things, pick, info
