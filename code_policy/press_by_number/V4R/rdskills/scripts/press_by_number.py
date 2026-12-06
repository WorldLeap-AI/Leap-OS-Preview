"""'Press the two red buttons the required number of times according to the number cards, then press the blue button to confirm.'
(task: press_by_number; helper _press_by_number_press.py; the digit reader is rdskills.glyphs_cards)

Everything comes from the head RGB, the joints, the instruction and the robot model:
- first look (head camera, arms where they start: they hide nothing): SAM 3 finds the push buttons ("<colour> button" for every colour
  word of the instruction, "round button") and the cards (the instruction's words: "number card", "card"); each button's colour is its mask's median hue, each card's digit is
  read from the card's own outline (homography) against digits rendered from OpenCV's built-in fonts. The coarse first-look estimate
  (head cone + monocular depth, no motion) gives every button's table position and a rough top height;
- the program (memory, fixed from that look): the buttons of the instruction's colour in reading order (left to right as the robot
  faces them: which one is first is not in the instruction, reading order is the natural one and the one the official demos use), each
  pressed as many times as the card standing nearest to it says (one-to-one, least total distance), each followed by one press of
  the confirm button (as in the demos and the scoring: confirm after every number);
- pressing: force-limited, like the official demonstrations (down to the cap's bottom and straight back up, never pushing on below
  it); how deep a press goes is learned by contact on the first press of each button; every press is confirmed from the joint
  readings and counted only after the cap has been released; the count is the only progress state (nothing is re-read from images:
  a pressing arm hides its card, and a press leaves nothing to see);
- two arms: each button has its own hand (left / right by position); one job presses at a time; the next hand waits over its button;
- the end (skills.work_until_done): done = every job's presses confirmed by the joint readings at the time; then both hands go back
  to where they started (a press cannot be taken back: an unfinished program is not redone).
"""

from __future__ import annotations

import itertools
import math
import os

import numpy as np

from .. import calib, skills as S
from ..ground import script
from .. import glyphs_cards as R
from . import _press_by_number_press as P

TZ = calib.TABLE_Z
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "a": 1, "an": 1, "both": 2}
MIN_READ = 0.7  # digit-template correlation below this: not a readable card


def _count(word):
    w = word.lower()
    return int(w) if w.isdigit() else NUMBERS.get(w, 2)


def _iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def _hue_dist(hsv, word):
    """How far a mask's median hue is from a colour word (OpenCV hue 0-180, circular); grey/white/black words by saturation."""
    if hsv is None:
        return 9.0
    h, s, v = hsv
    lo_hi = {"red": (0, 8), "orange": (9, 20), "yellow": (21, 35), "green": (36, 85), "cyan": (86, 100), "blue": (101, 130),
             "purple": (131, 155), "pink": (156, 172), "magenta": (156, 172)}.get(word)
    if lo_hi is None:
        return 0.0 if (word in ("white", "grey", "gray", "black") and s < 60) else 9.0
    c = 0.5 * (lo_hi[0] + lo_hi[1])
    d = abs(h - c)
    d = min(d, 180 - d)
    return d / 30.0 + (0.0 if s >= 80 else 1.0)


def card_prompts(phrase):
    """The instruction's own words for the cards ("number cards" -> "number card", "card"); which one wins is up to the SAM scores."""
    words = [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in phrase.lower().split()]
    full, noun = " ".join(words), words[-1]
    return [full] + ([noun] if noun != full else [])


def survey(ctx, colour, confirm, n_want, card_words):
    """The first look. -> (buttons of `colour` [Found], confirm button Found, cards [(Found, read)]) or None (ctx.result['fail'])."""
    words = list(dict.fromkeys([colour, confirm]))
    found = yield from S.see(ctx, [f"{w} button" for w in words] + ["round button"], threshold=0.3)
    cards = yield from S.see(ctx, card_words, threshold=0.3)
    rgb = ctx.rgb("cam_head")
    reads = []
    for f in cards:
        r = R.read_card(rgb, f.mask)
        if r is None or r["digit"] is None or r["score"] < MIN_READ or r["fill"] < 0.7:
            continue
        if any(_iou(f.mask, g.mask) > 0.5 for g, _ in reads):
            continue
        reads.append((f, r))
    buttons = [f for f in found if not any(_iou(f.mask, g.mask) > 0.3 for g, _ in reads)]
    # colour of each button: its mask's median hue against the two colour words
    by = {w: [] for w in words}
    for f in buttons:
        d = {w: _hue_dist(f.info.get("hsv"), w) for w in words}
        w = min(d, key=d.get)
        if d[w] < 1.5:
            by[w].append(f)
    mains = sorted(by[colour], key=lambda f: -f.score)[:n_want]
    confirms = sorted(by[confirm], key=lambda f: -f.score) if confirm != colour else []
    ctx.note("survey", {"buttons": [(f.prompt, round(f.score, 2), np.round(f.xy[:2], 3).tolist(), f.info.get("colour")) for f in buttons],
                        "cards": [(r["digit"], round(r["score"], 3), round(r["margin"], 3), np.round(f.xy[:2], 3).tolist()) for f, r in reads]})
    if len(mains) < n_want or not confirms or len(reads) < n_want:
        ctx.result["fail"] = f"seen {len(mains)} {colour}, {len(confirms)} {confirm}, {len(reads)} cards"
        return None
    return mains, confirms[0], reads


def pair(buttons_xy, cards_xy):
    """Each button gets the card standing nearest to it (one-to-one, least total table distance). -> card index per button."""
    best = None
    for perm in itertools.permutations(range(len(cards_xy)), len(buttons_xy)):
        cost = sum(float(np.hypot(*(cards_xy[j] - b))) for b, j in zip(buttons_xy, perm))
        if best is None or cost < best[0]:
            best = (cost, perm)
    return list(best[1])


@script(r"press the (?P<count>\w+) (?P<colour>[a-z]+) buttons? the required number of times according to the (?P<cards>[a-z ]*?cards?),? "
        r"then press the (?P<confirm>[a-z]+) button to confirm")
def press_by_cards(ctx, count, colour, confirm, cards):
    n_want = _count(count)
    card_words = card_prompts(cards)
    ctx.result.update(presses={})
    # ---- first look: as the arms are (at the start they hide nothing); if something is missing, arms up and back and again
    world = yield from survey(ctx, colour.lower(), confirm.lower(), n_want, card_words)
    if world is None:
        yield from S.observe_pose(ctx)
        world = yield from survey(ctx, colour.lower(), confirm.lower(), n_want, card_words)
    nap = 8  # [src:hand-set] still not seen: look again after 8 steps, then 16, 32 ... (at most 200), never giving up
    while world is None:
        ctx.note("survey failed", ctx.result.get("fail"))
        yield from ctx.steps(nap)
        nap = min(2 * nap, 200)
        world = yield from survey(ctx, colour.lower(), confirm.lower(), n_want, card_words)
    ctx.result.pop("fail", None)
    mains, conf, reads = world
    yield from S.scene(ctx)  # coarse shapes of everything (monocular depth): arm clearance and the buttons' rough heights
    founds = mains + [conf]
    ests = yield from S.estimate_all(ctx, founds)
    for f, e in zip(founds, ests):
        if ctx.shell.hook:
            ctx.shell.hook("estimate", ctx, {"est": e, "found": f})
    for k, f in enumerate(founds):  # a button the first estimate missed: its own low wrist look (never an assumed height)
        if not ests[k].ok:
            e2 = yield from S.inspect(ctx, f, [f.prompt], looks=("low",))
            if e2 is not None and e2.ok:
                ests[k] = e2
    tops_ok = [float(e.top) for e in ests if e.ok]
    btns = []
    for k, (f, e) in enumerate(zip(founds, ests)):
        xy = np.array(e.centre, dtype=np.float64) if e.ok else np.array(f.xy[:2], dtype=np.float64)
        # [src:measured] its estimated top; still none: the highest top measured on the other buttons (the first press finds the cap by
        #   contact anyway). [src:hand-set] read as 1-15 cm above the table (a reading outside is the estimate's error)
        top = float(e.top) if e.ok else (max(tops_ok) if tops_ok else TZ + 0.15)  # (no button measured at all: from the window's top)
        btns.append(P.Button(k, xy, float(np.clip(top, TZ + 0.01, TZ + 0.15)), colour if k < len(mains) else confirm, f.score))
    # ---- the program: main buttons in reading order, each with its card's number, each followed by the confirm button
    order = sorted(range(len(mains)), key=lambda k: btns[k].xy[0])
    cam = ctx.head
    card_xy = []
    for f, r in reads:
        base, width, yaw = R.card_base(cam, r["corners"], TZ)
        card_xy.append(base if np.isfinite(base).all() else np.asarray(f.xy[:2], dtype=np.float64))
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": card_xy[-1]})
    perm = pair([btns[k].xy for k in order], card_xy)
    blue = btns[-1]
    jobs = []
    for k, j in zip(order, perm):
        n = int(reads[j][1]["digit"])
        jobs.append(P.Job(len(jobs), btns[k], n, f"{colour}@{btns[k].xy[0]:+.2f}"))
        jobs.append(P.Job(len(jobs), blue, 1, confirm))
    jobs = [j for j in jobs if j.n > 0]
    arm_of = P.button_arms([b.xy[0] for b in btns])
    for k, j in enumerate(jobs):
        j.arm, j.idx = arm_of[j.button.idx], k
    ctx.result["program"] = [(j.what, j.n, "LR"[j.arm]) for j in jobs]
    ctx.note("program", {"jobs": ctx.result["program"], "buttons": [(b.colour, np.round(b.xy, 3).tolist(), round(b.top, 4)) for b in btns],
                         "cards": [(r["digit"], round(r["score"], 3), round(r["margin"], 3), np.round(c, 3).tolist()) for (f, r), c in zip(reads, card_xy)],
                         "pairing": [(round(float(btns[k].xy[0]), 3), reads[j][1]["digit"]) for k, j in zip(order, perm)]})
    obst, _ = S.obstacles_except(ctx, None)
    z_high = max(b.top for b in btns) + P.HIGH
    st = yield from P.run_jobs(ctx, jobs, z_high, obstacles=obst, end_home=False)
    ctx.result.update(jobs_done=st["k"], of=len(jobs), stops=[None if b.stop is None else round(b.stop - b.top, 4) for b in btns],
                      press_log=[b.log for b in btns])
    if st["abort"]:
        ctx.note("gave up", ctx.result.get("fail"))

    def check(c):
        """Done = every job's presses confirmed (joint readings at the time of each press: a press leaves nothing a camera can see)."""
        return st["k"] >= len(jobs) and not st["abort"], {"jobs_done": st["k"], "of": len(jobs), "abort": st["abort"]}

    def repair(c, what):  # a press made can never be taken back: an unfinished program is not redone
        return False

    yield from S.work_until_done(ctx, check, repair)


@script(r"^the robot presses each (?P<colour>[a-z]+) button as many times as its (?P<cards>card) shows, "
        r"left first, tapping (?P<confirm>[a-z]+) to confirm each count\. after the second confirmation, "
        r"it returns both arms to their starting positions\.?$")
def press_each_by_card(ctx, colour, cards, confirm):
    # [src:instruction] The second confirmation ends the sequence, with one confirmation per button.
    # [src:hand-set] Include the existing number-card noun when the short instruction uses "card".
    yield from press_by_cards(ctx, count="two", colour=colour, cards=f"number {cards}", confirm=confirm)
