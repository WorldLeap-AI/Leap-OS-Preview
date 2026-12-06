"""'Arrange the numbers from left to right to form the largest possible number, and place them on the pad.'

Numeral tiles lie flat on the table and a row of pads lies beside them; the tiles go onto the pads so that, read from the robot's side
(left to right = the robot's left to right, 'up' = away from the robot), the pads show the largest number: the largest numeral on the
leftmost pad, and so on. Everything comes from the cameras, the joints and the robot model:
  1. the head image (arms out of view): the pads (SAM 3) and the tiles (SAM 3, coarse places);
  2. every tile: a top-down wrist look straight above it (both arms at once, one tile each), the outline on the table from the mask, and
     the numeral read from that outline (glyphs_flat + filled-hole glyphs: generic font glyphs, no tile model) with the heading of its up;
     a candidate that does not read as a numeral is left alone;
  3. values largest first onto the pads left to right;
  4. each tile: picked by one hand closing along the numeral's up axis, turned upright on the way and put down on its pad; a tile one
     hand cannot take all the way is put down between the hands and the other hand takes it on;
  5. then the script's own check (skills.work_until_done): every pad seen from above; a tile off its pad's centre or not upright is
     put right, a pad without its tile gets it again (found in the head image); once every pad is right both hands go home and the
     script keeps looking from there.
"""

import math

import cv2
import numpy as np

from .. import calib, flat, flat_grips as MV, grasp as G, planar as PL, seg as SG, skills as S
from ..ground import script
from ..hull import View
from ..motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move
from . import _arrange_largest_number_glyph as RD  # glyphs_flat + glyphs with their holes filled in (holes that do not show)

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
TILE_PROMPTS = ("number", "digit")
PAD_PROMPTS = ("pad", "round disc", "round mat", "coaster")  # the instruction's noun and plain synonyms, no material words; SAM 3's
# consensus score over them picks the pads ("pad" alone finds none on held-out images, the others find all of them)
REACH_X, REACH_Y = 0.48, (-0.40, 0.25)  # the part of the table the hands can work on (robot geometry)
MIN_READ = 0.62  # outline-vs-glyph score below which a candidate is not taken for a numeral
HEAD_AGREE = 0.4  # first looks: the wrist outline's prism must explain the head candidate's mask this well
# [src:common-sense] a pad must be found by at least half as many of the pad prompts as the best pad (consensus scores add over the
#   prompts that agree; random-mode dev episodes: real pads 0.93-1.0 of the best, a lone false disc 0.11-0.27)
PAD_SHARE = 0.5
# [src:hand-set] the wrist cameras' height over the table for the scan when the head image has not shown a tile per pad: one top-down
#   look covers about 0.55 x 0.42 m there (wrist intrinsics), so two looks per arm cover the part of the table the hands work on
SCAN_H = (0.36, 0.32, 0.40)
GRIP_Z = 0.003  # fingertips this far above the table: flat tiles are pinched low on their sides
HOLELESS, HOLED, CLOSE_TIE = (1, 2, 3, 5, 7), (0, 6, 8, 9), 0.06  # reads that a missed hole could produce, and the ones it hides
# [src:hand-set] o2_mugs a2: a first read whose best numeral beats the next one by less than this is read again from closer (as the holed
# near-ties are). In the V4R runs on new-version layouts (seed 600) the numerals that ended on the wrong pad had margins 0.002-0.012
# (600:29 "8" 0.002, "3" 0.009; 600:49 0.003-0.012), most others 0.02-0.16
LOW_MARGIN = 0.015
EXPECT_SLACK = 0.06  # a known tile keeps its value unless another numeral fits its outline this much better
FIX_TURN_DEG = 35.0  # a placed tile turned more than this from upright is put right (the numeral reads upright within 45 deg)
# [src:hand-set] a safety range on a tile's measured thickness (the wrist look's own measurement): it only catches a broken one
H_SANE = (0.002, 0.06)


class Tile:
    def __init__(self, found, c):
        self.found, self.c = found, np.asarray(c, dtype=np.float64)
        self.raster = self.h = self.read = None
        self.value, self.up = None, 0.0
        self.mask = None
        self.minfo = {}

    def info(self):
        r = self.read or {}
        return {"xy": np.round(self.c, 4).tolist(), "value": self.value, "up": round(self.up, 1), "score": round(r.get("score", 0.0), 3), "centred": r.get("centred"),
                "margin": round(r.get("margin", 0.0), 3), "second": r.get("second"), "holes": r.get("holes"), "h": None if self.h is None else round(self.h, 4)}


# ------------------------------------------------------------------------------------------------------------ head image


def _on_plane(ctx, mask, z):
    P = ctx.head.mask_points_on_plane(mask, z)
    P = P[np.isfinite(P).all(1)][:, :2]
    if len(P) < 5:
        return None, 0.0
    hull = cv2.convexHull(P.astype(np.float32))
    return np.median(P, 0), float(cv2.contourArea(hull))


def _in_reach(c):
    return abs(c[0]) < REACH_X and REACH_Y[0] < c[1] < REACH_Y[1]


def _find(ctx):
    """Pads and tile candidates in the head image. -> (pads [(xy, Found)] left to right, tiles [Tile] best first)."""
    pf = yield from S.see(ctx, PAD_PROMPTS, consensus=True, threshold=0.2)
    pads = []
    for f in pf:
        c, a = _on_plane(ctx, f.mask, TZ + 0.005)
        if c is not None and _in_reach(c) and f.score >= 0.3:
            pads.append((c, f, a))
    if pads:  # several of the pad prompts agree on a real pad (its consensus score adds up over them); one prompt alone (a disc in
        # the clutter, a coaster on the floor) is not a pad: keep the pads whose score is at least PAD_SHARE of the best one's
        best = max(p[1].score for p in pads)
        pads = [p for p in pads if p[1].score >= PAD_SHARE * best]
    if pads:  # the pads lie in a row and look alike: keep those near the row of the best ones, of a like size
        top = sorted(pads, key=lambda p: -p[1].score)[: max(2, len(pads) // 2)]
        y0, a0 = float(np.median([p[0][1] for p in top])), float(np.median([p[2] for p in top]))
        pads = [p for p in pads if abs(p[0][1] - y0) < 0.04 and 0.5 * a0 < p[2] < 2.0 * a0]
        keep = []
        for p in sorted(pads, key=lambda p: -p[1].score):  # one per place
            if all(np.linalg.norm(p[0] - q[0]) > 0.04 for q in keep):
                keep.append(p)
        pads = sorted(keep, key=lambda p: p[0][0])
    tiles = []

    def add(found):
        for f in found:
            c, a = _on_plane(ctx, f.mask, TZ + 0.008)
            if c is None or not _in_reach(c) or not (1.5e-4 < a < 4e-3):  # something a hand can hold, seen as a whole
                continue
            if any(np.linalg.norm(c - p[0]) < 0.035 for p in pads):
                continue
            if any(np.linalg.norm(c - t.c) < 0.025 for t in tiles):
                continue
            tiles.append(Tile(f, c))

    # some tile finishes score low for "number" (held-out: a yellow set below 0.12 everywhere): a low threshold, and when that finds
    # fewer than there are pads, generic small things after them (they are only looked at if the surer ones run out)
    add((yield from S.see(ctx, TILE_PROMPTS, consensus=True, threshold=0.05)))
    if len(tiles) < len(pads):
        add((yield from S.see(ctx, ("toy", "small object"), consensus=True, threshold=0.2)))
    ctx.note("pads", [np.round(p[0], 3).tolist() for p in pads], [round(p[1].score, 2) for p in pads])
    ctx.note("tile candidates", [(np.round(t.c, 3).tolist(), round(t.found.score, 2)) for t in tiles])
    return [(p[0], p[1]) for p in pads], tiles


# ------------------------------------------------------------------------------------------------------------ looking and reading


def _read_one(cam, mask, h, centre, expect):
    """One mask -> (raster, glyph, reading or None)."""
    r = PL.plane_raster(cam, mask, TZ + h, centre, 0.12, 0.0005)
    if r.img.sum() < 200:
        return r, None, None
    g = RD.glyph_of(r)
    rd = RD.read(g)
    if rd is not None and expect is not None and rd["value"] != expect:
        re = RD.read_as(g, expect)
        if re is not None and re["score"] >= rd["score"] - EXPECT_SLACK:
            rd.update(value=expect, up_deg=re["up_deg"], score=re["score"], was=rd["value"])
    return r, g, rd


def _read_job(cam, rgb, mask, h, centre, expect=None):
    """The tile's outline on the plane of its top face (from a top-down look) and its reading, from two masks of the same look: SAM 3's
    own and the one redrawn from colour (which brings back holes SAM fills, but on some random-mode finishes fills the holes itself or
    takes in a neighbour); the reading whose glyph fits better is kept (random-mode dev looks: 7 of 251 tiles misread from the redrawn
    mask alone, 1 with the better of the two). expect: the value the tile was read as before (a tile looked at again after it was
    moved): it is kept unless the outline reads clearly better as another numeral (by EXPECT_SLACK), and its up is the best turn for
    that value."""
    best = None
    for which, m in (("colour", RD.colour_refine(rgb, mask)), ("sam", np.asarray(mask, bool))):
        r, g, rd = _read_one(cam, m, h, centre, expect)
        if best is None or (rd is not None and (best[2] is None or rd["score"] > best[2]["score"])):
            best = (r, g, rd, m, which)
    r, g, rd, mask, which = best
    if rd is not None:
        rd["mask"] = which
        rd["up_deg"] = RD.refine_up(g, rd["value"], rd["up_deg"])
        vs, us = np.nonzero(mask)  # reads are reliable with the numeral near the image centre and whole (offline: 16/16 within 200 px)
        rd["centred"] = bool(len(us) and math.hypot(us.mean() - 320.0, vs.mean() - 240.0) < 200.0 and not (mask[:2].any() or mask[-2:].any()
                                                                                                         or mask[:, :2].any() or mask[:, -2:].any()))
    return r, rd


def _go(ctx, moves, name, v=0.18):
    ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], q, float(ctx.tg[a]), via=ctx.shell.q_wide[a], v=v, tol=0.012, cap=60, what=name) for a, q in moves.items()}
    yield from ctx.run(ms, name)
    yield from ctx.steps(2)


def _measure(ctx, arm, tile, tag, expect=None):
    """A top-down wrist image from where the arm is now: the tile's mask, height, outline and reading (into tile). -> bool."""
    rgb = ctx.rgb(WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    h_fixed = tile.h if tile.found is None and tile.h is not None else None  # a later look has no head mask: keep the first height
    m = yield from ctx.call(flat.measure_job, cam, rgb, list(TILE_PROMPTS), S.wrist_self_mask(ctx, arm), tile.c, None, ctx.head,
                            tile.found.mask if tile.found is not None else None, h_fixed)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None if m is None else View(cam, m["mask"], None), "kind": tag, "arm": arm})
    if m is None:
        ctx.note(tag, arm, "no mask")
        return False
    h = float(np.clip(m["h"], *H_SANE))
    r, rd = yield from ctx.call(_read_job, cam, rgb, m["mask"], h, np.asarray(tile.c), expect, pool="cpu")
    tile.h, tile.mask, tile.read, tile.minfo = h, m["mask"], rd, m["info"]
    if rd is not None:
        tile.raster, tile.value, tile.up = r, rd["value"], rd["up_deg"]
        tile.c = r.centroid()
    ctx.note(tag, arm, tile.info(), m["info"])
    if ctx.shell.hook and rd is not None:  # development: the harness logs the true pose of the nearest thing beside this reading
        ctx.shell.hook("pose", ctx, {"c": tile.c, "theta": math.radians(tile.up)})
    return rd is not None


def _read_tiles(ctx, tiles, n_want):
    """Top-down looks at the candidates: first the n_want the head image is surest of (SAM 3's score), more only when some of those do
    not read as numerals (random mode: a stapler, a toy car, a racket read as numerals too, but SAM 3 scores them far below the tiles
    in the same image). -> tiles that read as numerals."""
    good, k0 = [], 0
    ctx.mem["not_agreeing"] = []
    while len(good) < n_want and k0 < len(tiles) and k0 < n_want + 4:
        batch = tiles[k0 : k0 + (n_want - len(good))]
        k0 += len(batch)
        got = yield from _look_at(ctx, batch)
        good += got
    if len(good) < n_want and ctx.mem["not_agreeing"]:
        # still short of a tile per pad: the candidates turned away only because the wrist outline did not explain the head mask, but
        # that read as numerals, fill the places left (those the wrist look's SAM 3 found with a numeral prompt first, then by reading
        # score); random-mode dev: true tiles were turned away this way at iou_head 0.11-0.21 and their pads stayed empty
        rest = sorted(ctx.mem["not_agreeing"], key=lambda t: (-((t.minfo or {}).get("prompt") in TILE_PROMPTS), -t.read["score"]))
        add = [t for t in rest if all(np.linalg.norm(t.c - g.c) > 0.025 for g in good)][: n_want - len(good)]
        ctx.note("short of tiles: taken back", [(t.value, np.round(t.c, 3).tolist(), (t.minfo or {}).get("prompt")) for t in add])
        good += add
    return good


def _scan_job(cam, rgb, exclude):
    """SAM 3 numeral candidates in one wrist image: [(score, xy on the table)]."""
    seg = SG.segmenter()
    return [(float(sc), np.asarray(xy, dtype=np.float64)[:2]) for sc, m, _, xy in SG.consensus(seg, cam, rgb, list(TILE_PROMPTS), threshold=0.05, exclude=exclude)]


def _scan(ctx, pads, seen):
    """The head image (about a metre away) did not show a tile for every pad (a finish like the table's own colour scores near nothing
    there): both wrist cameras look straight down from high over their half of the table, first the near part, then the far part, and
    SAM 3's numeral candidates there that are not on a pad and not looked at already become candidates. -> [Tile] best first."""
    found = []
    xs = {0: -0.5 * REACH_X, 1: 0.5 * REACH_X}
    for y in (REACH_Y[0] + 0.18, REACH_Y[1] - 0.15):
        targets = {a: np.array([xs[a], y, TZ]) for a in (0, 1)}
        looks = yield from ctx.call(flat.plan_looks, ctx.arms, ctx.rig, ctx.q.clone(), targets, SCAN_H, pool="cpu")
        arms_ok = [a for a in (0, 1) if a in looks]
        if not arms_ok:
            ctx.note("scan: no look pose at", round(y, 2))
            continue
        if looks.get("seq"):
            arms_ok = arms_ok[:1]  # the two looks clash: one arm now, the far round gives the other side another chance
        yield from _go(ctx, {a: looks[a]["q"] for a in arms_ok}, "scan")
        for a in arms_ok:
            rgb, cam = ctx.rgb(WR[a]).copy(), ctx.wrist_cam(a)
            if ctx.shell.hook:
                ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": f"scan{a}", "arm": a})
            got = yield from ctx.call(_scan_job, cam, rgb, S.wrist_self_mask(ctx, a))
            found += got
    tiles = []
    for sc, xy in sorted(found, key=lambda f: -f[0]):
        if not _in_reach(xy) or any(np.linalg.norm(xy - p[0]) < 0.035 for p in pads) or any(np.linalg.norm(xy - c) < 0.025 for c in seen):
            continue
        if any(np.linalg.norm(xy - t.c) < 0.025 for t in tiles):
            continue
        tiles.append(Tile(None, xy))
    ctx.note("scan", [(np.round(t.c, 3).tolist()) for t in tiles][:10], "of", len(found))
    return tiles


def _numeral(ctx, t):
    """Whether a first look found a numeral tile: it reads as one, and the wrist mask is the thing the head image picked (the prism of
    the wrist outline covers the head mask: held-out, 364 of 365 tiles >= 0.54, every clutter thing read as a numeral <= 0.22 -- the
    wrist look had found something else next to the candidate)."""
    if t.read is None or t.read["score"] < MIN_READ:
        return False
    agree = t.minfo.get("iou_head")
    if t.found is not None and agree is not None and agree < HEAD_AGREE:
        ctx.note("not taken", np.round(t.c, 3).tolist(), "wrist mask is not the head candidate", round(agree, 2))
        ctx.mem.setdefault("not_agreeing", []).append(t)  # kept aside: _read_tiles takes it back only when short of tiles
        return False
    return True


def _look_at(ctx, tiles):
    """Top-down looks at these candidates, two at a time (the left hand at the left ones). -> those that read as numerals."""
    todo = sorted(tiles, key=lambda t: t.c[0])
    side = {0: [t for t in todo if t.c[0] < 0.0], 1: [t for t in todo if t.c[0] >= 0.0][::-1]}
    tried = {}
    good = []
    while side[0] or side[1]:
        for a in (0, 1):  # an idle hand helps with the other side's queue
            if not side[a] and len(side[1 - a]) > 1:
                side[a].append(side[1 - a].pop())
        pair = {a: side[a].pop(0) for a in (0, 1) if side[a]}
        targets = {a: np.array([t.c[0], t.c[1], TZ + 0.01]) for a, t in pair.items()}
        looks = yield from ctx.call(flat.plan_looks, ctx.arms, ctx.rig, ctx.q.clone(), targets, pool="cpu")
        for a, t in pair.items():
            if a not in looks:  # this hand cannot look there: the other one tries later
                tried.setdefault(id(t), set()).add(a)
                if 1 - a not in tried[id(t)]:
                    side[1 - a].append(t)
                else:
                    ctx.note("no look pose", np.round(t.c, 3).tolist())
        arms_ok = [a for a in pair if a in looks]
        if not arms_ok:
            continue
        if looks.get("seq"):
            for a in arms_ok:
                yield from _go(ctx, {a: looks[a]["q"]}, "look")
                if (yield from _measure(ctx, a, pair[a], f"read{a}")) and _numeral(ctx, pair[a]):
                    good.append(pair[a])
                yield from _go(ctx, {a: ctx.shell.q_wide[a]}, "clear")
        else:
            yield from _go(ctx, {a: looks[a]["q"] for a in arms_ok}, "look")
            for a in arms_ok:
                if (yield from _measure(ctx, a, pair[a], f"read{a}")) and _numeral(ctx, pair[a]):
                    good.append(pair[a])
    for t in good:  # a small hole (6 8 9 0) can be missed from 20 cm: when a holed numeral nearly ties, look again from closer
        rd = t.read
        holed_tie = t.value in HOLELESS and any(rd["scores"][v] >= rd["score"] - CLOSE_TIE for v in HOLED)
        low_margin = float(rd.get("margin", 1.0)) < LOW_MARGIN  # o2_mugs a2: any other near tie too (see LOW_MARGIN)
        if holed_tie or low_margin:
            arm = 0 if t.c[0] < 0.0 else 1
            looks = yield from ctx.call(flat.plan_looks, ctx.arms, ctx.rig, ctx.q.clone(), {arm: np.array([t.c[0], t.c[1], TZ + 0.01])},
                                        (0.12, 0.14, 0.10), pool="cpu")
            if arm not in looks:
                continue
            yield from _go(ctx, {arm: looks[arm]["q"], 1 - arm: ctx.shell.q_wide[1 - arm]}, "close_look")
            old = (t.value, t.raster, t.c, t.up, t.read)
            if not (yield from _measure(ctx, arm, t, f"close{arm}")) or t.read["score"] < MIN_READ:
                t.value, t.raster, t.c, t.up, t.read = old
            elif not holed_tie and t.value != old[0] and float(t.read.get("margin", 0.0)) < float(old[4].get("margin", 0.0)):
                t.value, t.raster, t.c, t.up, t.read = old  # o2_mugs a2: a different numeral read less surely from closer: keep the first read
    return good


# ------------------------------------------------------------------------------------------------------------ moving


def _tcp(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64), R


def _line_or_joint(ctx, arm, p1, R1, grip, v, lim, what, R0=None, eased=False, v_end=None, end_len=0.015, cap=200):
    arms = ctx.arms
    p0, Rn = _tcp(ctx, arm)
    m = Line(arms, arm, ctx.q[arm], p0, p1, Rn if R0 is None else R0, grip, v=v, R1=R1, lim=lim, eased=eased, v_end=v_end, end_len=end_len, cap=cap, what=what)
    if not m.ok:
        q, ok = arms.solve(arm, p1, R1, ctx.q[arm], seeds=24, iters=60)
        ctx.note("line failed", what, "joint move" if ok else "no IK")
        m = JointMove(q, grip, v=0.08, tol=0.015, cap=90, what=what + "_joint")
    yield from ctx.run({arm: m}, what)


def _pick(ctx, arm, o):
    """Pre-grasp, straight down, close fully, lift. -> gripper reading, or None (missed / slipped: the hand is open and back up)."""
    arms = ctx.arms
    oc = G.open_cmd(o["g"].half)
    yield from ctx.run({arm: safe_joint_move(arms, arm, ctx.q[arm], o["q_pre"], oc, via=ctx.shell.q_wide[arm], v=0.2, tol=0.02, cap=70, what="to_pre")}, "to_pre")
    yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], o["pre"], o["pos"], o["R"], oc, o["q"], v=0.014, lim=0.08, v_end=0.006, end_len=0.02,
                                          settle_tol=0.01, cap=40, what="down")}, "down")
    p_at, _ = _tcp(ctx, arm)
    ctx.note("grasp", arm, {"tcp_err_mm": np.round(1000 * (p_at - o["pos"]), 1).tolist(), "cw": round(o["g"].cw, 4), "half": round(o["g"].half, 4),
                            "kind": o["g"].kind, "contact": o["g"].info.get("contact_mm"),
                            "ang": round(math.degrees(o["g"].ang), 1), "tilt": round(math.degrees(o["tilt"]), 1)})
    yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.3, what="close")}, "close")
    yield from ctx.run({arm: Hold(None, 0.0, n=2, what="squeeze")}, "squeeze")
    why = "missed" if float(ctx.grip[arm]) < S.SLIP_READ else None
    if why is None:
        why = yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], o["pos"], o["up"], o["R"], 0.0, o["q_up"], v=0.016, lim=0.06, cap=60, what="lift")},
                                 "lift", until=lambda: "slipped" if float(ctx.grip[arm]) < S.SLIP_READ else None)
    if why:
        ctx.note("pick", arm, why, round(float(ctx.grip[arm]), 3))
        p, R = _tcp(ctx, arm)
        yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.06]), R, 1.0, 0.014, cap=14, what="up")}, "up")
        return None
    ctx.note("pick", arm, "holding", round(float(ctx.grip[arm]), 3))
    return float(ctx.grip[arm])


def _place(ctx, arm, o):
    """Carry over the place while turning (o['turn'], the way the IK can follow), straight down, let go, rise, open."""
    p0, _ = _tcp(ctx, arm)
    turn = o.get("turn", 0.0)
    m, ok = flat.turn_lines(ctx.arms, arm, ctx.q[arm], p0, o["pabove"], o["R"], turn, v=0.024, lim=0.15)
    if not ok:
        other = turn - math.copysign(2 * math.pi, turn or 1.0)
        m, ok = flat.turn_lines(ctx.arms, arm, ctx.q[arm], p0, o["pabove"], o["R"], other, v=0.024, lim=0.15)
    if ok:
        why = yield from ctx.run({arm: m}, "carry", until=lambda: "dropped" if float(ctx.grip[arm]) < S.SLIP_READ else None)
        if why:  # the tile fell out on the way
            ctx.note("place", arm, "dropped while carrying")
            yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=6, ramp=0.5, what="open")}, "open")
            return False
    else:
        yield from _line_or_joint(ctx, arm, o["pabove"], o["Rp"], 0.0, v=0.02, lim=0.10, what="carry", eased=True)
    yield from _line_or_joint(ctx, arm, o["ppos"], o["Rp"], 0.0, v=0.014, lim=0.06, what="lower", R0=o["Rp"], v_end=0.005, end_len=0.015, cap=60)
    yield from ctx.run({arm: Hold(None, 0.0, n=2, what="settle")}, "settle")
    rel = G.open_cmd(0.5 * o["g"].cw + 0.012)
    yield from ctx.run({arm: Grip(None, rel, min_t=2, cap=10, ramp=0.3, what="let_go")}, "let_go")
    yield from ctx.steps(1)
    p, R = _tcp(ctx, arm)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.06]), R, rel, 0.018, cap=12, what="rise")}, "rise")
    yield from ctx.run({arm: Grip(None, 1.0, min_t=1, cap=5, ramp=0.5, what="open")}, "open")
    return True


def _cands(tile, others=()):
    """Grasps from the tile's outline (fingers squarely on two straight edges; pinched low, 3 mm above the table)."""
    est = flat.estimate_from(tile.raster, tile.h)
    cands = MV.flat_grasps(tile.raster, tile.up, others, grip_z=GRIP_Z)
    if not cands:  # nothing square: along the numeral's up axis
        up_heading = math.radians(90.0 + tile.up)
        cands = MV.grasps_along(est, up_heading)
        for g in cands:
            g.pos = g.pos.copy()
            g.pos[2] = TZ + GRIP_Z + G.TIP
            g.zt = GRIP_Z
    return est, cands


def _plan(arms, q, arm, tile, dest_xy, symmetric, others=()):
    est, cands = _cands(tile, others)
    T = MV.place_T(tile.raster, tile.up, dest_xy, symmetric)
    return flat.plan_move(arms, q, arm, est, math.radians(90.0 + tile.up), T, release_gap=0.006, cands=cands), T


def _others(ctx, tile):
    """Where the other tiles lie now (the fingers must not come down on them)."""
    return [np.asarray(t.c, dtype=np.float64) for t in ctx.mem.get("tiles", []) if t is not tile]


def _clear_other(ctx, arm, o):
    """Move the other hand out of the way when it is near any pose of this move (to its start pose or the observation pose)."""
    other = 1 - arm
    poses = [o["q_pre"], o["q"], o["q_up"], o["q_above"], o["q_place"]]
    if flat.gap_to_many(ctx.arms, arm, ctx.q[arm], [ctx.q[other]]) >= 0.06 and min(flat.gap_to_many(ctx.arms, arm, p, [ctx.q[other]]) for p in poses) >= 0.06:
        return
    best = max((ctx.q_start[other], ctx.shell.q_wide[other]), key=lambda qo: min(flat.gap_to_many(ctx.arms, arm, p, [qo]) for p in poses))
    yield from _go(ctx, {other: best}, "make_room")


def _move_tile(ctx, tile, dest_xy, symmetric, tag, taken_xy):
    """Pick the tile and put it upright on dest_xy: with one hand when one can do both ends, else down between the hands first and the
    other hand from there. -> True when it was put down at dest."""
    pref = (0, 1) if tile.c[0] < 0.0 else (1, 0)
    for arm in pref:
        opts, T = yield from ctx.call(_plan, ctx.arms, ctx.q.clone()[arm], arm, tile, dest_xy, symmetric, _others(ctx, tile), pool="cpu")
        if opts:
            ok = yield from _do(ctx, arm, opts[0], tile, tag)
            if ok:
                return True
            # missed: look again and try once more with whichever hand
            return (yield from _retry(ctx, arm, tile, dest_xy, symmetric, tag))
    # hand-off: the hand on the tile's side puts it upright between the hands, the other takes it on
    a = pref[0]
    for spot in MV.free_spots([t for t in taken_xy if np.linalg.norm(np.asarray(t) - tile.c) > 0.02] + [dest_xy]):
        opts, T = yield from ctx.call(_plan, ctx.arms, ctx.q.clone()[a], a, tile, spot, symmetric, _others(ctx, tile), pool="cpu")
        if not opts:
            continue
        ctx.note(tag, "hand-off via", np.round(spot, 3).tolist(), "arm", a)
        if not (yield from _do(ctx, a, opts[0], tile, tag + "_ho")):
            return (yield from _retry(ctx, a, tile, dest_xy, symmetric, tag))
        tile.raster = PL.move_raster(tile.raster, T)
        tile.c, tile.up = tile.raster.centroid(), math.degrees(MV.wrap(math.radians(tile.up) + T["theta"]))
        b = 1 - a
        yield from _go(ctx, {a: ctx.shell.q_wide[a]}, "clear")
        if (yield from _relook(ctx, b, tile, tag + "_ho_look")):
            opts, _ = yield from ctx.call(_plan, ctx.arms, ctx.q.clone()[b], b, tile, dest_xy, symmetric, _others(ctx, tile), pool="cpu")
            if opts and (yield from _do(ctx, b, opts[0], tile, tag)):
                return True
        ctx.note(tag, "hand-off: second hand failed")
        return False
    ctx.note(tag, "no plan (no hand, no hand-off spot)")
    return False


def _do(ctx, arm, o, tile, tag):
    yield from _clear_other(ctx, arm, o)
    r = yield from _pick(ctx, arm, o)
    if r is None:
        return False
    if not (yield from _place(ctx, arm, o)):
        tile.c = _tcp(ctx, arm)[0][:2].copy()  # it fell somewhere under the carry path: look near the hand first
        return False
    tile.c = PL.apply({"theta": o["turn"], "t": o["ppos"][:2] - o["pos"][:2], "c": o["pos"][:2]}, tile.c[None])[0]
    ctx.note(tag, "placed", arm, np.round(o["ppos"][:2], 3).tolist(), "turn", round(math.degrees(o["turn"]), 1))
    return True


def _relook(ctx, arm, tile, tag):
    """A top-down look at the tile with this arm (after a miss or a hand-off): new outline, reading and place. -> bool."""
    looks = yield from ctx.call(flat.plan_looks, ctx.arms, ctx.rig, ctx.q.clone(), {arm: np.array([tile.c[0], tile.c[1], TZ + 0.01])}, pool="cpu")
    if arm not in looks:
        return False
    yield from _go(ctx, {arm: looks[arm]["q"]}, "relook")
    old = tile.value
    tile.found = None
    ok = yield from _measure(ctx, arm, tile, tag, expect=old)
    if ok and old is not None and tile.value != old:
        ctx.note(tag, "reads differently now", old, tile.value)
    return ok


def _retry(ctx, arm, tile, dest_xy, symmetric, tag):
    if not (yield from _relook(ctx, arm, tile, tag + "_relook")):
        return False
    for a in ((arm, 1 - arm)):
        opts, _ = yield from ctx.call(_plan, ctx.arms, ctx.q.clone()[a], a, tile, dest_xy, symmetric, _others(ctx, tile), pool="cpu")
        if opts:
            return (yield from _do(ctx, a, opts[0], tile, tag + "_retry"))
    return False


# ------------------------------------------------------------------------------------------------------------ the script


@script(r"arrange the numbers from left to right to form the largest possible number")
def arrange_largest_number(ctx):
    res = ctx.result
    W = {"jobs": None, "tiles": None}

    def first(ctx):
        """Find the pads and the tiles, read them, put them down largest first. -> False if there is nothing to arrange."""
        yield from S.observe_pose(ctx)
        pads, cands = yield from _find(ctx)
        res["pads"], res["candidates"] = len(pads), len(cands)
        if not pads or not cands:
            res["fail"] = "no pads" if not pads else "no tiles"
            return False
        tiles = yield from _read_tiles(ctx, cands, len(pads))
        if len(tiles) < len(pads):  # still short of a tile per pad: the wrist cameras look over the table from high up
            extra = yield from _scan(ctx, pads, [t.c for t in cands])
            if extra:
                more = yield from _read_tiles(ctx, extra, len(pads) - len(tiles))
                tiles += [t for t in more if all(np.linalg.norm(t.c - u.c) > 0.025 for u in tiles)]
        res["read"] = [t.value for t in tiles]
        ctx.mem["tiles"] = tiles
        if not tiles:
            res["fail"] = "nothing read"
            return False
        res.pop("fail", None)
        W["tiles"] = tiles
        W["jobs"] = yield from _arrange(ctx, pads, tiles)
        return True

    def check(ctx):
        """Every pad seen from above (wrist looks): done when no pad has a tile that is missing, off its centre or not upright (the
        same judgement the fix uses; a pad whose tile reads as another numeral, or that no wrist could look at, is left as it is)."""
        if W["jobs"] is None:
            return False, None
        seen = yield from _verify_pads(ctx, W["jobs"])
        bad = {}
        placed = ctx.mem.get("placed", set())
        for k, (t, p) in enumerate(W["jobs"]):
            why = _bad(t, p, seen.get(k))
            if why is not None and why.startswith("reads") and k not in placed:
                # o2_mugs a1: this pad's tile was never put down by the script (its pick failed every try): what is read there is the
                # empty pad (an empty pad reads as "0", the outline of the pad itself), so the pad is missing its tile
                why = "missing (never placed, " + why + ")"
                seen[k] = None
            ctx.note("check", k, t.value, why or "ok")
            if why is not None and why != "no look" and not why.startswith("reads"):
                bad[k] = seen.get(k)
        return (not bad), bad

    def repair(ctx, bad):
        """Nothing arranged yet: start again. Else put right what the check found (see _fix). -> False when nothing could be done."""
        if W["jobs"] is None:
            return (yield from first(ctx))
        did = yield from _fix(ctx, W["jobs"], W["tiles"], bad)
        return did

    yield from first(ctx)
    yield from S.work_until_done(ctx, check, repair)


def _arrange(ctx, pads, tiles):
    """Plan and make the moves of the tiles onto the pads. -> the jobs [(tile, pad xy)]."""
    res = ctx.result
    yield from _go(ctx, {0: ctx.shell.q_wide[0], 1: ctx.shell.q_wide[1]}, "clear")
    order = sorted(tiles, key=lambda t: -t.value)  # largest first ...
    pad_xy = [p[0] for p in pads][: len(order)]  # ... onto the pads from the robot's left (env -x) to its right
    if len(order) > len(pad_xy):
        order = order[: len(pad_xy)]
    ctx.note("plan", [t.value for t in order], [np.round(p, 3).tolist() for p in pad_xy])
    jobs = list(zip(order, pad_xy))
    # which jobs one hand can do all the way (planned from the observation pose); the hand-offs go first, while the pads are still
    # empty and the middle of the table is clear, then the rest, shortest first
    direct = []
    for t, p in jobs:
        arms_ok = []
        for a in ((0, 1) if t.c[0] < 0.0 else (1, 0)):
            opts, _ = yield from ctx.call(_plan, ctx.arms, ctx.q.clone()[a], a, t, p, t.value == 0, _others(ctx, t), pool="cpu")
            if opts:
                arms_ok.append(a)
        direct.append(bool(arms_ok))
    order_k = sorted(range(len(jobs)), key=lambda k: (direct[k], abs(jobs[k][0].c[0] - jobs[k][1][0])))
    jobs = [jobs[k] for k in order_k]
    ctx.note("jobs", [(t.value, np.round(p, 3).tolist(), "direct" if direct[k] else "hand-off") for (t, p), k in zip(jobs, order_k)])
    done = 0
    ctx.mem["placed"] = set()  # o2_mugs a1: the jobs whose tile this script has put down on its pad (see check)
    for k, (t, p) in enumerate(jobs):
        taken = [x.c for x in tiles if x is not t] + [q for q in pad_xy]
        ok = yield from _move_tile(ctx, t, p, t.value == 0, f"job{k}", taken)
        done += bool(ok)
        if ok:
            ctx.mem["placed"].add(k)
    res["placed"] = done
    return jobs


def _verify_pads(ctx, jobs):
    """Wrist looks straight down at every pad (two at a time): what lies there, read and measured. -> {k: probe Tile or None}."""
    left = sorted([k for k, (_, p) in enumerate(jobs) if p[0] < 0.0], key=lambda k: jobs[k][1][0])
    right = sorted([k for k, (_, p) in enumerate(jobs) if p[0] >= 0.0], key=lambda k: -jobs[k][1][0])
    side, seen = {0: left, 1: right}, {}
    while side[0] or side[1]:
        for a in (0, 1):
            if not side[a] and len(side[1 - a]) > 1:
                side[a].append(side[1 - a].pop())
        pair = {a: side[a].pop(0) for a in (0, 1) if side[a]}
        targets = {a: np.array([jobs[k][1][0], jobs[k][1][1], TZ + 0.01]) for a, k in pair.items()}
        looks = yield from ctx.call(flat.plan_looks, ctx.arms, ctx.rig, ctx.q.clone(), targets, pool="cpu")
        arms_ok = [a for a in pair if a in looks]
        for a in pair:
            if a not in looks:
                seen[pair[a]] = "no look"
        if not arms_ok:
            continue
        seq = bool(looks.get("seq"))
        if not seq:
            yield from _go(ctx, {a: looks[a]["q"] for a in arms_ok}, "verify")
        for a in arms_ok:
            k = pair[a]
            if seq:
                yield from _go(ctx, {a: looks[a]["q"]}, "verify")
            probe = Tile(None, jobs[k][1])
            probe.h = jobs[k][0].h
            ok = yield from _measure(ctx, a, probe, f"verify{k}", expect=jobs[k][0].value)
            seen[k] = probe if ok and probe.read["score"] >= MIN_READ else None
            if seq:
                yield from _go(ctx, {a: ctx.shell.q_wide[a]}, "clear")
    return seen


def _bad(t, p, probe):
    """Why the tile on pad p is not right (None if it is): missing, another numeral, off the pad's centre, or not upright."""
    if probe is None or isinstance(probe, str):
        return "missing" if probe is None else probe
    if probe.value != t.value:
        return f"reads {probe.value}"
    a0, a1 = (t.raster.area if t.raster is not None else 0.0), probe.raster.area
    if a0 > 0 and not (0.6 * a0 < a1 < 1.4 * a0):  # this outline is not the tile alone (held-out: tile + pad merged, 3x the area):
        return None  # a "fix" planned on it grabbed the wrong thing and spoilt a tile that was fine; leave it
    off = float(np.linalg.norm(MV.box_centre(probe.raster, probe.up) - np.asarray(p)))
    tilt = abs(probe.up) if t.value != 0 else min(abs(probe.up), 180.0 - abs(probe.up))
    if off > 0.012 or tilt > FIX_TURN_DEG:
        return f"off {1000 * off:.0f} mm, turned {tilt:.0f} deg"
    return None


def _fix(ctx, jobs, tiles, bad):
    """Put right what the check found: a tile that is off its pad's centre or not upright is picked up where it lies and put down
    again; a pad without its tile: the tile is looked for in the head image (off the pads) and brought. bad: {k: the pad's probe}.
    -> whether a move was tried."""
    tried = False
    for k, (t, p) in enumerate(jobs):
        if k not in bad:
            continue
        probe = bad[k]
        if probe is not None and not isinstance(probe, str):  # on the pad but off: take it from where it lies
            t.raster, t.c, t.up, t.h = probe.raster, probe.c, probe.up, probe.h
        else:
            yield from _go(ctx, {0: ctx.shell.q_wide[0], 1: ctx.shell.q_wide[1]}, "find")
            tf = yield from S.see(ctx, TILE_PROMPTS, consensus=True, threshold=0.12)
            cs = [c for c, _ in (_on_plane(ctx, f.mask, TZ + 0.008) for f, _ in ((f, 0) for f in tf if f.score >= 0.65)) if c is not None]
            cs = [c for c in cs if all(np.linalg.norm(c - q) > 0.045 for _, q in jobs)]  # not on a pad
            if not cs:
                continue
            c = min(cs, key=lambda c: float(np.linalg.norm(c - t.c)))
            t.c = np.asarray(c, dtype=np.float64)
            arm = 0 if t.c[0] < 0.0 else 1
            if not (yield from _relook(ctx, arm, t, f"find{k}")):
                continue
        taken = [x.c for x in tiles if x is not t] + [q for _, q in jobs]
        ok = yield from _move_tile(ctx, t, p, t.value == 0, f"fix{k}", taken)
        if ok:
            ctx.mem.setdefault("placed", set()).add(k)  # o2_mugs a1
        tried = True
    return tried
