"""'Pour the liquid from the first red bottle into the first black bowl, from the second turquoise bottle into the second white bowl,
and from the third violet bottle into the third brown bowl. Then reset the robot arm.' (task pour_by_language)

Ordered pouring by colour words, with both arms; everything comes from the instruction and the cameras:
1. The instruction gives the ordered (source, target) pairs: ordinal, colour words, noun (_pour_by_language_words.parse_pairs).
2. Both hands to the observation pose; one head image: SAM 3 finds the things each noun fits, and each colour phrase gets its own
   thing (one-to-one, on generic colour-name knowledge + SAM 3's '<colour> <noun>' score: _pour_by_language_words.name_things).
3. Every named thing is measured with one low wrist look (skills.inspect: head + wrist visual hull): a bottle's axis, height and
   width, a bowl's rim circle and height. Each arm looks at the things on its own side of the table, both arms at once.
4. The pours run in the told order. Each pour is done by the arm on its bottle's side (a bottle in the middle: the arm that did not
   do the pour before, so the two arms take turns; if that arm finds no way to take and tip it, the other arm tries). The arm takes
   the bottle from the side, low on its body, lifts it a little, carries it upright to beside its bowl, tips it over the bowl's mouth
   by rolling the hand about a level axis, waits while the liquid runs out, rolls back upright, stands the bottle back where it was
   and backs away. Grasp height, hand pitch and the place to tip from are chosen together (_pour_by_language_take): low on the
   bottle (near its centre of mass: a bottle pinched above it turns in the fingers when it lies level), a pitched hand where a bowl
   stands in front of the bottle, and a tipping place that can be reached without lifting the bottle over its neighbours.
   An arm that is not working waits at the observation pose (never where it last looked: that is in the other arm's way).
   While one arm pours, the other already takes the next bottle (only once the pouring arm is tipping and only where their
   working places are apart); a pour starts tipping only after the one before it is back upright (the told order).
5. The end (skills.work_until_done): the script's own check compares each told bowl's opening in the head image with the first
   look at the scene, taken before anything was poured (liquid in a bowl changes what its opening shows). When every bowl shows
   liquid, both arms go home ('then reset the robot arm') and the script keeps looking from there; until then an arm without work
   waits at the observation pose, and a pour whose bowl looks empty (or whose pair was not found) is done again: the things are
   named and measured anew from the cameras, then the bottle is poured.
"""

import math

import cv2
import numpy as np
import torch

from .. import calib, objects as O, skills as S
from ..cameras import robot_mask
from ..ground import script
from .. import pour_among as PP
from . import _pour_by_language_take as TK
from . import _pour_by_language_words as W

TZ = calib.TABLE_Z
APART = 0.2  # two hands' working points closer than this (m) may meet (the cross beam is 18 cm along the closing axis)
APART_PICK = 0.17  # a bottle this far from the other pour's places can be taken while that pour goes on (the beams stay >= 4 cm apart)
MARGIN = 3  # control steps between one pour coming back upright and the next one starting to tip
MIDDLE = 0.07  # a thing within this of the table's middle line (x) belongs to neither side
WAIT = 30  # control steps at the pouring angle (liquid starts to leave a bottle at ~125 deg, it is tipped to 148 deg)
# two arms' body models (with the bottles they hold) nearer than this (m) do not work at the same time. One arm taking the bottle
# beside the bowl the other is pouring into from in front of the row measures 36-43 mm (a corner of its hand's cross beam to the
# pouring bottle's neck) and went through without touching in held-out runs; waiting for it instead costs about 130 steps.
GAP = 0.03
HIGH = len(TK.OPTIONS) - 1  # the last grasp option is the high one (above the bottle's centre of mass)
# the check: each bowl's opening in the head image now against the first look (both hands at the observation pose then)
OPEN_SHARE = 0.7  # [src:hand-set] the inner part of the measured rim circle (radius share) that is compared: the rim and its edge are left out
OPEN_GRID = 0.002  # [src:hand-set] spacing (m) of the points laid over the opening and projected into the head image
OPEN_MIN_PX = 20  # [src:hand-set] fewer head pixels than this over the opening (out of view, behind an arm): no verdict from this image
# [src:hand-set] a pixel of the opening counts as changed past this CIELAB distance (OpenCV 8-bit units) from the first look; on head
#   frames of a held-out V2R episode (seed 101 layout 20) an untouched bowl differed by a median 2-3 units, liquid in it by 20-35
PIX_DE = 12.0
# [src:hand-set] a bowl holds liquid when at least this share of its opening's pixels changed (same frames: <= 0.002 before its pour,
#   0.67-0.85 after it)
FILLED = 0.3
SETTLE = 2  # [src:hand-set] control steps before the head image is read for the check (a fresh frame after the hands moved)


class Thing:
    """A thing the instruction names: its head mask, prompts and (after its wrist look) its precise shape."""

    def __init__(self, key, found, prompts, role):
        self.key, self.found, self.prompts, self.role = key, found, prompts, role
        self.est = None

    @property
    def xy(self):
        cyl = self.cylinder() if self.est is not None and self.est.ok else None
        if cyl is not None:
            return np.asarray(cyl[0], dtype=np.float64)[:2]
        if self.est is not None and self.est.ok:
            return np.asarray(self.est.centre, dtype=np.float64)[:2]
        return np.asarray(self.found.xy, dtype=np.float64)[:2]

    def cylinder(self):
        """(centre, radius, height): the thing as the upright cylinder of its measured outline (pour_among.cylinder_of)."""
        if getattr(self, "_cyl_of", None) is not self.est:
            self._cyl_of, self._cyl = self.est, PP.cylinder_of(self.est)
        return self._cyl

    def points(self, step=3):
        if self.est is not None and self.est.ok:
            if getattr(self, "_prof_of", None) is not self.est:
                self._prof_of, self._prof = self.est, PP.profile_points(PP.profile_of(self.est))
            if len(self._prof):
                return self._prof
        if self.est is not None and self.est.ok:
            return self.est.points[::step]
        if self.found.coarse is not None and self.found.coarse.ok:
            return self.found.coarse.points[::step]
        return np.zeros((0, 3))

    def disc(self):
        """(xy, radius, height) for carry heights, or None when the thing has not been measured at all (no wrist look, no coarse
        shape from the head image)."""
        cyl = self.cylinder()
        if cyl is not None:
            return (cyl[0], cyl[1], cyl[2])
        e = self.est if self.est is not None and self.est.ok else self.found.coarse
        if e is None or not e.ok:
            return None
        r = float(np.percentile(np.linalg.norm(e.points[:, :2] - self.xy, axis=1), 95))
        return (self.xy, r, float(e.height))


def see_named(ctx, pairs):
    """The thing each (noun, phrase) of the pairs names, from the current head image. -> {(noun, phrase): Found}."""
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    by_noun = {}
    for p in pairs:
        for r in (p.src, p.dst):
            by_noun.setdefault(r.noun, [])
            if r.phrase not in by_noun[r.noun]:
                by_noun[r.noun].append(r.phrase)
    out = {}
    for noun, phrases in by_noun.items():
        things, pick, info = yield from ctx.call(W.name_things, ctx.head, rgb, noun, phrases, rm)
        ctx.note("named", noun, pick, info)
        for ph in phrases:
            i = pick.get(ph)
            if i is None:
                continue
            t = things[i]
            text = f"{ph} {noun}".strip()
            f = S.Found(float(t["scores"].get(ph, t["score"])), t["mask"], text, np.asarray(t["xy"]))
            f.info.update(phrase=ph, lab=None if t["lab"] is None else np.round(t["lab"], 1).tolist(), area_px=int(t["mask"].sum()))
            out[(noun, ph)] = f
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": rgb, "found": list(out.values()), "prompts": [k[1] + " " + k[0] for k in out]})
    return out


def _opening_points(c, r, z):
    """Points (N, 3) over the inner part of a container's opening at its rim's height: seen from the head camera, the pixels they fall
    on show the inside of the container (or what is in it)."""
    h = OPEN_SHARE * r
    g = np.arange(-h, h + 1e-9, OPEN_GRID)
    X, Y = np.meshgrid(g, g)
    keep = X ** 2 + Y ** 2 <= h * h
    return np.stack([c[0] + X[keep], c[1] + Y[keep], np.full(int(keep.sum()), z)], 1)


def opening_change(cam, ref, now, rm, pts):
    """Share of the opening's head pixels whose colour changed since the reference image (both from the same fixed head camera),
    leaving out the robot's own arms now (rm). -> (share or None when too few pixels are in view, number of pixels compared)."""
    u, v, d = cam.project(pts)
    ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
    ok = (d > 0.05) & (ui >= 0) & (ui < cam.W) & (vi >= 0) & (vi < cam.H)
    pix = np.unique(np.stack([vi[ok], ui[ok]], 1), axis=0) if ok.any() else np.zeros((0, 2), int)
    if len(pix):
        pix = pix[~rm[pix[:, 0], pix[:, 1]]]
    if len(pix) < OPEN_MIN_PX:
        return None, int(len(pix))
    la = cv2.cvtColor(np.ascontiguousarray(ref), cv2.COLOR_RGB2LAB).astype(np.float32)[pix[:, 0], pix[:, 1]]
    lb = cv2.cvtColor(np.ascontiguousarray(now), cv2.COLOR_RGB2LAB).astype(np.float32)[pix[:, 0], pix[:, 1]]
    return float((np.linalg.norm(la - lb, axis=1) > PIX_DE).mean()), int(len(pix))


def side_of(x):
    return None if abs(x) <= MIDDLE else (0 if x < 0 else 1)


def job_arms(items):
    """An arm for every pour (None for a pair that was not found): the bottle's side; a bottle in the middle goes to the arm that did
    not do the pour before it (or, for the first pour, the one that does not do the next), so that the arms take turns; then the
    bowl's side."""
    arms = [None if it is None else side_of(it["src"].xy[0]) for it in items]
    for k, it in enumerate(items):
        if it is None or arms[k] is not None:
            continue
        prev = next((arms[j] for j in range(k - 1, -1, -1) if arms[j] is not None), None)
        nxt = next((arms[j] for j in range(k + 1, len(items)) if items[j] is not None and arms[j] is not None), None)
        if prev is not None:
            arms[k] = 1 - prev
        elif nxt is not None:
            arms[k] = 1 - nxt
        else:
            s = side_of(it["dst"].xy[0])
            arms[k] = s if s is not None else 1
    return arms


def look_shares(things, items, arms):
    """Which arm measures which thing: its side of the table; things in the middle go to the arm with the lighter share (on a tie the
    arm that pours with them), so that both arms are done looking at about the same time. Each arm's list in the order the pours
    need them."""
    share = {0: [], 1: []}
    first = {}
    for k, it in enumerate(items):
        for t in (it["src"], it["dst"]):
            first.setdefault(t.key, (k, arms[k]))
    mids = []
    for t in things:
        s = side_of(t.xy[0])
        if s is None:
            mids.append(t)
        else:
            share[s].append(t)
    for t in sorted(mids, key=lambda t: first.get(t.key, (99, 0))[0]):
        if len(share[0]) != len(share[1]):
            s = 0 if len(share[0]) < len(share[1]) else 1
        else:
            s = first.get(t.key, (0, 1))[1]
        share[s].append(t)
    for a in (0, 1):
        share[a].sort(key=lambda t: first.get(t.key, (99, 0))[0])
    return share


def _seg_dist(a, b, p):
    d = b - a
    t = 0.0 if float(d @ d) < 1e-12 else min(1.0, max(0.0, float((p - a) @ d) / float(d @ d)))
    return float(np.linalg.norm(a + t * d - p))


def path_gap(P, Q):
    """Smallest distance between two polylines of table points."""
    P = [np.asarray(p, dtype=np.float64)[:2] for p in P]
    Q = [np.asarray(q, dtype=np.float64)[:2] for q in Q]
    if len(P) == 1:
        P = P * 2
    if len(Q) == 1:
        Q = Q * 2
    best = math.inf
    for i in range(len(P) - 1):
        for j in range(len(Q) - 1):
            best = min(best, _seg_dist(P[i], P[i + 1], Q[j]), _seg_dist(P[i], P[i + 1], Q[j + 1]), _seg_dist(Q[j], Q[j + 1], P[i]),
                       _seg_dist(Q[j], Q[j + 1], P[i + 1]))
    return best


def footprint(st, k):
    """Where job k's hand works on the table: its bottle, the tipping start, the hand on the way to the pouring angle."""
    pl = st["plan"][k]
    fp = [st["bottle_xy"][k]]
    if pl is not None:
        fp += [pl.stand_xy] + [np.asarray(x, dtype=np.float64) for x in pl.info["hand_xy"]]
    return fp


def wait_for(ctx, pred, max_steps=10 ** 6):
    for _ in range(max_steps):
        if pred():
            return True
        yield
    return bool(pred())


@script(r"^pour the (?P<stuff>[a-z ]+?) (?P<clauses>from the (?:first|1st) [a-z ]+? (?:in)?to the (?:first|1st) [a-z ]+?"
        r"(?:,? (?:and )?from the [a-z0-9]+ [a-z ]+? (?:in)?to the [a-z0-9]+ [a-z ]+?)+)\.(?:\s*then (?P<after>[a-z ]+?)\.?)?\s*$")
def pour_in_order(ctx, stuff, clauses, after=None):
    pairs = W.parse_pairs(clauses)
    ctx.result["pairs"] = [(p.src.text(), p.dst.text()) for p in pairs]
    if not pairs:
        ctx.result["fail"] = "no pairs"
        yield from S.hold(ctx)
    yield from S.observe_pose(ctx)
    ref = ctx.rgb("cam_head").copy()  # the scene before anything was poured, both hands out of the head camera's way: the check's reference
    found = {}
    for _ in range(3):
        got = yield from see_named(ctx, pairs)
        found.update({k: f for k, f in got.items() if k not in found})
        if all((r.noun, r.phrase) in found for p in pairs for r in (p.src, p.dst)):
            break
        yield from ctx.steps(3)
    yield from S.scene(ctx)  # monocular depth (where to look from) and coarse shapes of everything (arm clearance)
    things = {}
    for (noun, ph), f in found.items():
        things[(noun, ph)] = Thing((noun, ph), f, [f.prompt, noun] if f.prompt != noun else [noun], noun)
    coarse = yield from S.estimate_all(ctx, [t.found for t in things.values()], prompts=[t.prompts for t in things.values()])
    for t, e in zip(things.values(), coarse):
        t.found.coarse = e
    items = []
    for p in pairs:
        s, d = things.get((p.src.noun, p.src.phrase)), things.get((p.dst.noun, p.dst.phrase))
        if s is None or d is None:
            ctx.note("pair not found", p.src.text(), p.dst.text())
            items.append(None)
            continue
        items.append({"src": s, "dst": d})
    ok_items = [it for it in items if it is not None]
    sources = {it["src"].key for it in ok_items}
    if not ok_items:  # nothing to start with: the check finds every bowl empty and each pour is tried again from a new look
        ctx.result["fail"] = "nothing found"
    n = len(items)
    arms = job_arms(items)
    shares = look_shares(list(things.values()), [it for it in items if it is not None], [a for it, a in zip(items, arms) if it is not None])
    ctx.result["arms"] = arms
    ctx.note("plan", {"arms": arms, "looks": {a: [t.key[1] + " " + t.key[0] for t in shares[a]] for a in (0, 1)},
                      "pairs": [None if it is None else (it["src"].key[1], np.round(it["src"].xy, 3).tolist(), it["dst"].key[1], np.round(it["dst"].xy, 3).tolist()) for it in items]})
    st = {"commit": [None] * n, "tipped": [None] * n, "away": [None] * n, "plan": [None] * n, "bottle_xy": [None] * n, "failed": [False] * n,
          "looked": [False, False], "owner": list(arms), "state": ["todo"] * n, "tried": [set() for _ in range(n)],
          "planned": [False] * n, "rank": [{} for _ in range(n)], "poses": [None] * n, "gaps": {}}
    for k, it in enumerate(items):
        if it is None:
            st["commit"][k] = st["tipped"][k] = st["away"][k] = 0
            st["failed"][k], st["state"][k] = True, "done"
        else:
            st["bottle_xy"][k] = it["src"].xy

    def others(skip):
        """Points of every named thing except those in `skip` (arm clearance), and (xy, r, h) discs for carry heights."""
        pts, discs = [], []
        for t in things.values():
            if t in skip:
                continue
            pts.append(t.points())
            dc = t.disc()
            if dc is not None:
                discs.append(dc)
        return (np.concatenate(pts) if pts else np.zeros((0, 3))), discs

    def finish_job(k, why):
        if why:
            st["failed"][k] = True
            ctx.note("pour failed", k, why)
            ctx.result.setdefault("failures", []).append((k, why))
        for key in ("tipped", "commit", "away"):
            if st[key][k] is None:
                st[key][k] = ctx.t

    def waiting(arm):
        """(points, radii) of an arm's body model where it waits (the observation pose): what the other arm's tipping keeps clear of."""
        P, rad = ctx.arms.body(arm, ctx.shell.q_wide[arm])
        return P[0].cpu().numpy(), rad.cpu().numpy()

    def park(arm):
        """The arm to the observation pose unless it is there: an arm that is not working stays out of the other arm's way."""
        if st.get("ready_to_check") == arm and all(state == "done" for state in st["state"]):
            return
        if float((ctx.q[arm] - ctx.shell.q_wide[arm]).abs().max()) > 0.05:
            yield from S.retreat(ctx, arm, v=0.16)

    def mine_before(arm, k):
        """An earlier pour that is now this arm's to do (handed over by the other arm while this one waited for its turn)."""
        return any(st["state"][j] == "todo" and st["owner"][j] == arm for j in range(k))

    def remember(k, arm, pp, pl, est):
        """Job k's poses for the two-arm checks: its grasp (pre-grasp, grasp, lift), its pour (start, the tipping path) and the points
        of its bottle in the hand."""
        _, body_h = TK.mouth_and_body(pp, est)
        st["poses"][k] = {"arm": arm, "pick": [pp.q_pre, pp.q, pp.q_lift], "pour": [pp.q_lift, pl.q_start] + list(pl.out[::3]) + [pl.out[-1]],
                          "held": body_h[:: max(1, len(body_h) // 120)]}
        st["gaps"] = {key: v for key, v in st["gaps"].items() if k not in key[:2]}

    def bodies_apart(k, j, what):
        """Whether job k's arm can do `what` ('pick': take its bottle, 'pour': carry it to its tipping start and tip) while job j's
        arm is still at its pour or putting its bottle back: the two arms' body models, with the bottles they hold, stay GAP apart
        over those poses (computed once per pair). The table distances of path_gap know only the hands' working points: with a
        pour made from in front of the row the pouring arm's forearm and the up-turned bottle reach into the other arm's side."""
        a, b = st["poses"][k], st["poses"][j]
        if a is None or b is None or a["arm"] == b["arm"]:
            return True
        key = (k, j, what)
        if key not in st["gaps"]:
            Qa, held_a = (a["pick"], None) if what == "pick" else (a["pour"], a["held"])
            st["gaps"][key] = TK.bodies_gap(ctx.arms, a["arm"], Qa, held_a, b["arm"], b["pour"] + b["pick"][1:], b["held"])
            ctx.note("arms gap", k, j, what, round(st["gaps"][key], 3))
        return st["gaps"][key] >= GAP

    def consecutive(arm, prev, nxt):
        return (0 <= prev < nxt < n and items[nxt] is not None
                and side_of(items[nxt]["src"].xy[0]) == arm
                and st["owner"][prev] == arm and st["owner"][nxt] == arm
                and not st["failed"][prev])

    def job(arm, k):
        """One pour. -> 'done', 'hand' (this arm has no way to take and tip the bottle: the other arm may try) or 'later' (an earlier
        pour has come to this arm meanwhile)."""
        it = items[k]
        src, dst = it["src"], it["dst"]
        ctx.note("job", k, "arm", arm, src.key[1], dst.key[1])
        st["tried"][k].add(arm)
        rim_c, rim_r = O.rim_circle(dst.est)
        rim = np.array([rim_c[0], rim_c[1], TZ + dst.est.height])
        obst, discs = others([src])
        obst2, _ = others([src, dst])
        _, other_mask = S.obstacles_except(ctx, src.found.mask)
        side = np.array([-1.0, 0.0]) if arm == 0 else np.array([1.0, 0.0])
        r_held = None  # the half width the hand holds, set from the grasp's contact width once a grasp is planned
        # the grasp and the tipping are planned together before the bottle is touched (the grasp decides the wrist's range)
        held, pl, pp, waited = None, None, None, False
        for attempt in range(2):
            if attempt:  # missed: look at the bottle again (it may have been pushed) and plan anew
                src.est = (yield from S.inspect(ctx, src.found, src.prompts, looks=("low",), arm=arm, only_arm=True, azims=(45.0, 30.0, 60.0, 0.0))) or src.est
                obst, discs = others([src])
            pp, pl, pinfo = yield from ctx.call(TK.plan_take_and_tip, ctx.arms, arm, ctx.q.clone(), src.est, rim, float(rim_r), things=discs,
                                                pick_obstacles=obst, tip_obstacles=obst2, target_pts=dst.points(), side=side, cam=ctx.head,
                                                other_mask=other_mask, guard=waiting(1 - arm), pool="cpu")
            ctx.note("take and tip plan", k, attempt, pinfo, None if pl is None else pl.info, "rim", np.round(rim, 3).tolist(), round(float(rim_r), 3))
            if attempt == 0:
                # a bottle in the middle is within both arms' reach: if this arm can only take it high (or not at all), the other
                # arm plans too, and the pour goes to the arm with the lower grasp (a bottle pinched high turns in the fingers when
                # it lies level: V1R held-out, 11 of 45 such bottles were stood back leaning and fell over)
                r = TK.rank_of(pinfo) if pl is not None else None
                st["rank"][k][arm] = HIGH + 1 if r is None else r
                other = 1 - arm
                if side_of(src.xy[0]) is None and st["rank"][k][arm] >= HIGH:
                    if other not in st["tried"][k]:
                        ctx.note("only a high grasp or none with this arm: the other arm plans", k, st["rank"][k][arm])
                        st["plan"][k], st["planned"][k] = None, False
                        return "hand"
                    if st["rank"][k].get(other, HIGH + 1) < st["rank"][k][arm]:
                        ctx.note("the other arm has the better grasp", k, dict(st["rank"][k]))
                        st["plan"][k], st["planned"][k] = None, False
                        return "hand"
            if pp is None or pl is None:
                break
            st["plan"][k], st["bottle_xy"][k], st["planned"][k] = pl, np.asarray(pp.g.pos[:2], dtype=np.float64), True
            remember(k, arm, pp, pl, src.est)
            r_held = 0.5 * float(pp.g.cw)
            # the next bottle is taken once the pours before are tipping, and only where they do not work (every earlier pour counts:
            # one that failed must not let this one past the one before it - held-out s101 layout 17: two arms tipped side by side)
            if k > 0 and not waited:
                if not (consecutive(arm, k - 1, k) and st["state"][k - 1] == "done"):
                    yield from park(arm)
                yield from wait_for(ctx, lambda: mine_before(arm, k) or all(st["tipped"][j] is not None for j in range(k)))
                yield from wait_for(ctx, lambda: mine_before(arm, k) or all(
                    st["away"][j] is not None or (path_gap([st["bottle_xy"][k]], footprint(st, j)) >= APART_PICK and bodies_apart(k, j, "pick"))
                    for j in range(k)))
                if mine_before(arm, k):
                    st["plan"][k], st["planned"][k] = None, False
                    return "later"
                waited = True
            # centre_look: at the pre-grasp this hand's wrist camera measures how far off the fingers' middle line the bottle is (it
            # leaves only 3-4 mm each side in the open hand) and the hand shifts before it goes in (skills.side_centre)
            held = yield from S.pick(ctx, src.est, arm=arm, only_arm=True, cands=[pp.g], lift=0.03, retries=0, obstacles=obst, other_mask=other_mask,
                                     flips=(PP.flip_of(pp),), centre_look=src.prompts, v_move=0.17)
            if held is not None:
                break
        if held is None or pl is None:
            why = "not grasped" if pl is not None else ("no grasp" if pp is None else "no tip plan")
            if attempt == 0 and pl is None and st["rank"][k].get(1 - arm, HIGH + 1) < HIGH + 1:
                ctx.note("no plan with this arm: back to the other arm", k, why)  # which has a plan (a high grasp)
                st["plan"][k], st["planned"][k] = None, False
                return "hand"
            yield from S.retreat(ctx, arm)  # out of the way first: the next pour may start as soon as this one is given up
            finish_job(k, why)
            return "done"
        if float(np.abs(PP._np(held.plan.R) - PP._np(pp.R)).max()) > 1e-3 or float(np.linalg.norm(np.asarray(held.plan.pos) - np.asarray(pp.pos))) > 0.002:
            mouth_h, body_h = TK.mouth_and_body(held.plan, src.est)  # another grasp than planned: plan the tipping again from here
            pl = yield from ctx.call(TK.plan_tip, ctx.arms, arm, ctx.q[arm].clone(), held.plan.R, mouth_h, body_h, rim, float(rim_r), obstacles=obst2,
                                     target_pts=dst.points(), side=side, guard=waiting(1 - arm), pool="cpu")
            ctx.note("tip plan again", k, None if pl is None else pl.info)
            if pl is None:
                yield from TK.put_back(ctx, held, discs, r_held)
                yield from S.retreat(ctx, arm)
                finish_job(k, "no tip plan")
                return "done"
            st["plan"][k] = pl
            remember(k, arm, held.plan, pl, src.est)
        # carry to the tipping start once the pour before is tipping and our places are apart (else once it has gone away);
        # tip once the pour before is back upright
        if k > 0:
            yield from wait_for(ctx, lambda: all(st["away"][j] is not None or (path_gap(footprint(st, k), footprint(st, j)) >= APART and bodies_apart(k, j, "pour"))
                                                 for j in range(k)))
        yield from PP.approach(ctx, held, pl, discs, r_held)
        if k > 0:
            yield from wait_for(ctx, lambda: all(st["commit"][j] is not None for j in range(k)) and ctx.t >= max(st["commit"][:k]) + MARGIN)
        ctx.note("tip", k, "grip", round(float(ctx.grip[arm]), 3))
        yield from TK.tip(ctx, held, pl, wait=WAIT, on_full=lambda: st["tipped"].__setitem__(k, ctx.t))
        st["commit"][k] = ctx.t
        ctx.result.setdefault("poured", []).append(k)
        yield from TK.put_back(ctx, held, discs, r_held)
        # back to the observation pose before the other arm may come near: a hand left above the bottle it put back stands in the
        # way of the next pour beside it (held-out s102: the next bottle was blocked at 135 deg and poured 12 cm beside its bowl)
        if k == n - 1 and all(state == "done" for state in st["state"][:k]):
            # The bottle is back on the table. Let the camera check the bowls here.
            # If an arm hides a bowl, check() moves both to the observation pose.
            st["ready_to_check"] = arm
        elif not consecutive(arm, k, k + 1):
            yield from S.retreat(ctx, arm, v=0.16)
        finish_job(k, None)
        return "done"

    def worker(arm):
        for t in shares[arm]:
            # a thing to be taken from the side is looked at from 30-60 deg off the head camera's direction: two views from about
            # the same side bound its depth poorly (bottle centres came out 8-10 mm too far back), and the grasp leaves 3-4 mm
            az = (45.0, 30.0, 60.0, 0.0) if t.key in sources else None
            t.est = yield from S.inspect(ctx, t.found, t.prompts, looks=("low",), arm=arm, only_arm=True, azims=az)
            if t.est is None or not t.est.ok:
                t.est = t.found.coarse
            cyl = t.cylinder()
            ctx.note("measured", t.key[1] + " " + t.key[0], None if cyl is None else (np.round(cyl[0], 4).tolist(), round(cyl[1], 4), round(cyl[2], 4)))
        st["looked"][arm] = True
        # an arm that does not start the first pour waits at the observation pose, not where it last looked: a hand left low over
        # the table there is in the other arm's way (V1R official: 15 of the 16 episodes whose first pour missed its bowl had the
        # idle hand's fingers pushed in; the pouring hand ran into it and the bottle turned in its fingers)
        first = next((k for k in range(n) if st["state"][k] == "todo"), None)
        if first is None or st["owner"][first] != arm:
            yield from park(arm)
        yield from wait_for(ctx, lambda: all(st["looked"]))  # the other arm's looks are done: the table is free for the pours
        while True:
            k = next((j for j in range(n) if st["state"][j] == "todo" and st["owner"][j] == arm), None)
            if k is None:
                yield from park(arm)
                # nothing of this arm's left; stay (at the observation pose) while a pour of the other arm could still come over
                # (a bottle in the middle that the other arm has not planned yet)
                if not any(st["state"][j] != "done" and not st["planned"][j] and side_of(st["bottle_xy"][j][0]) is None for j in range(n)):
                    break
                yield
                continue
            st["state"][k] = "busy"
            res = yield from job(arm, k)
            if res == "hand":
                st["owner"][k], st["state"][k] = 1 - arm, "todo"
                yield from park(arm)
            elif res == "later":
                st["state"][k] = "todo"
            else:
                st["state"][k] = "done"
        # its pours are done: the arm waits at the observation pose. It goes home with the other one at the end ('then reset the
        # robot arm'): an arm at home lies low in front of the table, where the other arm's pours are made from (held-out: a bottle
        # tipped from in front of the row stopped at 120 deg against the arm that had gone home, and the pour ran out of time)
        yield from park(arm)

    def return_home(c):
        obstacles, _ = others([])
        stationary = [a for a in (0, 1) if not c.arms.path_clear(
            a, c.q[a], c.q_start[a], obstacles=obstacles)]
        for a in stationary:
            yield from S.retreat(c, a)
        yield from S.go_home(c)

    def redo(k):
        """Pour k again (or for the first time, when its pair was not found): name the things from a new head image, measure its
        bottle and bowl again (either may have moved), then pour with the arm on the bottle's side. -> False when they cannot be found
        or measured."""
        st.pop("ready_to_check", None)
        p = pairs[k]
        yield from S.observe_pose(ctx)
        got = yield from see_named(ctx, pairs)
        fs, fd = got.get((p.src.noun, p.src.phrase)), got.get((p.dst.noun, p.dst.phrase))
        if fs is None or fd is None:
            ctx.note("redo: pair not found", k)
            return False
        yield from S.scene(ctx)
        coarse = yield from S.estimate_all(ctx, [fs, fd], prompts=[[fs.prompt, p.src.noun], [fd.prompt, p.dst.noun]])
        ends = []
        for f, r, e in ((fs, p.src, coarse[0]), (fd, p.dst, coarse[1])):
            f.coarse = e
            key = (r.noun, r.phrase)
            t = things.get(key)
            if t is None:
                t = things[key] = Thing(key, f, [f.prompt, r.noun] if f.prompt != r.noun else [r.noun], r.noun)
            t.found, t.est = f, None
            ends.append(t)
        src, dst = ends
        arm = side_of(float(src.xy[0]))
        if arm is None:
            arm = st["owner"][k] if st["owner"][k] is not None else 1
        for t in ends:
            az = (45.0, 30.0, 60.0, 0.0) if t is src else None
            e = yield from S.inspect(ctx, t.found, t.prompts, looks=("low",), arm=arm, only_arm=True, azims=az)
            t.est = e if e is not None and e.ok else None
        yield from park(arm)
        if src.est is None or dst.est is None:
            ctx.note("redo: not measured", k)
            return False
        items[k] = {"src": src, "dst": dst}
        for key in ("commit", "tipped", "away", "plan", "poses"):
            st[key][k] = None
        st["bottle_xy"][k] = src.xy
        st["failed"][k], st["state"][k], st["planned"][k], st["tried"][k], st["rank"][k], st["owner"][k] = False, "busy", False, set(), {}, arm
        ctx.note("redo", k, "arm", arm)
        res = yield from job(arm, k)
        if res == "hand":
            yield from park(arm)
            st["owner"][k] = 1 - arm
            res = yield from job(1 - arm, k)
        st["state"][k] = "done"
        for a in (0, 1):
            yield from park(a)
        return True

    def check(c):
        """Done when every told bowl's opening shows liquid: its head pixels differ from the first look. -> (done, the pours whose
        bowls look empty or were never found and measured)."""
        regions = {}
        for k in range(n):
            e = None if items[k] is None else items[k]["dst"].est
            if e is None or not e.ok:
                continue
            rim_c, rim_r = O.rim_circle(e)
            regions[k] = _opening_points(np.asarray(rim_c, dtype=np.float64)[:2], float(rim_r), TZ + float(e.height))
        if regions and not all(S.head_sees(c, P)[0] for P in regions.values()):  # an arm hides a bowl: both hands to the observation pose
            yield from S.observe_pose(c)
        yield from c.steps(SETTLE)
        now, rm = c.rgb("cam_head"), robot_mask(c.head, c.arms, c.q)
        empty, seen = [], {}
        for k in range(n):
            if k not in regions:
                empty.append(k)
                continue
            share, n_px = opening_change(c.head, ref, now, rm, regions[k])
            seen[k] = (None if share is None else round(share, 3), n_px)
            if share is None or share < FILLED:
                empty.append(k)
        c.note("bowls check", seen, "empty", empty)
        return (not empty), empty

    def repair(c, what):
        did = False
        for k in sorted(what):
            r = yield from redo(k)
            did = did or r is not False
        return did

    yield from ctx.parallel(worker(0), worker(1))
    ctx.result["arms"] = list(st["owner"])
    ctx.result["failed"] = [k for k in range(n) if st["failed"][k]]
    # 'then reset the robot arm': after the check says every bowl has its liquid (skills.work_until_done)
    yield from S.work_until_done(ctx, check, repair, home=return_home)
