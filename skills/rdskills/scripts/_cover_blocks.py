"""Helpers of scripts/cover_blocks.py: cover small things with upside-down containers in a told order, remember what is under which
cover, uncover them in another told order.

Generic pieces (no task name, no layout facts): colour words <-> seen things (median hue of the head mask), least-travel assignment of
covers to things, straight-down grasps across an upright round thing, and a two-arm job runner for "a sequence of pick-and-place jobs
whose effects must happen one after the other" (each job's state change waits until the previous job's change has happened; the part
of a job before its change overlaps with the other arm's work). Everything comes from the head image, the instruction, the robot model
and the policy's own actions (memory)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import itertools
import math

import numpy as np

from .. import calib, grasp as G, seg
from .. import skills as S
from ..kin import hand_rot
from ..motion import Grip, JointMove, Line

TZ = calib.TABLE_Z
REL = 0.004  # let a carried thing go this far above the table
MARGIN = 3  # control steps between two state changes that must happen one after the other

# ---------------------------------------------------------------------- colours


def colour_cost(hsv, word):
    """How badly a median HSV (OpenCV ranges) fits a colour word: 0 = right on the word's hue; about 1 per 25 hue units off;
    +1 when the thing is too grey or too dark for its hue to mean much."""
    if hsv is None:
        return 3.0
    h, s, v = (float(x) for x in hsv)
    w = {"gray": "grey", "golden": "yellow", "gold": "yellow", "magenta": "pink"}.get(word, word)
    if w in seg.COLOUR_HUES:
        lo, hi = seg.COLOUR_HUES[w]
        c = 0.0 if w == "red" else 0.5 * (lo + hi)
        d = abs((h - c + 90.0) % 180.0 - 90.0)
        return d / 25.0 + (1.0 if s < 60 else 0.0) + (1.0 if v < 50 else 0.0)
    return 0.0 if seg.colour_name(hsv) == w else 2.0


def match_colours(founds, words, max_cands=8):
    """One distinct seen thing per colour word: the assignment with the least total colour misfit (SAM score breaks ties).
    -> ([Found] in the order of `words`, cost per word) or (None, None)."""
    cands = list(founds[:max_cands])
    if len(cands) < len(words):
        return None, None
    best, bc = None, math.inf
    for perm in itertools.permutations(range(len(cands)), len(words)):
        c = sum(colour_cost(cands[i].info.get("hsv"), w) - 0.2 * cands[i].score for i, w in zip(perm, words))
        if c < bc:
            best, bc = perm, c
    return [cands[i] for i in best], [round(colour_cost(cands[i].info.get("hsv"), w), 2) for i, w in zip(best, words)]


def least_total(cost):
    """Rows to distinct columns with the least total cost (brute force: a handful of rows). cost (R, C), R <= C -> [column per row]."""
    R, C = cost.shape
    best, bc = None, math.inf
    for perm in itertools.permutations(range(C), R):
        c = float(sum(cost[r, p] for r, p in enumerate(perm)))
        if c < bc:
            best, bc = list(perm), c
    return best


def same_thing(f, g, overlap=0.3, near=0.03):
    """Two head detections of one thing: masks overlap or their table points are close."""
    inter = float((f.mask & g.mask).sum())
    return inter > overlap * min(float(f.mask.sum()), float(g.mask.sum())) or float(np.hypot(*(np.asarray(f.xy[:2]) - np.asarray(g.xy[:2])))) < near


# ---------------------------------------------------------------------- shapes and grasps


def moved(est, xy):
    """The same perceived shape, translated so that its footprint centre is at xy (where the policy itself put the thing)."""
    d = np.array([xy[0] - est.centre[0], xy[1] - est.centre[1], 0.0])
    return replace(est, points=est.points + d, centre=(float(xy[0]), float(xy[1])), info=dict(est.info), views=[])


def radius(est):
    return 0.5 * float(max(est.size))


def top_grasps(est, angles_deg=(90.0, 75.0, 105.0, 60.0, 120.0), tilts_deg=(0.0, 12.0, -12.0)):
    """Grasps across an upright, roundish thing from straight above, through its footprint centre: fingers wide open, closing axis at
    the given headings (90 deg = along y: the hand is narrow across its closing axis, 6 cm instead of 18 cm, so two hands working side by
    side along x stay apart), fingertips a bit below its mid-height (a grasp there tolerates a height estimate that is off by a cm or
    two), small hand leans only (a held cover must stay upright). Width between the fingers from the shape's slice at the pads."""
    out = []
    h, cx, cy = est.height, est.centre[0], est.centre[1]
    for di, frac in enumerate((0.45, 0.35, 0.55)):
        zt = max(0.012, min(h - 0.025, frac * h))  # fingertip height above the table
        sl = est.slice(max(0.0, zt - 0.004), zt + 0.015)
        if len(sl) < 5:
            sl = est.points
        for k, a in enumerate(angles_deg):
            ang = math.radians(a)
            u = np.array([math.cos(ang), math.sin(ang)])
            pr = (sl[:, :2] - np.array([cx, cy])) @ u
            cw = float(pr.max() - pr.min()) + est.res
            half = min(0.5 * calib.OPEN_GAP - 0.001, 0.5 * cw + 0.02)
            cost = 0.01 * k + 0.02 * di + (0.1 if cw > calib.OPEN_GAP - 0.01 else 0.0)
            g = G.Grasp(np.array([cx, cy, est.table_z + zt + calib.TIP]), ang, half, cw, cost, zt, False, "top", tuple(math.radians(t) for t in tilts_deg))
            g.info["frac"] = frac
            out.append(g)
    out.sort(key=lambda g: g.cost)
    return out


def seg_dist(a, b, p):
    a, b, p = (np.asarray(v, dtype=np.float64)[:2] for v in (a, b, p))
    d = b - a
    t = 0.0 if float(d @ d) < 1e-12 else min(1.0, max(0.0, float((p - a) @ d) / float(d @ d)))
    return float(np.linalg.norm(a + t * d - p))


def carry_bottom(things, a, b, r_held, clear=0.025, floor=0.04):
    """Bottom height (absolute z) at which a held thing of footprint radius r_held can be carried straight from a to b over the table:
    above the tallest of `things` [(xy, radius, height)] whose footprint comes near the path, + `clear`; at least `floor` up."""
    need = 0.0
    for xy, r, h in things:
        if seg_dist(a, b, xy) < r_held + r + 0.01:
            need = max(need, h)
    return TZ + max(floor, need + clear)


# ---------------------------------------------------------------------- plan


@dataclass
class Job:
    kind: str  # "cover": a cover from where it stands onto a thing; "uncover": a cover off a thing back to where it stood
    cup: int  # which cover (index into Plan.covers)
    src: np.ndarray
    dst: np.ndarray
    colour: str | None = None  # colour of the covered thing (cover: what it will hide; uncover: what is to be shown)
    arms: tuple = (0, 1)  # arms that reach both ends
    info: dict = field(default_factory=dict)


@dataclass
class Plan:
    jobs: list
    covers: list  # Estimate per cover, as first seen
    things: list  # Estimate per covered thing
    colours: list  # colour word per thing (None if not told)
    per_arm: tuple = ((), ())
    other: dict = field(default_factory=dict)  # cover index -> head-image mask of everything else (charges fingers landing on other things)


# control steps before / during / after a job's state change (held-out logs; only used to choose arms for the middle jobs)
DUR = {"cover": (80, 7, 18), "uncover": (60, 6, 40)}


def choose_arms(jobs, margin=MARGIN, dur=DUR):
    """An arm for every job (from those that reach both of its ends) with the shortest simulated episode: each arm does its jobs one
    after the other in the given order; a job's state change waits for the previous job's change; an uncover waits until the cover of its
    cup has been let go. Ties: the arm on the job's side of the table. -> (per-arm job index lists, simulated steps)."""
    best = None
    for combo in itertools.product(*[j.arms for j in jobs]):
        free, last, let_go, by = [0.0, 0.0], -math.inf, {}, {}
        for k, (j, a) in enumerate(zip(jobs, combo)):
            pre, com, post = dur[j.kind]
            start = free[a]
            if j.kind == "uncover" and j.cup in let_go:
                start = max(start, let_go[j.cup] + (0 if by[j.cup] == a else 8))
            c0 = max(start + pre, last + margin)
            last = c0 + com
            free[a] = last + post
            if j.kind == "cover":
                let_go[j.cup], by[j.cup] = free[a], a
        side = sum(int((a == 0) != (0.5 * (j.src[0] + j.dst[0]) < 0)) for j, a in zip(jobs, combo))
        key = (max(free), side)
        if best is None or key < best[0]:
            best = (key, combo)
    combo = best[1]
    return tuple(tuple(k for k, a in enumerate(combo) if a == arm) for arm in (0, 1)), best[0][0]


def grasp_tcp_z(est):
    """TCP height of the preferred top grasp of top_grasps (fingertips at 45% of the thing's height)."""
    return est.table_z + max(0.012, min(est.height - 0.025, 0.45 * est.height)) + calib.TIP


def reach_arms(arms, q_now, ends, heights):
    """Which arms reach both ends of each job with the hand straight down, closing axis along y, at its grasp and carry heights.
    ends [(src_xy, dst_xy)], heights [(TCP z, ...)] per job -> [tuple of arms]."""
    out = []
    for (src, dst), zs in zip(ends, heights):
        ok = []
        for a in (0, 1):
            good = True
            for xy in (src, dst):
                for z in zs:
                    _, s = arms.solve(a, (float(xy[0]), float(xy[1]), z), hand_rot(math.pi / 2), q_now[a], seeds=16, iters=50)
                    good &= bool(s)
            if good:
                ok.append(a)
        out.append(tuple(ok))
    return out


# ---------------------------------------------------------------------- running the jobs (two arms, inside ctx.parallel)


def new_state(n_jobs, covers):
    return {"commit": [None] * n_jobs, "abort": False, "hidden": {}, "where": {c: np.array(e.centre[:2]) for c, e in enumerate(covers)},
            "free": set(range(len(covers))), "done": 0}


def gate(ctx, st, k, margin=MARGIN):
    """Wait until every job before k has made its state change, the last one at least `margin` steps ago. -> False if the run was given up."""
    while True:
        if st["abort"]:
            return False
        if all(c is not None for c in st["commit"][:k]) and (k == 0 or ctx.t >= st["commit"][k - 1] + margin):
            return True
        yield


def clear_of_other(ctx, arm, xy, dist=0.13, max_steps=60):
    """Hold still (up to max_steps) while the other hand is within `dist` of the table point xy."""
    for _ in range(max_steps):
        if S.other_far(ctx, arm, xy, dist):
            return True
        yield
    ctx.note("other hand still near", np.round(xy, 3).tolist())
    return False


def _line(ctx, arm, p1, R, grip, v, what, eased=False, lim=0.035, until=None):
    p0, _ = ctx.arms.fk(arm, ctx.q[arm])
    p0 = p0.numpy().astype(np.float64)
    if np.linalg.norm(np.asarray(p1) - p0) < 1e-4:
        return None
    m = Line(ctx.arms, arm, ctx.q[arm], p0, p1, R, grip, v=v, lim=lim, eased=eased, cap=200, what=what)
    if not m.ok:
        qf, okf = ctx.arms.solve(arm, tuple(p1), R, ctx.q[arm], seeds=24, iters=60)
        ctx.note(what, "line not followable: joint move", bool(okf))
        m = JointMove(qf, grip, v=lim, tol=0.02, cap=120, what=what + "_joint")
    why = yield from ctx.run({arm: m}, what, until=until)
    return why


def _slipped(ctx, arm):
    return lambda: "dropped" if float(ctx.grip[arm]) < S.SLIP_READ else None


def _things(plan, st, cup):
    """What stands on the table now, except cover `cup`: the covered things and the other covers where the policy left them."""
    out = [(np.array(e.centre[:2]), radius(e), e.height) for e in plan.things]
    out += [(st["where"][c], radius(e), e.height) for c, e in enumerate(plan.covers) if c != cup]
    return out


def _let_go(ctx, held, rise=0.05):
    a, R = held.arm, held.plan.R
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(3)
    p, _ = ctx.arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from _line(ctx, a, p + np.array([0.0, 0.0, rise]), R, 1.0, 0.012, "rise")


def cover_job(ctx, arm, plan, st, k):
    """Take cover j from where it stands, carry it over the thing, wait for the turn, lower it over the thing, let go."""
    j = plan.jobs[k]
    c = j.cup
    est = plan.covers[c]
    while c not in st["free"]:  # the other hand still holds it (never in a sane plan)
        if st["abort"]:
            return False
        yield
    carry = carry_bottom(_things(plan, st, c), j.src, j.dst, radius(est))
    ref = np.array(est.centre)

    def reach(pos):
        off = pos[:2] - ref
        return [np.r_[j.dst + off, carry + pos[2] - TZ], np.r_[j.dst + off, TZ + REL + pos[2] - TZ]]

    cands = yield from ctx.call(top_grasps, est, pool="cpu")
    yield from clear_of_other(ctx, arm, j.src)
    st["free"].discard(c)
    held = yield from S.pick(ctx, est, arm=arm, only_arm=True, lift=carry - TZ, retries=2, cands=cands, other_mask=plan.other.get(c), reach=reach)
    if held is None:
        ctx.note("cover: no grasp", k)
        return False
    why = yield from _line(ctx, arm, S.tcp_for(held, j.dst, carry, ref_xy=ref), held.plan.R, 0.0, 0.010, "carry", eased=True, until=_slipped(ctx, arm))
    if why:
        ctx.note("cover: dropped while carrying", k)
        return False
    ok = yield from gate(ctx, st, k)
    if not ok:
        return False
    yield from clear_of_other(ctx, arm, j.dst)
    yield from _line(ctx, arm, S.tcp_for(held, j.dst, TZ + REL, ref_xy=ref), held.plan.R, 0.0, 0.008, "lower")
    st["commit"][k] = ctx.t
    st["hidden"][c] = j.colour  # the memory: cover c now hides a thing of this colour
    st["where"][c] = np.array(j.dst[:2])
    ctx.note("covered", k, "cover", c, "hides", j.colour, "at", np.round(j.dst, 3).tolist())
    yield from _let_go(ctx, held)
    st["free"].add(c)
    st["done"] += 1
    return True


def cover_hiding(st, colour, fallback):
    for c, col in st["hidden"].items():
        if col == colour:
            return c
    return fallback


def uncover_job(ctx, arm, plan, st, k):
    """Grasp the cover that hides the thing of the job's colour (from memory), wait for the turn, lift it off, put it back where it stood."""
    j = plan.jobs[k]
    while True:  # its cover must be down and let go (by whichever hand) before this hand goes for it
        c = cover_hiding(st, j.colour, j.cup) if j.colour is not None else j.cup
        if st["abort"]:
            return False
        if c in st["free"] and c in st["hidden"]:
            break
        yield
    est = moved(plan.covers[c], st["where"][c])
    dst = np.array(plan.covers[c].centre[:2])  # where it stood: free since this cover left it
    src = np.array(est.centre[:2])
    carry = carry_bottom(_things(plan, st, c), src, dst, radius(est))
    ref = np.array(est.centre)

    def reach(pos):
        off = pos[:2] - ref
        return [np.r_[pos[:2], carry + pos[2] - TZ], np.r_[dst + off, carry + pos[2] - TZ], np.r_[dst + off, TZ + REL + pos[2] - TZ]]

    cands = yield from ctx.call(top_grasps, est, pool="cpu")
    yield from clear_of_other(ctx, arm, src)
    st["free"].discard(c)
    held = yield from S.pick(ctx, est, arm=arm, only_arm=True, lift=0.005, retries=2, cands=cands, reach=reach)
    if held is None:
        ctx.note("uncover: no grasp", k)
        return False
    ok = yield from gate(ctx, st, k)
    if not ok:
        return False
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    why = yield from _line(ctx, arm, np.r_[p[:2], S.tcp_for(held, src, carry, ref_xy=ref)[2]], held.plan.R, 0.0, 0.010, "lift_off", until=_slipped(ctx, arm))
    st["commit"][k] = ctx.t
    st["hidden"].pop(c, None)
    ctx.note("uncovered", k, "cover", c, "showed", j.colour)
    if why:
        ctx.note("uncover: dropped", k)
        return False
    yield from _line(ctx, arm, S.tcp_for(held, dst, carry, ref_xy=ref), held.plan.R, 0.0, 0.010, "carry_back", eased=True)
    yield from _line(ctx, arm, S.tcp_for(held, dst, TZ + REL, ref_xy=ref), held.plan.R, 0.0, 0.008, "lower_back")
    st["where"][c] = dst
    yield from _let_go(ctx, held)
    st["free"].add(c)
    st["done"] += 1
    return True


def worker(ctx, arm, plan, st):
    """One arm's share of the jobs, in order; on a failure the whole run is given up (later state changes could only come out of order).
    The arm goes back to where it started when its share is done."""
    for k in plan.per_arm[arm]:
        if st["abort"]:
            break
        fn = cover_job if plan.jobs[k].kind == "cover" else uncover_job
        ok = yield from fn(ctx, arm, plan, st, k)
        if not ok:
            st["abort"] = True
            ctx.note("job failed", k, plan.jobs[k].kind, "arm", arm)
            break
    yield from S.go_home(ctx, arms=(arm,))
