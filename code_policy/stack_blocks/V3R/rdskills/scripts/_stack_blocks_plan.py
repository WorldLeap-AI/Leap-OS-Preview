"""Helpers for scripts/stack_blocks.py ('Stack the three blocks with different textures.').

- choose_set: which of the things the head camera sees are the set of blocks the instruction names (block-like, alike in size as the
  members of one set are, different from each other in look as the instruction says).
- plan: where the stack stands and which hand brings which block. Every option (a block stays where it is as the base, or one block is
  first carried to a free spot in the middle of the table) x every hand assignment is checked with batched IK for the robot model
  (grasp from above and, with the same hand rotation, hold over the stack at every height the block may be released at), and the one
  with the fewest estimated control steps (both hands working at once) is taken.
- build: the two hands run side by side (ctx.parallel); only one hand at a time is at the stack (station lock "stack"); a hand that
  picks near the stack takes the lock first; every block is measured with a low and a top wrist look before it is grasped.
- look_loose / fix_loose: the script's own check and repair for skills.work_until_done: look again from the head camera; the blocks
  of the set that are not on the stack are carried onto it (a place a block has been taken from GIVE_UP times in repairs is left alone).
Nothing here knows a task or a layout: positions, sizes and the stacking spot come from the images; reach comes from the robot model."""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from .. import calib, grasp as G, objects as O, skills as S
from ..hull import View
from ..kin import hand_rot
from ..motion import Grip, JointMove, Line, safe_joint_move

TZ = calib.TABLE_Z
TIP = calib.TIP
TILTS = tuple(math.radians(v) for v in (0.0, 15.0, -15.0, 30.0, -30.0))
REL = 0.004  # let a block go this far above where it will rest
# control steps of the library skills as measured on held-out runs (inspect low + top, pick, transport, retreat, go home, observe)
T_LOOK, T_PICK, T_PLACE, T_BACK, T_HOME, T_OBS = 36, 40, 62, 18, 25, 17
# a hand that grasps this close to the stack takes the stack lock first (the other hand may be placing there); a hand enters the stack
# only when the other hand is parked or this far from it (the hands' cross beams are 17.4 cm wide: two hands 20 cm apart do not touch)
NEAR, CLEAR = 0.23, 0.20
GIVE_UP = 2  # [src:hand-set] repairs that may take a block from the same place (V1R made one repair)
LOOK_THR = 0.25  # [src:model] SAM 3 detection threshold of look_set (V1R's value)
NOT_SET_R = 0.06  # [src:hand-set] a detection this close to a place the first look saw a non-member at is that thing (stack_bowls V2R's 6 cm)


def grasp_z(h):
    """TCP height above the table for a grasp from above of a block `h` tall (as grasp_search picks it: fingertips ~2 mm above the
    table, or the 22 mm pad zone just under the top for taller ones)."""
    return TIP + max(0.002, h - 0.026)


def rotations(yaw):
    """Hand rotations for a grasp from above across either pair of faces (both hand flips, straight down or leaning)."""
    return [hand_rot(yaw + k * math.pi / 2 + flip, tilt) for k in (0, 1) for flip in (0.0, math.pi) for tilt in TILTS]


# ------------------------------------------------------------------------------------------------ which things are the set


def choose_set(items, n):
    """items: [dict(score, short, long, h, lab (3,) or None)] (head-camera detections with their coarse shapes); -> indices of the n
    that are most likely the set: high detector score, alike in size (members of one set of blocks; coarse sizes are noisy, ~4-6 mm,
    so this only separates clearly different things such as a toy twice as big), and pairwise different in look (the instruction says
    the blocks have different textures). Fewer than n items: all of them."""
    k = len(items)
    if k <= n:
        return list(range(k))
    best, best_v = None, -1e9
    for combo in itertools.combinations(range(min(k, 9)), n):
        dims = np.array([[items[i]["short"], items[i]["long"], items[i]["h"]] for i in combo])
        spread = float(((dims.max(0) - dims.min(0)) / np.maximum(dims.mean(0), 1e-3)).sum())
        same = 0.0
        for i, j in itertools.combinations(combo, 2):
            a, b = items[i].get("lab"), items[j].get("lab")
            if a is not None and b is not None:
                d = math.sqrt(((a[0] - b[0]) / 3.0) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
                same += max(0.0, 1.0 - d / 8.0)  # nearly the same colour and brightness
        v = sum(items[i]["score"] for i in combo) - 0.6 * spread - 0.5 * same
        if v > best_v:
            best, best_v = list(combo), v
    return best


# ------------------------------------------------------------------------------------------------ reach and the plan


def site_candidates(items, others, obst_pts=None, step=0.02, n=6):
    """Free spots for the stack in the band of the table both hands reach (robot geometry: arm bases at x = -0.3 / +0.3, y = -0.45;
    the shared top-down reach is |x| <~ 0.1 for y in -0.28..-0.05). A spot must be clear of the set's blocks (centre distance > both
    radii + 3 cm) and of every other thing's coarse points (> the block's radius + 2 cm; the points, not a radius around a centre:
    head-camera footprints of clutter are smeared and much bigger than the things). others: [dict(xy, r)] used only without points.
    -> [xy] nearest the middle first."""
    rb = max(it["r"] for it in items)  # [src:measured] the largest block's radius (coarse shape); no lower bound
    P = None if obst_pts is None or len(obst_pts) == 0 else np.asarray(obst_pts)[:, :2]
    out = []
    for y in np.arange(-0.28, -0.039, step):
        for x in np.arange(-0.12, 0.1201, step):
            p = np.array([x, y])
            if any(np.linalg.norm(p - np.asarray(it["xy"][:2])) <= it["r"] + rb + 0.03 for it in items):
                continue
            if P is not None:
                if len(P) and float(np.min(np.linalg.norm(P - p, axis=1))) <= rb + 0.02:
                    continue
            elif any(np.linalg.norm(p - np.asarray(o["xy"][:2])) <= o["r"] + rb + 0.03 for o in others):
                continue
            out.append(p)
    out.sort(key=lambda p: abs(p[0]) + 0.5 * abs(p[1] + 0.16))
    # spread the few candidates kept: not six neighbours of one spot
    keep = []
    for p in out:
        if all(np.linalg.norm(p - k) > 0.035 for k in keep):
            keep.append(p)
        if len(keep) >= n:
            break
    return keep


def reach_table(arms, q_now, items, spots):
    """Batched IK. items: [dict(xy, h, yaw)]; spots: [dict(xy, rests (heights above the table a block's bottom may be released at),
    carry (bottom height while carrying))]. -> ok[arm][i][s][rest_index] (the last index is the carry height): arm can grasp item i from
    above and, with the same hand rotation and on the same IK branch, hold it there over spot s."""
    out = {}
    for a in (0, 1):
        tab = [[[False] * (len(sp["rests"]) + 1) for sp in spots] for _ in items]
        for i, it in enumerate(items):
            Rs = rotations(it["yaw"])
            gz = grasp_z(it["h"])
            p = np.array([it["xy"][0], it["xy"][1], TZ + gz])
            sol = arms.solve_many(a, [(p, R) for R in Rs], q_now[a])
            good = [(R, q) for R, (q, ok) in zip(Rs, sol) if ok]
            if not good:
                continue
            poses, idx = [], []
            for s, sp in enumerate(spots):
                if sp.get("self") == i:
                    continue
                zs = [TZ + r + REL + gz for r in sp["rests"]] + [TZ + sp["carry"] + gz]
                for r_i, (R, q) in enumerate(good):
                    for li, z in enumerate(zs):
                        poses.append((np.array([sp["xy"][0], sp["xy"][1], z]), R))
                        idx.append((s, r_i, li))
            if not poses:
                continue
            sol2 = arms.solve_many(a, poses, good[0][1])
            okd = {}
            for (s, r_i, li), (q2, ok2) in zip(idx, sol2):
                okd[(s, r_i, li)] = bool(ok2) and float((q2 - good[r_i][1]).abs().max()) <= 2.0
            for s, sp in enumerate(spots):
                for li in range(len(sp["rests"]) + 1):
                    # a level counts when one rotation works there and at the carry height (the hand keeps its rotation all the way)
                    tab[i][s][li] = any(okd.get((s, r_i, li), False) and okd.get((s, r_i, len(sp["rests"])), False) for r_i in range(len(good)))
        out[a] = tab
    return out


def can_grasp(arms, q_now, items):
    """-> ok[arm][i]: item i can be grasped from above by the arm (any rotation)."""
    out = {}
    for a in (0, 1):
        poses, idx = [], []
        for i, it in enumerate(items):
            for R in rotations(it["yaw"]):
                poses.append((np.array([it["xy"][0], it["xy"][1], TZ + grasp_z(it["h"])]), R))
                idx.append(i)
        sol = arms.solve_many(a, poses, q_now[a]) if poses else []
        ok = [False] * len(items)
        for i, (_, o) in zip(idx, sol):
            ok[i] |= bool(o)
        out[a] = ok
    return out


def makespan(jobs, place=None, near=None):
    """Estimated control steps until both hands are home: a step-by-step simulation of the two hands with the stack lock taken first
    come, first served. jobs: {arm: [(kind, i)]}, kind 'look' (measure the base where it stands), 'base' (carry the base to the spot),
    'move' (bring a block onto the stack). near[i]: block i lies within NEAR of the stack (measuring and grasping it needs the lock).
    A hand places only after the base is known / placed."""
    tp = (lambda i: T_PLACE) if place is None else place  # steps to carry block i to the stack, put it down and let go
    nr = (lambda i: False) if near is None else (lambda i: bool(near[i]))
    ph = {0: [], 1: []}  # (needs the lock, steps, needs the base, sets the base)
    for a in (0, 1):
        for kind, i in jobs[a]:
            if kind == "look":
                ph[a].append((True, T_LOOK, False, True))
            elif kind == "base":
                ph[a] += [(True, T_LOOK + T_PICK + tp(i) + T_BACK, False, True)] if nr(i) else [(False, T_LOOK + T_PICK, False, False), (True, tp(i) + T_BACK, False, True)]
            elif nr(i):  # near the stack: measure and grasp it under the lock, wait outside, then place
                ph[a] += [(True, T_LOOK + T_PICK, False, False), (False, 10, False, False), (True, tp(i) + T_BACK, True, False)]
            else:
                ph[a] += [(False, T_LOOK + T_PICK, False, False), (True, tp(i) + T_BACK, True, False)]
        if ph[a]:
            ph[a].append((False, T_HOME, False, False))
    t, ready, owner, want = T_OBS, False, None, {}
    k = {0: 0, 1: 0}
    left = {a: (ph[a][0][1] if ph[a] else 0) for a in (0, 1)}
    while t < 3000 and any(k[a] < len(ph[a]) for a in (0, 1)):
        for a in sorted((0, 1), key=lambda x: want.get(x, 1e9)):
            if k[a] >= len(ph[a]):
                continue
            lock, _, need, sets = ph[a][k[a]]
            if lock and owner != a:
                want.setdefault(a, t)
                first = want.get(1 - a, 1e9) >= want[a]
                if owner is None and first and (ready or not need):
                    owner = a
                    want.pop(a)
                else:
                    continue
            left[a] -= 1
            if left[a] <= 0:
                ready = ready or sets
                if lock:
                    owner = None
                k[a] += 1
                if k[a] < len(ph[a]):
                    left[a] = ph[a][k[a]][1]
        t += 1
    return float(t)


def sides_ok(items, spot, jobs, slack=0.03):
    """When both hands fetch blocks at the same time, the left hand fetches only what lies left of the stack and the right hand what
    lies right of it, so that the hands never cross (they meet only at the stack, under its lock). One hand alone may go anywhere."""
    fetch = {a: [i for k, i in jobs[a] if k in ("move", "base")] for a in (0, 1)}
    if not fetch[0] or not fetch[1]:
        return True
    return all(items[i]["xy"][0] <= spot[0] + slack for i in fetch[0]) and all(items[i]["xy"][0] >= spot[0] - slack for i in fetch[1])


def plan(arms, q_now, items, others, obst_pts=None):
    """items: the set's blocks [dict(xy, h, yaw, r)]; others: everything else seen [dict(xy, r)].
    -> dict(kind 'inplace' | 'site', base i, xy (stack spot), jobs {arm: [(kind, i)]}, steps, skipped [i]) or None.
    Options: each block as the base where it stands; each free middle spot with each block carried there by each hand; for each, every
    assignment of the other blocks to hands that reach them and the stack. If no option takes them all, the best with one block fewer."""
    n = len(items)
    if n == 0:
        return None
    hmax = max(it["h"] for it in items)
    spots = []
    for b, it in enumerate(items):  # the base stays where it stands
        spots.append(dict(xy=np.asarray(it["xy"][:2], dtype=np.float64), rests=[it["h"], it["h"] + hmax], carry=it["h"] + hmax + 0.04, self=b, kind="inplace", base=b))
    for p in site_candidates(items, others, obst_pts):  # a free spot in the middle (level 0: the base itself)
        spots.append(dict(xy=p, rests=[0.0, hmax, 2 * hmax], carry=2 * hmax + 0.04, kind="site"))
    ok = reach_table(arms, q_now, items, spots)
    grab = can_grasp(arms, q_now, items)
    options = []
    for want in range(n, 1, -1):
        for s, sp in enumerate(spots):
            if sp["kind"] == "inplace":
                b = sp["base"]
                rest = [i for i in range(n) if i != b]
                lv = [0, 1]
                movers = [None]
            else:
                rest = list(range(n))
                lv = [1, 2]
                movers = [(m, b) for b in range(n) for m in (0, 1) if ok[m][b][s][0]]
            for mv in movers:
                pool = [i for i in rest if mv is None or i != mv[1]]
                for keep in itertools.combinations(pool, want - 1):
                    for assign in itertools.product((0, 1), repeat=len(keep)):
                        if not all(all(ok[a][i][s][l] for l in lv) for a, i in zip(assign, keep)):
                            continue
                        # the base standing in place is measured by the hand on its side (or either, near the middle)
                        lookers = [la for la in (0, 1) if grab[la][sp["base"]] and (abs(sp["xy"][0]) < 0.1 or (sp["xy"][0] < 0) == (la == 0))] if mv is None else [None]
                        for la in lookers:
                            jobs = {0: [], 1: []}
                            if mv is None:
                                jobs[la].append(("look", sp["base"]))
                            else:
                                jobs[mv[0]].append(("base", mv[1]))
                            order = sorted(zip(assign, keep), key=lambda ai: np.linalg.norm(np.asarray(items[ai[1]]["xy"][:2]) - sp["xy"]))
                            for a, i in order:
                                jobs[a].append(("move", i))
                            if not sides_ok(items, sp["xy"], jobs):
                                continue
                            # placing: ~40 steps + the carry at ~1.2 cm per step (transport's eased line)
                            dist = [float(np.linalg.norm(np.asarray(items[i]["xy"][:2]) - sp["xy"])) for i in range(n)]
                            steps = makespan(jobs, lambda i: 40.0 + dist[i] / 0.012, [d < NEAR for d in dist])
                            steps += 8 if mv is not None else 0  # a carried base can land a little off: a small charge
                            steps += 100.0 * max(0.0, abs(sp["xy"][0]) - 0.25)  # a stack out at the table's side is at the edge of reach
                            # placing far across the middle is at the edge of a hand's reach (leaning hand, less precise): charged
                            steps += sum(200.0 * max(0.0, (sp["xy"][0] if a == 0 else -sp["xy"][0]) - 0.05) for a in (0, 1) for k, _ in jobs[a] if k in ("move", "base"))
                            base = sp["base"] if mv is None else mv[1]
                            skipped = [i for i in range(n) if i != base and i not in keep]
                            options.append((steps, dict(kind=sp["kind"], base=base, xy=sp["xy"], jobs=jobs, steps=steps, skipped=skipped)))
        if options:
            break
    if not options:
        return None
    return min(options, key=lambda o: o[0])[1]


# ------------------------------------------------------------------------------------------------ doing it


class Stack:
    """What the script knows about the stack: spot xy, top height above the table, members (estimates), whether the base is known."""

    def __init__(self, xy=None):
        self.xy = None if xy is None else np.asarray(xy, dtype=np.float64)
        self.top = 0.0
        self.n = 0
        self.ready = False
        self.members = []
        self.placed = []  # item indices on the stack, base first
        self.base_h = 0.0
        self.want = {0: None, 1: None}  # since when each hand has been waiting for the stack lock
        self.long_max = None  # the set's longest coarse side (for the stack's clearance column before a member is measured)
        self.tries = []  # [(xy, n)]: places repairs took a loose block from, and how often

    def set_base(self, xy, h, est=None):
        self.xy, self.top, self.n, self.ready = np.asarray(xy, dtype=np.float64), float(h), 1, True
        self.members, self.base_h = [est], float(h)

    def add(self, est):
        self.top += float(est.height)
        self.n += 1
        self.members.append(est)


def corridor(ctx, a_xy, b_xy, mask, width=0.05, ends=0.035):
    """Highest coarse obstacle point (above the table) within `width` of the straight way from a_xy to b_xy, leaving out the two ends
    (the block itself, the stack) and the object of `mask`."""
    pts, _ = S.obstacles_except(ctx, mask)
    if len(pts) == 0:
        return 0.0
    a, b = np.asarray(a_xy[:2], dtype=np.float64), np.asarray(b_xy[:2], dtype=np.float64)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-3:
        return 0.0
    u = d / L
    rel = pts[:, :2] - a
    along = rel @ u
    across = np.abs(rel @ np.array([-u[1], u[0]]))
    sel = (along > ends) & (along < L - ends) & (across < width)
    return float((pts[sel, 2] - TZ).max()) if sel.any() else 0.0


def stack_points(st, r=None, res=0.01):
    """Arm-clearance points for the stack (it was not there at the first look): a column of radius r, by default half the longest
    measured side of its members (else of the set's coarse shapes) + 2 mm."""
    if r is None:
        sides = [float(e.size[0]) for e in st.members if e is not None and e.ok] or ([st.long_max] if st.long_max else [])
        r = 0.5 * max(sides) + 0.002 if sides else None  # [src:measured] half the longest measured side; [src:hand-set] + 2 mm
    if st.xy is None or st.top <= 0 or r is None:
        return np.zeros((0, 3))
    g = np.arange(-r, r + 1e-6, res)
    zs = np.arange(0.0, st.top + 1e-6, res)
    return np.array([[st.xy[0] + x, st.xy[1] + y, TZ + z] for x in g for y in g for z in zs])


def _put_back(ctx, arm):
    """Lower what the hand holds back to where it was lifted from, let go and rise (after a grasp that took too much)."""
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p - np.array([0.0, 0.0, 0.045]), R, 0.0, 0.010, cap=20, what="put_back")}, "put_back")
    yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.05]), R, 1.0, 0.012, cap=15, what="up")}, "up")


def face_grasps(est):
    """Grasps for a block from the perceived shape (grasp.candidates), kept to those that suit stacking: from above (it must stay level),
    closing across a pair of faces (material between the fingers <= 1.15 x the block's narrow side: a grasp across a corner turns
    the block in the fingers and lets it slip; held-out random s104 layout 0), the hand leaning at most 30 deg (more lets the block
    pivot in the fingers). Falls back to all grasps from above, then all."""
    cands = G.candidates(est)
    top = [g for g in cands if not g.side] or cands
    short = float(est.size[1])  # [src:measured] the block's narrow side; not measured: no face filter (no default size)
    face = ([g for g in top if g.cw <= 1.15 * short + 0.003] or top) if short > 0 else top
    for g in face:
        g.tilts = TILTS
    return face


def grasp_block(ctx, st, arm, est, prompts, found, hmax, only_arm, release_xy, is_base=False):
    """Grasp a measured block so that it can then be carried over release_xy at any height it may need (pick's reach check), with a
    check that the fingers stopped at the block's own width (the reading is the finger gap: robot calibration); wider = something
    else came between them too: put it back and take another grasp. -> skills.Held or None."""
    obst, other = S.obstacles_except(ctx, found.mask)
    sp = stack_points(st)
    if len(sp):
        obst = np.concatenate([obst, sp]) if len(obst) else sp
    if is_base:  # the base goes to a spot on the table
        rests = [0.0]
    else:  # on the stack as it is now, or one block higher (the other hand may get there first)
        top_now = st.top if st.ready else hmax
        rests = [top_now, top_now + hmax]
    ref = np.array(est.centre)

    def reach(pos):
        h0 = pos[2] - TZ  # TCP above the block's bottom when it stands on the table
        cz = max(rests) + 0.04
        return [np.r_[release_xy + (pos[:2] - ref), TZ + cz + h0]] + [np.r_[release_xy + (pos[:2] - ref), TZ + r + REL + h0] for r in rests]

    cands = yield from ctx.call(face_grasps, est, pool="cpu")
    for attempt in range(2):
        held = yield from S.pick(ctx, est, arm=arm, only_arm=only_arm, lift=0.05, retries=2, cands=cands, other_mask=other, obstacles=obst, reach=reach,
                                 relook=prompts, relook_on=("slipped", "missed"), regrasp=face_grasps)
        if held is None and ctx.log and ctx.log[-1][1:2] == ("pick: no reachable grasp",):
            cands = yield from ctx.call(G.candidates, est, pool="cpu")
            ctx.note("no face grasp with the hand leaning <= 30 deg: any grasp")
            held = yield from S.pick(ctx, est, arm=arm, only_arm=only_arm, lift=0.05, retries=2, cands=cands, other_mask=other, obstacles=obst, reach=reach,
                                     relook=prompts, relook_on=("slipped", "missed"))
        if held is None:
            return None
        gap = calib.gap_of_reading(held.reading)
        ctx.note("held gap", round(gap, 4), "width", round(held.plan.g.cw, 4))
        if gap <= held.plan.g.cw + 0.014 or attempt == 1:
            return held
        ctx.note("grasp took more than the block: put back, another grasp")
        yield from _put_back(ctx, held.arm)
        used = [(held.plan.g.pos, held.plan.g.ang)]
        cands = [g for g in cands if not G.similar(g, used)]
        if not cands:
            return None
    return None


def sight_clear(cam_pos, target, obst, near_target=0.03, rad=0.015):
    """No obstacle point within `rad` of the line of sight from cam_pos to target (leaving out the last `near_target` before it)."""
    if obst is None or len(obst) == 0:
        return True
    d = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    L = float(np.linalg.norm(d))
    u = d / max(L, 1e-9)
    rel = obst - cam_pos
    t = rel @ u
    sel = (t > 0.0) & (t < L - near_target)
    if not sel.any():
        return True
    return not bool((np.linalg.norm(rel[sel] - np.outer(t[sel], u), axis=1) < rad).any())


def plan_low_looks(rig, arm, target, q, obst, d_low, n=2):
    """Low oblique viewpoints (as rig.plan_look: elevation x azimuth x distance) whose line of sight to the target is clear of the other
    things on the table (their coarse shapes): in clutter the first viewpoint the arm can reach often looks straight into another
    object. -> up to n plans."""
    side = -1.0 if arm == 0 else 1.0
    out = []
    for e in (30.0, 40.0, 22.0, 50.0):
        for az in (0.0, 30.0, -30.0, 60.0, 90.0, -60.0):
            for d in (d_low, d_low - 0.04, d_low + 0.06):
                ar = math.radians(az) * side
                horiz = np.array([math.sin(ar), -math.cos(ar), 0.0])
                pos = target + d * (math.cos(math.radians(e)) * horiz + np.array([0.0, 0.0, math.sin(math.radians(e))]))
                if pos[2] < TZ + 0.08 or not sight_clear(pos, target, obst):
                    continue
                plan = rig.plan_look(arm, target, q, dists=(d,), elevs_deg=(e,), azims_deg=(az,), obstacles=obst)
                if plan is not None:
                    out.append(plan)
                    if len(out) >= n:
                        return out
                    break  # next azimuth
    return out


def inspect_clear(ctx, found, prompts, arm, only_arm, res=0.0025, guess_height=0.05, v=0.13):
    """skills.inspect with looks ('low', 'top') for one arm, except that the low look is taken from a viewpoint whose line of sight is
    clear of the other things on the table, and a second clear low viewpoint is tried if the block is not found in the first.
    (Requested for the library: requests/stack_blocks.md R4.) -> Estimate or None."""
    head = ctx.head
    coarse, h_mono = S.coarse_of(ctx, found.mask)
    if not coarse.ok:
        return None
    obst, _ = S.obstacles_except(ctx, found.mask)
    P = head.mask_points_on_plane(found.mask, TZ + (0.5 * h_mono if h_mono else 0.03))
    c = np.nanmedian(P, 0)
    h_plan = min(0.24, 1.3 * h_mono + 0.02) if h_mono else 0.06
    target = np.array([c[0], c[1], TZ + min(0.11, 0.5 * h_plan)])
    d_low = max(0.26, 0.9 * h_plan + 0.14)
    up_top = max(0.0, h_plan - 2.0 * (target[2] - TZ)) + 0.5 * h_plan
    a = arm
    views, est, info = [View(head, found.mask, None, dilate=1, name="head")], None, {"looks": []}
    lows = yield from ctx.call(plan_low_looks, ctx.rig, a, target, ctx.q[a].clone(), obst, d_low, pool="cpu")
    top = yield from ctx.call(ctx.rig.plan_top_look, a, target, ctx.q[a].clone(), heights=tuple(up_top + dh for dh in (0.16, 0.2, 0.24, 0.13)), obstacles=obst, pool="cpu")
    seq = [("low", p) for p in lows[:1]] + ([("top", top)] if top is not None else []) + [("low", p) for p in lows[1:]]
    got_low = False
    for kind, plan in seq:
        if kind == "low" and got_low:
            continue
        ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], plan["q"], 1.0, via=ctx.shell.q_wide[a], v=v, tol=0.015, cap=45, what=f"look_{kind}", obstacles=obst)}
        o = 1 - a
        if not only_arm and float((ctx.q[o] - ctx.shell.q_wide[o]).abs().max()) > 0.05:
            ms[o] = JointMove(ctx.shell.q_wide[o], float(ctx.tg[o]), v=v, tol=0.03, cap=60, what="park")
        yield from ctx.run(ms, f"look_{kind}")
        yield from ctx.steps(2)
        rgb = ctx.rgb(S.WR[a]).copy()
        cam = ctx.wrist_cam(a)
        region_pts = est.points if est is not None and est.ok else coarse.points
        view, vinfo = yield from ctx.call(S._wrist_job, cam, rgb, list(prompts), region_pts, S.wrist_self_mask(ctx, a), kind)
        vinfo.update(kind=kind, arm=a, elev=plan["elev"], azim=plan["azim"], dist=plan["dist"])
        info["looks"].append(vinfo)
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": view, "kind": kind, "arm": a})
        if view is None:
            continue
        got_low |= kind == "low"
        views.append(view)
        est = yield from ctx.call(S._hull_job, list(views), res, (1.25 * h_mono + 0.01) if h_mono else guess_height)
    if est is None or not est.ok:
        est = O.from_head(head, found.mask, height=h_mono if h_mono else guess_height)
        est.source = "head+mono" if h_mono else "head+prior"
    est.views = list(views)
    info.update(source=est.source, n_views=len(views), height=round(est.height, 4), seen=round(est.height_seen, 2), h_mono=None if h_mono is None else round(h_mono, 4),
                n_low_plans=len(lows), rect=[round(est.centre[0], 4), round(est.centre[1], 4), round(est.size[0], 4), round(est.size[1], 4), round(math.degrees(est.yaw), 1)])
    est.info.update(info)
    ctx.note("inspect", info)
    if ctx.shell.hook:
        ctx.shell.hook("estimate", ctx, {"est": est, "found": found})
    return est


def measure(ctx, arm, found, prompts, only_arm, coarse=None):
    """A low and a top wrist look at one block (precise centre, size, height). -> Estimate (the coarse one if the looks failed)."""
    est = yield from inspect_clear(ctx, found, prompts, arm, only_arm)
    if est is None or not est.ok:
        ctx.note("measure failed; coarse estimate")
        est = coarse
    return est


def clear_of_other(ctx, arm, xy, d=0.20):
    """The other hand is parked (observation pose or home) or at least d (horizontal) from the table point xy."""
    o = 1 - arm
    if float((ctx.q[o] - ctx.shell.q_wide[o]).abs().max()) < 0.05 or float((ctx.q[o] - ctx.q_start[o]).abs().max()) < 0.05:
        return True
    return S.other_far(ctx, arm, xy, d)


def claim_fair(ctx, st, arm, max_steps=500):
    """Take the stack lock, first come first served: a hand that has been waiting longer goes first (a hand that has just let it go
    cannot take it straight back while the other one waits). -> whether it got it."""
    if ctx.ws.held.get("stack") == arm:
        return True
    st.want[arm] = ctx.t
    got = False
    for _ in range(max_steps):
        o = st.want.get(1 - arm)
        if (o is None or o > st.want[arm] or (o == st.want[arm] and arm == 0)) and ctx.ws.claim(arm, "stack"):
            got = True
            break
        yield
    got = got or ctx.ws.claim(arm, "stack")
    st.want[arm] = None
    return got


def let_stack_go(ctx, st, arm, more):
    """After a hand's turn at the stack: let the lock go at once (the other hand's entry check still waits until this hand has moved
    away); then, if the other hand is waiting, back off so that it can come in; with nothing left to do, wait at the observation pose
    (out of the head camera's view: the reset comes after the script's own check, skills.work_until_done)."""
    ctx.ws.release(arm, "stack")
    if not more:
        yield from S.retreat(ctx, arm)
    elif st.want.get(1 - arm) is not None:
        yield from S.retreat(ctx, arm)


def wait_spots(arms, arm, q, p, R, target, n=16):
    """Places just outside the stack's zone (NEAR + 3 cm from it, 2 cm higher than p) that the arm reaches with hand rotation R:
    [(xy, q)] nearest to where the hand is first."""
    out = []
    poses = []
    for k in range(n):
        th = 2 * math.pi * k / n
        xy = np.asarray(target[:2], dtype=np.float64) + (NEAR + 0.03) * np.array([math.cos(th), math.sin(th)])
        poses.append((np.array([xy[0], xy[1], p[2] + 0.02]), R))
    sol = arms.solve_many(arm, poses, q)
    for (pos, _), (qs, ok) in zip(poses, sol):
        if ok and float((qs - q).abs().max()) < 1.6 and bool(arms.clear(arm, qs[None])[0]):
            out.append((pos, qs))
    out.sort(key=lambda o: float(np.linalg.norm(o[0][:2] - p[:2])))
    return out


def wait_point(ctx, st, held, target):
    """Carry what the hand holds out of the stack's zone (to the nearest reachable spot NEAR + 3 cm from the stack, a little higher):
    it waits there for its turn without being in the way of the hand at the stack. -> whether it got out."""
    a = held.arm
    p, R = ctx.arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    spots = yield from ctx.call(wait_spots, ctx.arms, a, ctx.q[a].clone(), p, R, target, pool="cpu")
    if not spots:
        ctx.note("no wait point outside the stack zone")
        return False
    pos, q = spots[0]
    up = np.array([p[0], p[1], pos[2]])
    yield from ctx.run({a: Line(ctx.arms, a, ctx.q[a], p, up, R, 0.0, v=0.012, cap=10, what="up")}, "up")
    yield from ctx.run({a: JointMove(q, 0.0, v=0.05, tol=0.015, cap=60, what="to_wait")}, "to_wait")
    return True


def can_wait(ctx, arm, it, target):
    """Before grasping a block near the stack whose base is not there yet: is there a reachable place to wait with it outside the
    stack's zone (checked for a straight-down grasp of the block lifted 5 cm)?"""
    gz = grasp_z(it["h"])
    p = np.array([it["xy"][0], it["xy"][1], TZ + gz + 0.05])
    for R in rotations(it["yaw"])[:: len(TILTS)]:  # straight down, across either pair of faces, both hand flips
        q, ok = ctx.arms.solve(arm, tuple(p), R, ctx.q[arm], seeds=12, iters=40)
        if ok and wait_spots(ctx.arms, arm, q, p, R, target, n=12):
            return True
    return False


def _ik_ok(arms, a, pos, R, q):
    qs, ok = arms.solve(a, tuple(pos), R, q, seeds=12, iters=45)
    return bool(ok) and float((qs - q).abs().max()) < 2.0


def pre_carry(ctx, held, target, carry_bottom, ref):
    """transport first lifts straight up to the carry height where the block is; far out on the table (y ~ 0) that pose can be out of
    reach. Then first slide the block, at the height it is at, part of the way towards the stack, to where rising is possible."""
    a, R = held.arm, held.plan.R
    p, _ = ctx.arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    over = S.tcp_for(held, target, carry_bottom, ref)
    if over[2] <= p[2] + 1e-3:
        return
    q = ctx.q[a].clone()
    if _ik_ok(ctx.arms, a, np.array([p[0], p[1], over[2]]), R, q):
        return
    for f in (0.25, 0.4, 0.55, 0.7):
        w = p + f * np.array([over[0] - p[0], over[1] - p[1], 0.0])
        if _ik_ok(ctx.arms, a, w, R, q) and _ik_ok(ctx.arms, a, np.array([w[0], w[1], over[2]]), R, q):
            ctx.note("carry: slide first", round(f, 2))
            yield from ctx.run({a: Line(ctx.arms, a, ctx.q[a], p, w, R, 0.0, v=0.010, lim=0.035, cap=40, what="slide")}, "slide")
            return
    ctx.note("carry: no reachable way up found")


def _stall_watch(ctx, a, n=6, eps=0.0015):
    """until() for a downward motion: true once the hand has gone down less than eps over the last n steps (it rests on something)."""
    hist = []

    def f():
        p, _ = ctx.arms.fk(a, ctx.q[a])
        hist.append(float(p[2]))
        if len(hist) > n and hist[-n - 1] - hist[-1] < eps:
            return "contact"
        return None

    return f


def place_on(ctx, held, target_xy, carry_bottom, release_bottom, ref_xy, v=0.012, v_down=0.008, rise=0.05, settle=4, lim=0.035):
    """skills.transport (straight up, across, down, let go, wait, rise, open), except that lowering stops as soon as the block rests
    on something (no progress down for 6 steps) instead of pressing on until the motion's step cap; then the hand lets go there.
    -> True if every leg could be followed by the IK."""
    a, R, arms = held.arm, held.plan.R, ctx.arms
    p0, _ = arms.fk(a, ctx.q[a])
    p0 = p0.numpy().astype(np.float64)
    over = S.tcp_for(held, target_xy, carry_bottom, ref_xy)
    up = np.array([p0[0], p0[1], max(p0[2], over[2])])
    over[2] = up[2]
    rel = S.tcp_for(held, target_xy, release_bottom, ref_xy)
    ok = True
    for name, pa, pb, vv in (("carry_up", p0, up, v), ("carry", up, over, v), ("lower", over, rel, v_down)):
        if np.linalg.norm(pb - pa) < 1e-4:
            continue
        m = Line(arms, a, ctx.q[a], pa, pb, R, 0.0, v=vv, lim=lim, eased=name == "carry", cap=200, what=name)
        if not m.ok:
            qf, okf = arms.solve(a, tuple(pb), R, ctx.q[a], seeds=24, iters=60)
            ok &= bool(okf)
            m = JointMove(qf, 0.0, v=lim, tol=0.02, cap=120, what=name + "_joint")
        why = yield from ctx.run({a: m}, name, until=_stall_watch(ctx, a) if name == "lower" else None)
        if why:
            p, _ = arms.fk(a, ctx.q[a])
            ctx.note("lower: rests on something", round(float(p[2]) - float(rel[2]), 4), "m above the planned release")
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(settle)
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, rise]), R, 1.0, 0.012, cap=25, what="rise")}, "rise")
    yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
    return ok


def move_block(ctx, st, arm, it, prompts, hmax, only_arm, to_spot=None, more=False):
    """Measure one block, grasp it, bring it onto the stack (or, as the base, to the spot to_spot), let go, back off.
    A block within NEAR of the stack is measured and grasped holding the stack lock; a hand that holds a block before the base is
    there waits outside the stack's zone. -> the block's Estimate when it was placed, else None."""
    target = np.asarray(to_spot if to_spot is not None else st.xy, dtype=np.float64)
    near = float(np.linalg.norm(np.asarray(it["xy"][:2]) - target)) < NEAR
    locked = False
    if near and to_spot is None and not st.ready:
        # the base is still to come: grasp now only if the hand can then wait with the block outside the stack's zone
        ok = yield from ctx.call(can_wait, ctx, arm, it, target, pool="cpu")
        if not ok:
            ctx.note("near the stack and nowhere to wait: wait for the base first")
            yield from S.wait_until(ctx, lambda: st.ready, max_steps=400)
    if near:
        locked = yield from claim_fair(ctx, st, arm)
        yield from S.wait_until(ctx, lambda: clear_of_other(ctx, arm, target, CLEAR), max_steps=80)
    elif only_arm:  # the other hand is working: not right next to it
        yield from S.wait_until(ctx, lambda: clear_of_other(ctx, arm, it["xy"]), max_steps=60)
    est = yield from measure(ctx, arm, it["found"], prompts, only_arm, it.get("coarse"))
    if est is not None and only_arm and not near:
        yield from S.wait_until(ctx, lambda: clear_of_other(ctx, arm, est.centre), max_steps=60)
    held = None if est is None else (yield from grasp_block(ctx, st, arm, est, prompts, it["found"], hmax, only_arm, target, is_base=to_spot is not None))
    if held is None:
        ctx.note("no grasp for the block at", None if est is None else np.round(est.centre, 3).tolist())
        if locked:
            yield from let_stack_go(ctx, st, arm, True)
        else:
            yield from S.retreat(ctx, arm)
        return None
    if to_spot is None and not st.ready:
        if locked:  # do not hold the stack while its base is still to come
            out = yield from wait_point(ctx, st, held, target)
            ctx.ws.release(arm, "stack")
            locked = False
            if not out:  # cannot wait out of the way: put it back, let the base come first, then do it again
                yield from _put_back(ctx, arm)
                yield from S.wait_until(ctx, lambda: st.ready, max_steps=400)
                got = yield from move_block(ctx, st, arm, it, prompts, hmax, only_arm, None, more)
                return got
        yield from S.wait_until(ctx, lambda: st.ready, max_steps=400)
    if to_spot is None:
        target = st.xy
    if not locked:
        yield from claim_fair(ctx, st, arm)
    yield from S.wait_until(ctx, lambda: clear_of_other(ctx, arm, target, CLEAR), max_steps=80)
    top = st.top if to_spot is None else 0.0
    path_h = corridor(ctx, est.centre, target, it["found"].mask)
    carry = TZ + max(top + 0.04, path_h + 0.025, 0.05)
    rel = TZ + top + REL
    yield from pre_carry(ctx, held, target, carry, np.array(held.est.centre))
    ok = yield from place_on(ctx, held, target, carry, rel, np.array(held.est.centre))
    ctx.note("placed", "base" if to_spot is not None else st.n + 1, "at", np.round(target, 3).tolist(), "release_z", round(rel - TZ, 4), "ik_ok", ok)
    if to_spot is not None:
        st.set_base(target, est.height, est)
    else:
        st.add(est)
    st.placed.append(it.get("idx"))
    yield from let_stack_go(ctx, st, arm, more)
    return est


def worker(ctx, st, arm, jobs, items, prompts, hmax, only_arm=True):
    """One hand's share of the plan, in order; then it waits at the observation pose."""
    done = 0
    for j, (kind, i) in enumerate(jobs):
        it = items[i]
        more = j + 1 < len(jobs)
        if kind == "look":  # the base where it stands: measured holding the stack lock
            yield from claim_fair(ctx, st, arm)
            est = yield from measure(ctx, arm, it["found"], prompts, only_arm, it.get("coarse"))
            if est is None:
                est = it.get("coarse")
            st.set_base(np.array(est.centre) if est is not None else it["xy"], est.height if est is not None else it["h"], est)
            st.placed.append(i)
            ctx.note("base measured", np.round(st.xy, 4).tolist(), "h", round(st.top, 4))
            yield from let_stack_go(ctx, st, arm, more)
            continue
        if kind == "base":
            got = yield from move_block(ctx, st, arm, it, prompts, hmax, only_arm, to_spot=it["spot"], more=more)
        else:
            got = yield from move_block(ctx, st, arm, it, prompts, hmax, only_arm, more=more)
        if got is None and kind == "base":
            # the base could not be carried: it stays where it is (the others then come to it if they can)
            st.set_base(np.asarray(it["xy"][:2]), it["h"], it.get("coarse"))
            st.placed.append(i)
            ctx.note("base not moved: stack where it stands")
        done += got is not None
    if float((ctx.q[arm] - ctx.shell.q_wide[arm]).abs().max()) > 0.05:
        yield from S.retreat(ctx, arm)
    return done


def build(ctx, items, pl, prompts):
    """Run plan `pl` with both hands. -> Stack."""
    hmax = max(it["h"] for it in items)
    st = Stack()
    st.long_max = max(it["long"] for it in items)  # [src:measured] coarse shapes of the set
    if pl["kind"] == "site":
        items[pl["base"]]["spot"] = np.asarray(pl["xy"], dtype=np.float64)
        st.xy = np.asarray(pl["xy"], dtype=np.float64)
    else:
        st.xy = np.asarray(items[pl["base"]]["xy"][:2], dtype=np.float64)
    for a in (0, 1):  # both hands off the table's middle before the two shares start
        if float((ctx.q[a] - ctx.shell.q_wide[a]).abs().max()) > 0.05:
            yield from S.retreat(ctx, a)
    yield from ctx.parallel(worker(ctx, st, 0, pl["jobs"][0], items, prompts, hmax), worker(ctx, st, 1, pl["jobs"][1], items, prompts, hmax))
    return st


# ------------------------------------------------------------------------------------------------ looking at the result


def ray_to_axis(cam, mask, xy):
    """Where the ray through the mask's centre passes the vertical line at xy: (horizontal distance, height above the table there)."""
    vv, uu = np.nonzero(mask)
    if len(uu) == 0:
        return 1.0, 0.0
    P = cam.mask_points_on_plane(mask, TZ)  # rays from the camera through the mask's pixels, hit with the table plane
    c = np.asarray(cam.E[:3, 3], dtype=np.float64)
    q = np.nanmedian(P, 0)
    d = q - c
    # the point on the ray c + t d nearest the vertical line through xy (horizontal distance)
    dh = d[:2]
    t = float(np.dot(np.asarray(xy[:2]) - c[:2], dh) / max(np.dot(dh, dh), 1e-9))
    p = c + t * d
    return float(np.linalg.norm(p[:2] - np.asarray(xy[:2]))), float(p[2] - TZ)


def on_stack(cam, f, st, tol=0.025):
    """Is this detection a block on the stack (its centre ray passes the stack's axis below the stack's top)?"""
    if st.xy is None:
        return False
    dist, z = ray_to_axis(cam, f.mask, st.xy)
    return dist < tol and -0.01 < z < st.top + 0.015


# ------------------------------------------------------------------------------------------------ the first look and the end check


def look_set(ctx, prompts, n):
    """Head camera (hands already out of its view): the things the prompts name, their coarse shapes (head cone + monocular height,
    no motion), those a hand can grasp, and of those the n that are the set. -> (items [dict], others [dict(xy, r)])."""
    found = yield from S.see(ctx, prompts, threshold=LOOK_THR)
    scene = yield from S.scene(ctx)
    found = found[:10]
    ests = []
    if found:
        ests = yield from S.estimate_all(ctx, found)
    rgb = ctx.rgb("cam_head").copy()
    items = []
    for f, e in zip(found, ests):
        if e is None or not e.ok or e.height < 0.008:
            continue
        if e.size[1] > calib.OPEN_GAP - 0.012:  # wider than the open hand on its narrow side: not something to grasp and stack
            continue
        lab = S.lab_of(rgb, f.mask)
        items.append(dict(found=f, coarse=e, xy=np.array(e.centre, dtype=np.float64), h=float(e.height), yaw=float(e.yaw), r=0.5 * float(np.hypot(*e.size)),
                          short=float(e.size[1]), long=float(e.size[0]), score=float(f.score), lab=None if lab is None else np.asarray(lab, dtype=np.float64)))
    if items:
        grab = yield from ctx.call(can_grasp, ctx.arms, ctx.q.clone(), items, pool="cpu")
        items = [it for k, it in enumerate(items) if grab[0][k] or grab[1][k]]
    chosen = choose_set(items, n)
    group = [items[k] for k in chosen]
    if "stb_not_set" not in ctx.mem:  # the first look: what it saw besides the set is remembered by place (never one of the set later)
        ctx.mem["stb_not_set"] = [np.asarray(it["xy"][:2], dtype=np.float64) for k, it in enumerate(items) if k not in chosen]
    for k, it in enumerate(group):
        it["idx"] = k
    others = []
    for s_ in scene:
        if s_.coarse is None or not s_.coarse.ok:
            continue
        if any((s_.mask & it["found"].mask).sum() > 0.3 * min(s_.mask.sum(), it["found"].mask.sum()) for it in group):
            continue
        others.append(dict(xy=np.array(s_.coarse.centre, dtype=np.float64), r=0.5 * float(np.hypot(*s_.coarse.size)), h=float(s_.coarse.height)))
    union = np.zeros(calib.IMAGE_SHAPE, bool)
    for it in group:
        union |= it["found"].mask
    obst_pts, _ = S.obstacles_except(ctx, union if group else None, max_pts=4000)
    ctx.mem["obst_pts"] = obst_pts
    ctx.note("set", [dict(xy=np.round(it["xy"], 3).tolist(), h=round(it["h"], 3), size=[round(it["long"], 3), round(it["short"], 3)], score=round(it["score"], 2),
                          prompt=it["found"].prompt) for it in group], "of", len(items), "others", len(others), "obstacle points", len(obst_pts))
    return group, others


def _lab_d(a, b):
    if a is None or b is None:
        return 99.0
    return float(math.sqrt(((a[0] - b[0]) / 3.0) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))


def look_loose(ctx, st, group, prompts, n):
    """The check: look again with the head camera (from where the hands are when it sees the stack and the set's first places, else
    from the observation pose): blocks of the set (matched by colour to what was seen first) that are not on the stack. A place repairs
    have already taken a block from GIVE_UP times is left alone. A detection whose mask covers the stack's axis in the head image is
    the stack; one at a place where the first look saw something it did not take into the set is that thing (stack_bowls V2R's
    'bind'; development seed 160 random: clutter of a block's colour called 'fell off'). A detection counts as a block of the set only if SAM 3 scores it at
    least halfway between the set's lowest first-look score and look_set's detection threshold (recognition by the model's score, as
    stack_bowls V2R's 'bind'): from the observation pose the table's far corners give weak detections of a block's colour (development
    seed 160: scores 0.27-0.49 at x = +-0.57, called 'fell off' on complete stacks). A detection whose coarse footprint centre lies
    inside the stack's footprint (closer to its axis than half the narrowest measured side of its members) is the stack: a block
    lying on the table cannot be where the base stands (from the head camera, ~65 deg down, SAM 3 sometimes masks only the visible
    front face of a lower block; that mask's centre ray meets the axis below the table, so on_stack and the axis test miss it, and
    it was called 'fell off' on complete stacks: official V2R, 7 of 150 episodes; held-out seed 161 standard layout 9). -> (loose,
    fell, others)."""
    pts = [np.r_[np.asarray(it["xy"][:2], dtype=np.float64), TZ + 0.5 * it["h"]] for it in group]
    if st.xy is not None:
        pts.append(np.r_[st.xy, TZ + max(st.top, 0.0)])
    if not pts or not S.head_sees(ctx, pts)[0]:
        yield from S.observe_pose(ctx)
    again, others = yield from look_set(ctx, prompts, n + 2)
    not_set = ctx.mem.get("stb_not_set", [])
    axis = _axis_px(ctx.head, st)
    s_min = min((float(it["score"]) for it in group), default=LOOK_THR)
    s_need = 0.5 * (s_min + LOOK_THR)  # [src:model] halfway between the set's first-look score and the detection threshold
    r_in = _footprint_r(st)
    loose, fell = [], []
    for it in again:
        if on_stack(ctx.head, it["found"], st):
            continue
        m = it["found"].mask
        if any(m[v, u] for u, v in axis):  # its mask covers the stack's axis in the head image: it is (part of) the stack
            continue
        if r_in is not None and float(np.linalg.norm(np.asarray(it["xy"][:2], dtype=np.float64) - st.xy)) < r_in:
            ctx.note("check: inside the stack's footprint: part of the stack", np.round(it["xy"], 3).tolist(), "r", round(r_in, 4))
            continue
        if any(np.linalg.norm(np.asarray(it["xy"][:2]) - p) < NOT_SET_R for p in not_set):
            ctx.note("check: seen at the first look and not one of the set", np.round(it["xy"], 3).tolist())
            continue
        if float(it["score"]) < s_need:
            ctx.note("check: too weak a detection to be one of the set", round(float(it["score"]), 2), "need", round(s_need, 2), np.round(it["xy"], 3).tolist())
            continue
        k = min(range(len(group)), key=lambda j: _lab_d(it["lab"], group[j].get("lab"))) if group else None
        if k is None or _lab_d(it["lab"], group[k].get("lab")) > 20.0:
            continue  # not one of the set
        if any(k == x.get("idx") for x in loose):
            continue
        if any(m >= GIVE_UP and np.linalg.norm(np.asarray(it["xy"][:2]) - p) < 0.03 for p, m in st.tries):
            ctx.note("left alone: repairs took a block from there", GIVE_UP, "times", np.round(it["xy"], 3).tolist())
            continue
        it["idx"] = k
        loose.append(it)
        if k in st.placed:
            fell.append(k)
    ctx.note("check: loose", [x["idx"] for x in loose], "fell off", fell, "placed", st.placed)
    return loose, fell, others


def _footprint_r(st):
    """Half the narrowest measured side of the stack's members (the radius of the circle inside the base's footprint), or None when
    no member was measured or the stack has no place yet."""
    if st.xy is None:
        return None
    sides = [float(e.size[1]) for e in st.members if e is not None and e.ok and float(e.size[1]) > 0]
    return 0.5 * min(sides) if sides else None  # [src:measured] the members' measured narrow sides; half = geometry of the footprint


def _axis_px(cam, st, k=6):
    """Head-image pixels (u, v) of the stack's vertical axis from just above the table to its top (inside the image)."""
    if st.xy is None or st.top <= 0:
        return []
    P = np.array([[st.xy[0], st.xy[1], TZ + z] for z in np.linspace(0.005, max(st.top - 0.005, 0.006), k)])
    u, v, d = cam.project(P)
    H, W = calib.IMAGE_SHAPE
    return [(int(a), int(b)) for a, b, c in zip(u, v, d) if c > 0 and 0 <= a < W and 0 <= b < H]


def _tried(st, it):
    p = np.asarray(it["xy"][:2], dtype=np.float64)
    for k, (q, m) in enumerate(st.tries):
        if np.linalg.norm(p - q) < 0.03:
            st.tries[k] = (q, m + 1)
            return
    st.tries.append((p, 1))


def fix_loose(ctx, st, prompts, loose, fell, others):
    """The repair: the loose blocks are measured and carried onto the stack, one at a time by a hand that reaches; if the base itself
    is gone (nothing on the stack), the whole thing is planned again. -> False when there was nothing it could do."""
    if not loose:
        return False
    for it in loose:
        _tried(st, it)
    if st.xy is None or (st.placed and st.placed[0] in fell) or len(fell) + 1 >= max(1, len(st.placed)):
        # nothing left standing: plan again from what is seen now
        for k, it in enumerate(loose):
            it["idx"] = k
        pl = yield from ctx.call(plan, ctx.arms, ctx.q.clone(), loose, others, ctx.mem.get("obst_pts"), pool="cpu")
        if pl is None:
            return False
        ctx.note("repair: replan", pl["kind"], pl["base"], pl["jobs"], pl["steps"])
        tries = st.tries
        st2 = yield from build(ctx, loose, pl, prompts)
        st.__dict__.update(st2.__dict__)
        st.tries = tries
        return True
    for k in fell:  # the stack is lower by what fell off
        j = st.placed.index(k)
        if j < len(st.members) and st.members[j] is not None:
            st.top -= float(st.members[j].height)
        st.placed.remove(k)
        st.members.pop(j)
    hmax = max(it["h"] for it in loose)
    did = False
    for it in loose:
        it_items = [it]
        spot = [dict(xy=st.xy, rests=[st.top, st.top + hmax], carry=st.top + hmax + 0.04)]
        ok = yield from ctx.call(reach_table, ctx.arms, ctx.q.clone(), it_items, spot, pool="cpu")
        arms_ok = [a for a in (0, 1) if ok[a][0][0][0]]
        if not arms_ok:
            ctx.note("repair: no hand reaches", np.round(it["xy"], 3).tolist())
            continue
        a = min(arms_ok, key=lambda a: abs(it["xy"][0] - calib.ARM_BASE_POS[a][0]))
        yield from move_block(ctx, st, a, it, prompts, hmax, only_arm=False)
        did = True
    if did:  # the hands wait out of the head camera's view for the next check
        for a in (0, 1):
            if float((ctx.q[a] - ctx.shell.q_wide[a]).abs().max()) > 0.05:
                yield from S.retreat(ctx, a)
    return did
