"""Ordered stacking with both arms: put things on top of each other in a given order (the first one at the bottom), helper of
scripts/stack_blocks_by_language.py. (Requested as a library skill: skills/requests/stack_blocks_by_language.md R1.)

Plan (CPU, no motion): two ways to build the stack -
  'keep':   the bottom thing stays where it is and the others are brought onto it;
  'middle': the bottom thing is first carried to a free spot in the zone both arms reach straight down (robot geometry: the reach map
            in tasks_dev/stack_blocks_by_language/reach_map.py, x within 8 cm of the midline, y -0.26..-0.06), then the others.
Every leg (one thing, one arm) is checked with batched IK at its grasp, lift, release and carry poses with one hand rotation shared by
grasp and release (straight down or leaning 15/30 deg, closing axis along a face of the thing's perceived outline); every feasible
choice of arms is timed with a rough two-arm schedule (looks, grasps and carries overlap; the carries go one after another in the
stack's order; a thing close to the stack is only grasped while the stack is free) and the fastest plan wins.
Run: one sub-script per arm (ctx.parallel). The stack is a station ('stack' lock): a hand goes over it only when the thing below is
down and the other hand is away. Heights come from wrist looks: the stack's top = the measured heights of the things in it.
Nothing here knows a task, an asset or a layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import os

import numpy as np
import torch

from .. import calib, grasp as G, skills as S
from ..kin import hand_rot
from ..motion import JointMove, Line, safe_joint_move

TZ = calib.TABLE_Z
# step costs of the library skills at the speeds used here (held-out runs sbl_h1/h2): a wrist look, a grasp up to the carry height,
# lower + let go + rise, the level move to the next thing, home; a carry costs ~6 + (largest joint change) / JSTEP steps
T_LOOK, T_PICK, T_PLACE, T_LEVEL, T_HOME = 18, 34, 22, 10, 25
JSTEP = 0.05  # mean joint change per step of an eased carry capped at J_HELD
J_HELD = float(os.environ.get("RDSK_SBL_JHELD", "0.07"))  # rad per step, largest joint change with a thing in the hand (held-out: nothing slipped)
V_CARRY = float(os.environ.get("RDSK_SBL_VCARRY", "0.02"))  # m per step with a thing in the hand (eased: peak ~1.6x)
FAST = bool(int(os.environ.get("RDSK_SBL_FAST", "1")))  # faster grasp / look settings than the library defaults (fewer steps)
NEAR = 0.19  # a thing this close to the stack is only grasped while the stack is free (else the two hands meet over it)
FAR = 0.16  # a hand goes over the stack only once the other hand is at least this far from it (TCPs; the hand's beam is 17 cm wide)
# [src:hand-set] V1R's value (robot geometry and V1R's held-out runs on seeds 100-102), unchanged
REL = float(os.environ.get("RDSK_SBL_REL", "0.006"))  # let go with the thing's bottom this far above the stack's measured top
# [src:rl] dose runs 11-18 (seed 103 layouts 10-49, 40 whole episodes per level): third block let go 0 / 3 / 6 mm higher -> success 38 / 38 / 39, stack standing at the first check 38 / 38 / 39; picked by the rule written before the runs (REPORTS 11-18 10:19)
REL_STEP = float(os.environ.get("RDSK_SBL_REL_STEP", "0.006"))  # more release height for every level above the first, m
CLEAR = 0.035  # carry with the thing's bottom this far above the stack (and anything else on the way)
UP = 0.06  # after a release the fingertips go at least this far above the stack before the hand moves sideways
LOOKS = tuple(x for x in os.environ.get("RDSK_SBL_LOOKS", "low").split(",") if x)
MID_X = (0.0, -0.04, 0.04, -0.08, 0.08)  # zone both arms reach straight down at every height we need (reach map)
MID_Y = (-0.14, -0.18, -0.10, -0.22, -0.26, -0.06)
SITE_CLEAR = 0.075  # a middle spot keeps this far from every other thing's centre
ACROSS = 0.10  # no hand grasps or lets go further than this past the midline: beyond it the arm is near the edge of its workspace
               # (held-out s100 layout 1: a left hand at x = +0.22 could not follow its lift and carry, 400 steps)
PICK_KW = dict(v_move=0.18, v_down=0.016, v_end=0.006, v_lift=0.014, lim_empty=0.10, lim_held=J_HELD, pre_d=0.06) if FAST else {}
LOOK_V = 0.18 if FAST else 0.13


@dataclass
class Item:
    word: str  # its colour word (what the instruction calls it)
    found: S.Found  # head-image mask
    est: object  # Estimate: coarse at first, precise after a wrist look
    precise: bool = False
    prompts: list = field(default_factory=list)

    @property
    def xy(self):
        return np.array(self.est.centre, dtype=np.float64)


@dataclass
class State:
    site: np.ndarray | None = None
    top: float = 0.0  # the stack's top above the table
    placed: int = 0  # how many things (in order) are in the stack
    abort: bool = False
    failed: list = field(default_factory=list)


def _rots(yaw):
    """Hand rotations to try for a thing whose outline has a face at heading yaw: closing across either face pair, straight down or leaning."""
    out = []
    for k in (0, 1):
        for tilt in (0.0, 15.0, -15.0, 30.0, -30.0):
            out.append(hand_rot(yaw + k * math.pi / 2, math.radians(tilt)))
    return out


def _grip_z(it):
    """TCP height above a thing's bottom at a grasp: the fingertips low on it (as grasp.candidates chooses for a block)."""
    return min(0.5 * it.est.height, 0.012) + calib.TIP


def expected_top(items, level):
    return sum(items[m].est.height for m in range(level))


def feasibility_job(arms, q_now, items, sites):
    """IK reach table. sites: [(option, xy, level, item index)] places to put an item at a level (the stack of items[:level] below).
    -> {(arm, item index, site index): carry steps or None}: None when no hand rotation reaches the grasp, the lift, the release and
    the carry pose; else the rough number of steps of the carry for the best rotation (largest joint change / JSTEP)."""
    out = {}
    for arm in (0, 1):
        poses, spans = [], []
        rots = [_rots(it.est.yaw) for it in items]
        for i, it in enumerate(items):  # grasp + lifted to the carry height, every rotation
            gz = TZ + _grip_z(it)
            lift = max(expected_top(items, i), max(o.est.height for o in items)) + CLEAR
            k0 = len(poses)
            for R in rots[i]:
                poses += [((it.xy[0], it.xy[1], gz), R), ((it.xy[0], it.xy[1], gz + lift), R)]
            spans.append(("pick", i, k0))
        for j, (_, xy, level, i) in enumerate(sites):
            below = expected_top(items, level)
            z = TZ + below + REL + _grip_z(items[i])
            k0 = len(poses)
            for R in rots[i]:
                poses += [((xy[0], xy[1], z), R), ((xy[0], xy[1], z + CLEAR + 0.01), R)]
            spans.append(("place", j, k0))
        sol = arms.solve_many(arm, poses, q_now[arm], seeds=8, iters=40)
        okp = {}
        for kind, idx, k0 in spans:
            okp[(kind, idx)] = [(sol[k0 + 2 * r], sol[k0 + 2 * r + 1]) for r in range(10)]
        for j, (_, xy, level, i) in enumerate(sites):
            best = None
            for (g, l), (p, c) in zip(okp[("pick", i)], okp[("place", j)]):
                if g[1] and l[1] and p[1] and c[1]:
                    dq = float((c[0] - l[0]).abs().max())
                    if best is None or dq < best:
                        best = dq
            out[(arm, i, j)] = None if best is None else 6.0 + best / JSTEP
    return out


def middle_sites(items, n=3):
    """Free spots for the stack in the zone both arms reach: clear of every thing but the bottom one, short carries first."""
    cands = []
    for x in MID_X:
        for y in MID_Y:
            p = np.array([x, y])
            d = min([float(np.linalg.norm(p - it.xy)) for it in items[1:]] + [1.0])
            if d < SITE_CLEAR:
                continue
            carry = sum(float(np.linalg.norm(p - it.xy)) for it in items)
            cands.append((carry + 0.5 * abs(x), p))
    cands.sort(key=lambda c: c[0])
    return [p for _, p in cands[:n]]


def schedule(items, legs, assign, carries, site, measure_arm, t0=15.0):
    """Rough number of steps of a plan: legs [(item index, level)], one arm each, carries[k] its carry steps. Both arms work at once;
    the carries go in the stack's order; a thing near the stack is grasped only once the leg before it is done."""
    t = {0: t0, 1: t0}
    last = 0.0
    if measure_arm is not None:  # the bottom thing stays: one look at it first (its height and centre)
        t[measure_arm] += T_LOOK
        last = t[measure_arm]
    busy = {0: False, 1: False}
    for (i, level), a, carry in zip(legs, assign, carries):
        it = items[i]
        d = float(np.linalg.norm(it.xy - site))
        start = (t[a] + (T_LEVEL if busy[a] else 0)) if d >= NEAR else max(t[a], last + 5)
        ready = start + (T_LOOK if level < len(items) - 1 else 0) + T_PICK
        go = max(ready, last + 6)
        last = go + carry + T_PLACE
        t[a], busy[a] = last, True
    return max(t.values()) + T_HOME


def plan(arms, q_now, items, placed=0, site=None, t0=15.0):
    """-> dict(kind, site, legs [(item index, level, arm)], measure_arm, est_steps, tried) or None.
    placed > 0: the first `placed` items already stand in a stack at `site`; only the rest is planned (kind 'stack')."""
    n = len(items)
    if placed > 0:
        options = [("stack", np.asarray(site, dtype=np.float64), [(i, i) for i in range(placed, n)])]
    else:
        options = [("keep", items[0].xy, [(i, i) for i in range(1, n)])]
        for p in middle_sites(items):
            options.append(("middle", p, [(i, i) for i in range(n)]))
    sites = []
    for oi, (_, xy, legs) in enumerate(options):
        for i, level in legs:
            sites.append((oi, xy, level, i))
    feas = feasibility_job(arms, q_now, items, sites)
    best, tried = None, []
    for oi, (kind, xy, legs) in enumerate(options):
        js = {s[3]: j for j, s in enumerate(sites) if s[0] == oi}
        for assign in itertools.product((0, 1), repeat=len(legs)):
            carries = [feas[(a, i, js[i])] for (i, _), a in zip(legs, assign)]
            if any(c is None for c in carries):
                continue
            if any(max(items[i].xy[0], xy[0]) > ACROSS if a == 0 else min(items[i].xy[0], xy[0]) < -ACROSS for (i, _), a in zip(legs, assign)):
                continue  # each hand works on its own side of the table and in the middle
            m_arm = (0 if items[0].xy[0] < 0 else 1) if kind == "keep" else None
            cost = schedule(items, legs, assign, carries, xy, m_arm, t0) + (5 if kind == "middle" else 0)
            tried.append((kind, [round(float(v), 3) for v in xy], list(assign), round(cost)))
            if best is None or cost < best["est_steps"]:
                best = {"kind": kind, "site": np.array(xy, dtype=np.float64), "legs": [(i, lv, a) for (i, lv), a in zip(legs, assign)],
                        "measure_arm": m_arm, "est_steps": round(cost)}
    if best is not None:
        best["tried"] = sorted(tried, key=lambda x: x[3])[:6]
    return best


# ---------------------------------------------------------------------- running a plan


def _heights(st, items, i):
    """(carry bottom, release bottom) for item i going onto the stack now (or later: the top it will find, from the estimates)."""
    top = st.top if st.placed >= i else expected_top(items, i)
    others = max([it.est.height for k, it in enumerate(items) if k >= st.placed and k != i] + [0.0])
    return TZ + max(top, others) + CLEAR, TZ + top + (REL + REL_STEP * (i - 1) if i > 0 else 0.004)


def stack_points(st, items, step=0.012):
    """Points of the stack as it stands (a box over its footprint) and of the things still on the table: what a hand must not sweep."""
    pts = []
    if st.placed > 0 and st.site is not None:
        half = 0.5 * max(max(items[m].est.size) for m in range(st.placed)) + 0.006
        g = np.arange(-half, half + 1e-9, step)
        zs = np.arange(TZ + 0.005, TZ + st.top + 1e-9, step)
        X, Y, Z = np.meshgrid(g + st.site[0], g + st.site[1], zs, indexing="ij")
        pts.append(np.stack((X.ravel(), Y.ravel(), Z.ravel()), 1))
    for it in items[st.placed:]:
        P = it.est.points
        if len(P):
            pts.append(P[:: max(1, len(P) // 150)])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def away(ctx, st, arm, xy=None):
    """From over the stack: up until the fingertips clear it by UP, then level to above xy (the next thing) or straight up."""
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    z = max(p[2], TZ + st.top + UP + calib.TIP)
    q = np.array([p[0], p[1], z]) if xy is None else np.array([xy[0], xy[1], z])
    if float(np.linalg.norm(q - p)) < 0.01:
        return
    m = Line(ctx.arms, arm, ctx.q[arm], p, q, R, 1.0, v=0.025, lim=0.10, cap=40, what="away")
    if not m.ok and xy is not None:  # the level move is out of reach: only up
        q = np.array([p[0], p[1], z])
        m = Line(ctx.arms, arm, ctx.q[arm], p, q, R, 1.0, v=0.025, lim=0.10, cap=20, what="away_up")
    yield from ctx.run({arm: m}, "away")


def home(ctx, st, items, arms=(0, 1), v=0.16):
    """Hands home (where the episode started) without sweeping the stack or the things on the table: up off the stack first, then a
    joint move, through the observation pose when the direct one would pass through them."""
    obst = stack_points(st, items)
    for a in arms:
        if st.site is not None and float(np.linalg.norm(S.tcp_xy(ctx, a) - st.site)) < 0.12:
            yield from away(ctx, st, a)
    ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], ctx.q_start[a], 1.0, via=ctx.shell.q_wide[a], v=v, tol=0.02, cap=80, what="home",
                             obstacles=obst, obstacle_margin=0.01) for a in arms}
    yield from ctx.run(ms, "home")


def measure(ctx, it, arm, only_arm=True, items=()):
    """A wrist look at one thing: its height and centre to ~mm (head mask + wrist mask hull). When the look gives no wrist mask (the
    thing hidden, cut by the image border or not told apart), one more look from another side. If both fail the height is not known
    from a second view: the larger of the monocular height and the other things' measured heights is used (it is let go too high
    rather than pushed into the stack: held-out s100 layout 6, a monocular 20 mm for a 35 mm block knocked it off)."""
    rough = it.est
    for looks in (LOOKS, ("side",)):
        est = yield from S.inspect(ctx, it.found, it.prompts, looks=looks, arm=arm, only_arm=only_arm, v=LOOK_V)
        if est is not None and est.ok and est.height_seen > 0 and est.source.startswith("hull") and 0.005 < est.height < 0.25:
            # the wrist mask may belong to something else (a neighbour, the other arm): the hull must agree with the head's coarse
            # estimate (centre within 2 cm; not much taller than the monocular height, which runs low but not 4 cm low)
            # (held-out s102 layout 7: a wrong wrist mask gave a 147 mm tall hull 64 mm off; three grasps above the block missed)
            d = float(np.linalg.norm(np.array(est.centre) - np.array(rough.centre)))
            if d < 0.02 and est.height < rough.height + 0.04:
                it.est, it.precise = est, True
                return it.est
            ctx.note("measure: wrist hull disagrees with the head", it.word, round(1000 * d, 1), "mm", round(est.height, 4))
        else:
            ctx.note("measure: no wrist view", it.word, list(looks), None if est is None else est.source)
    known = [o.est.height for o in items if o is not it and o.precise]
    if known:
        it.est.height = max(it.est.height, float(np.median(known)))
        ctx.note("measure: height from the others", it.word, round(it.est.height, 4))
    return it.est


def face_grasps(est, per_deg=0.001):
    """The library's grasp candidates for the perceived shape, re-ranked so that the fingers close across a pair of opposite faces of
    the outline (closing axis along the outline rectangle's sides, est.yaw mod 90 deg). The plain search often closes across two
    corners of a block (held-out: grasp angle 14 deg off the faces in the median, >25 deg in 17 of 55 grasps, while the outline's yaw
    was 3.8 deg off): the block then turns in the fingers and is held by its edges (reading 0.43 instead of 0.30) and may tip
    when it is let go on the stack."""
    cands = G.candidates(est)
    for g in cands:
        dev = abs((math.degrees(g.ang - est.yaw) + 45.0) % 90.0 - 45.0)
        g.cost += per_deg * dev + (0.03 if g.side else 0.0)
        g.info["face_dev_deg"] = round(dev, 1)
    cands.sort(key=lambda g: g.cost)
    return cands


def leg(ctx, st, items, i, arm, only_arm=True):
    """One thing onto the stack (or, for the bottom thing, to the stack's site). -> True when it was let go there."""
    it = items[i]
    near = st.site is not None and float(np.linalg.norm(it.xy - st.site)) < NEAR
    if near:  # grasp it only when it is this thing's turn and the stack is free
        yield from S.wait_until(ctx, lambda: st.placed >= i or st.abort)
        if st.abort:
            return False
        yield from S.claim(ctx, arm, "stack")
    # a wrist look: always for a thing whose height decides where the next one goes; for the top one when this hand would wait
    # anyway (the one below is not down yet): its centre and outline yaw then come from two views
    # (head only: a far corner block was missed three times, held-out s100 #10; grasps across the corners)
    if not it.precise and (i < len(items) - 1 or st.placed < i):
        yield from measure(ctx, it, arm, only_arm, items)
    est = it.est
    _, other = S.obstacles_except(ctx, it.found.mask)
    carry0, _ = _heights(st, items, i)

    def reach(pos):  # one argument only: grasp.plan_pick passes the hand rotation to a reach(pos, R)
        site = st.site if st.site is not None else est.centre
        carry, drop = _heights(st, items, i)
        off = pos[:2] - np.array(est.centre)
        return [np.r_[site + off, carry + pos[2] - TZ], np.r_[site + off, drop + pos[2] - TZ]]

    cands = yield from ctx.call(face_grasps, est, pool="cpu")
    ctx.note("est", it.word, est.source, [round(float(v), 4) for v in est.centre], round(math.degrees(est.yaw), 1), round(est.height, 4))
    held = yield from S.pick(ctx, est, arm=arm, only_arm=only_arm, lift=carry0 - TZ, retries=2, reach=reach, other_mask=other, cands=cands,
                             relook=it.prompts, relook_on=("missed", "slipped"), **PICK_KW)
    if held is None:
        ctx.note("leg failed: no grasp", it.word)
        ctx.ws.release(arm, "stack")
        return False
    yield from S.wait_until(ctx, lambda: st.placed >= i or st.abort)
    if st.abort:  # the one below did not get there: put this one back down where it was
        ctx.note("leg", it.word, "put back (the one below failed)")
        yield from S.transport(ctx, held, np.array(held.est.centre), carry0, TZ + 0.004, v=V_CARRY, lim=J_HELD)
        return False
    yield from S.claim(ctx, arm, "stack")
    if st.site is None:
        st.site = np.array(est.centre)
    clear = yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, st.site, FAR), max_steps=120)
    if not clear:
        ctx.note("the other hand stays near the stack: going in anyway")
    carry, drop = _heights(st, items, i)
    ok = yield from S.transport(ctx, held, st.site, carry, drop, v=V_CARRY, lim=J_HELD, v_down=0.012, settle=2, rise=0.04)
    st.top = (st.top if st.placed > 0 else 0.0) + held.est.height
    st.placed = i + 1
    ctx.note("placed", it.word, "level", i, "stack top", round(st.top, 4), "ik ok", ok)
    return True


def clear_view(ctx, st, items, arm):
    """The hand that put the last thing on the stack: towards the observation pose, only until the head camera sees the whole stack
    past the robot's own arms. The script's check of the result is made from there (skills.work_until_done)."""
    pts = stack_points(st, items)

    def seen():  # [src:hand-set] 0.999: every sample point of the stack in view, no part of it behind an arm
        return len(pts) > 0 and S.head_sees(ctx, pts, min_share=0.999)[0]

    # [src:hand-set] the speed and stop tolerance of this script's other retreats (worker: S.retreat(v=0.16), the library's tol / cap)
    yield from ctx.run({arm: JointMove(ctx.shell.q_wide[arm], 1.0, v=0.16, tol=0.03, cap=60, what="retreat")}, "clear_view", until=seen)


def worker(ctx, st, items, arm, jobs, go_home=False):
    """One arm's share of a plan: jobs [("measure", i) | ("leg", i)] in order; at the end this hand gets out of the head camera's view
    of the stack and of the other hand's way (if nothing failed). It does not go home: the reset comes after the script's own check of
    the result (skills.work_until_done)."""
    for n, (kind, i) in enumerate(jobs):
        if st.abort:
            break
        if kind == "measure":
            est = yield from measure(ctx, items[i], arm, True, items)
            st.site, st.top, st.placed = np.array(est.centre), float(est.height), max(st.placed, i + 1)
            ctx.note("bottom", items[i].word, np.round(st.site, 4).tolist(), "h", round(st.top, 4), "precise", items[i].precise)
            nxt = next((items[j].xy for k, j in jobs[n + 1:] if k == "leg"), None)
            if nxt is not None and float(np.linalg.norm(nxt - st.site)) < NEAR:  # it would wait here, beside the stack
                yield from S.retreat(ctx, arm, v=0.16)
            continue
        ok = yield from leg(ctx, st, items, i, arm)
        nxt = next((items[j].xy for k, j in jobs[n + 1:] if k == "leg"), None)
        if ok:
            if nxt is not None and float(np.linalg.norm(nxt - st.site)) >= NEAR:
                yield from away(ctx, st, arm, nxt)  # straight on to the next thing: it is out of the other hand's way
                ctx.ws.release(arm, "stack")
            else:  # the next thing is beside the stack (or nothing is left): wait out of the way (held-out s100 layout 1: a hand
                yield from away(ctx, st, arm)  # waiting 9 cm from the stack blocked the other arm's carry until the step limit)
                ctx.ws.release(arm, "stack")
                if nxt is not None:
                    yield from S.retreat(ctx, arm, v=0.16)
        else:
            st.abort = True
            st.failed.append(i)
            ctx.ws.release(arm, "stack")
            yield from S.retreat(ctx, arm)
    if not st.abort:
        yield from S.wait_until(ctx, lambda: st.abort or all(k != "leg" or st.placed > j for k, j in jobs), max_steps=400)
        if not st.abort:
            if go_home:
                yield from home(ctx, st, items, arms=(arm,))
            elif st.placed >= len(items):  # the stack is complete: this hand placed the last thing
                yield from clear_view(ctx, st, items, arm)
            else:  # the other hand still works at the stack
                yield from S.retreat(ctx, arm, v=0.16)
    return True


def run_plan(ctx, st, items, pl):
    """Both arms work the plan at once. -> State."""
    jobs = {0: [], 1: []}
    st.abort, st.failed = False, []
    if pl["kind"] == "keep":
        jobs[pl["measure_arm"]].append(("measure", 0))
        st.site, st.placed, st.top = items[0].xy.copy(), 0, 0.0
    elif pl["kind"] == "middle":
        st.site, st.placed, st.top = np.array(pl["site"]), 0, 0.0
    for i, _, a in pl["legs"]:
        jobs[a].append(("leg", i))
    yield from ctx.parallel(worker(ctx, st, items, 0, jobs[0]), worker(ctx, st, items, 1, jobs[1]))
    return st
