"""Private helper of scripts/imitate_sorting_sequence.py: put things into a container one at a time, in a given order, with two arms.

- Who does what (robot model only: IK): the arm that reaches the container with an upright hand ("dropper") puts in what it can grasp
  upright. A thing it cannot is taken by the other arm ("carrier"): straight into the container if that arm can grasp it upright and then,
  turning its hand on the way, reach over the container's near side with a leaning hand (what the human demonstrations of this kind of
  task do; the dropper parks out of its way meanwhile), else first to a free spot on the table that both reach (a relay), where the
  dropper picks it up after one close look.
- One drop at a time and in order: the dropper closes its hand on the next thing only after the previous one was let go over the
  container AND a control step has passed with both hands open (each placement is then a separate, finished event, and nothing is
  dropped out of turn).
- A thing that slips out of the hand on the way (the gripper reading falls to empty while carrying) is looked for again on the table
  (same appearance) and picked up again; if it fell over the container it counts as in.
- Both sub-scripts run side by side (ctx.parallel) with a third one that only watches the gripper readings every step.
Only perception results (masks, visual-hull estimates, colours) and the robot model are used; nothing knows what the things are.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib, skills as S
from ..kin import hand_rot
from . import _imitate_sorting_sequence_watch as W

TZ = calib.TABLE_Z
OPEN_READ = 0.85  # both readings at least this: both hands open (an empty, fully opened hand reads ~1)
SLIP_READ, EMPTY_READ = 0.03, 0.006  # same meaning as in skills.pick (thin things read 0.012-0.023 when held)
PROMPTS = ["object"]
FIND_COST = 0.6  # largest appearance cost for "this is the thing I lost" (W.desc_cost; SAM 3 features: 4 x (1 - cos)); a thing that
# fell lies differently and looks less alike (V1R official: 13 of 135 episodes gave up, several after the lost thing was not accepted)
MID_X = 0.15  # the middle of the table, where both arms can be: whoever works there holds the "middle" station lock
V_CARRY, V_DOWN = 0.015, 0.010  # m per step while holding (library default 0.009 / 0.008: a relayed thing took ~370 steps end to end)
V_LOOK, V_MOVE = 0.18, 0.16  # rad per step for the moves to the look poses and to the pre-grasp (library default 0.13)
HEADINGS = (0.0, math.pi / 2, math.pi / 4, -math.pi / 4)
UPRIGHT, LEANING = (0.0, 0.26, -0.26), (0.0, 0.5, -0.5)  # hand leans tried by the reach tests (rad): "upright" = within 15 deg


class Item:
    def __init__(self, k, found, desc):
        self.k, self.found, self.desc = k, found, desc
        self.xy = np.asarray(found.xy[:2], dtype=np.float64)
        self.relay, self.spot, self.est = False, None, None
        self.direct = None  # (TCP drop point (3,), hand rotation (3, 3)) when the carrier puts it straight into the container
        self.status = "todo"  # todo -> (relaying -> at_spot) -> in | failed
        self.tries = 0

    def brief(self):
        return {"k": self.k, "xy": np.round(self.xy, 3).tolist(), "relay": self.relay, "spot": None if self.spot is None else np.round(self.spot, 3).tolist(),
                "direct": None if self.direct is None else np.round(self.direct[0], 3).tolist(), "status": self.status}


class State:
    def __init__(self, items, dropper, cont, watcher):
        self.items, self.dropper, self.cont, self.watcher = items, dropper, cont, watcher
        self.carrier = 1 - dropper
        self.n_in = 0
        self.both_open = True
        self.carrying = [None, None]  # the held reading when the carry started (None: not carrying)
        self.thin = [False, False]
        self.slipped = [None, None]  # TCP xy where the reading fell to empty while carrying
        self.done = False
        self.drop_t = []
        self.parked = False  # the dropper is at its observation pose, holding still (the carrier may reach over the container)

    def drop_xy(self, n):
        """Where the n-th thing is let go: spread along the container's long side so that things do not land on each other."""
        c, yaw, (lo, sh) = self.cont["centre"], self.cont["yaw"], self.cont["size"]
        room = max(0.0, 0.5 * lo - 0.06)
        offs = (0.0, -0.6, 0.6, -0.3, 0.3, -0.9, 0.9)
        o = offs[n % len(offs)] * room
        return np.array([c[0] + o * math.cos(yaw), c[1] + o * math.sin(yaw)])


# ---------------------------------------------------------------------- reach (robot model only)


def reach_job(arms, q_now, pts, z_pts, cont_xy, cont_z, tilts=UPRIGHT):
    """For each arm and each table point: is there a hand rotation (pointing down, leaning by one of `tilts`) with which the TCP reaches
    the point at height z_pts, and the same rotation also reaches above the container (cont_xy at cont_z)?
    UPRIGHT (lean <= 15 deg) is the comfortable reach: far-reaching grasps with a strongly leaning hand let things turn about the finger
    line and drop (the grid expert's official runs lost most of their drops that way); with only a vertical hand three of five things
    went by relay and the relays (~260 steps each) used up the time.
    -> (can_grasp (2, N), can_grasp_and_drop (2, N), can_drop (2,))."""
    N = len(pts)
    g = np.zeros((2, N), bool)
    gd = np.zeros((2, N), bool)
    d = np.zeros(2, bool)
    rots = [(ang, tilt) for ang in HEADINGS for tilt in tilts]
    for a in (0, 1):
        poses = []
        for ang, tilt in rots:
            R = hand_rot(ang, tilt)
            poses.append(((float(cont_xy[0]), float(cont_xy[1]), float(cont_z)), R))
            for p in pts:
                poses.append(((float(p[0]), float(p[1]), float(z_pts)), R))
        sol = arms.solve_many(a, poses, q_now[a], seeds=8, iters=40)
        k = 0
        for _ in rots:
            okc = sol[k][1]
            d[a] |= okc
            for i in range(N):
                ok = sol[k + 1 + i][1]
                g[a, i] |= ok
                gd[a, i] |= ok and okc
            k += 1 + N
    return g, gd, d


def direct_job(arms, q_now, arm, pts, z_pts, cont, q_other_park, min_gap=0.06, inset=0.06):
    """For `arm` (the carrier) and each table point: a way to put a thing grasped there (upright hand) straight into the container:
    a TCP point inside the container's outline (inset from its walls) on the side nearest the arm, 9-12 cm above its top, and a leaning
    hand rotation (52-75 deg) the arm reaches there, chosen for the least joint change from the grasp, clear of the other arm parked
    at its observation pose (two-arm body model). -> list of (TCP point, R) or None per point."""
    c, yaw, (lo, sh) = np.asarray(cont["centre"], dtype=np.float64), cont["yaw"], cont["size"]
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    base = np.asarray(calib.ARM_BASE_POS[arm][:2], dtype=np.float64)
    inner = []
    for a_ in np.linspace(-(0.5 * lo - inset), 0.5 * lo - inset, 7):
        for b_ in np.linspace(-(0.5 * sh - inset), 0.5 * sh - inset, 5):
            inner.append(c + a_ * u + b_ * v)
    inner = sorted(inner, key=lambda p: float(np.linalg.norm(p - base)))[:6]
    cands = []
    for p in inner:
        for dz in (0.09, 0.12):
            for ang in np.linspace(-math.pi, math.pi, 24, endpoint=False):
                for tilt in (0.9, 1.1, 1.3):
                    cands.append((np.array([p[0], p[1], cont["top"] + dz]), hand_rot(float(ang), tilt)))
    sol = arms.solve_many(arm, [(tuple(x), R) for x, R in cands], q_now[arm], seeds=10, iters=50)
    good = [(x, R, q) for (x, R), (q, ok) in zip(cands, sol) if ok and arms.gap(q_other_park, q) >= min_gap]
    out = []
    for p in pts:
        grasps = [((float(p[0]), float(p[1]), float(z_pts)), hand_rot(a_, 0.0)) for a_ in np.linspace(0, math.pi, 6, endpoint=False)]
        sg = [q for q, ok in arms.solve_many(arm, grasps, q_now[arm], seeds=10, iters=50) if ok]
        best = None
        for qg in sg:
            for x, R, qd in good:
                jd = float((qd - qg).abs().max())
                if jd < 1.6 and (best is None or jd < best[0]):
                    best = (jd, x, R)
        out.append(None if best is None else (best[1], best[2].numpy().astype(np.float64)))
    return out


def spot_job(arms, q_now, carrier, dropper, avoid, cont_xy, cont_z, cont_r, z_pts, near_xy):
    """A free place on the table for a relay: both arms reach it with an upright hand, the dropper with a rotation that also reaches the
    container; at least 7 cm from every other thing and outside the container. Cheapest = shortest carry for both. -> xy or None."""
    xs, ys = np.arange(-0.20, 0.201, 0.04), np.arange(-0.32, -0.019, 0.04)
    pts = np.array([(x, y) for x in xs for y in ys])
    keep = np.ones(len(pts), bool)
    for q in avoid:
        keep &= np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]) > 0.07
    keep &= np.hypot(pts[:, 0] - cont_xy[0], pts[:, 1] - cont_xy[1]) > cont_r + 0.06
    pts = pts[keep]
    if len(pts) == 0:
        return None
    g, gd, _ = reach_job(arms, q_now, pts, z_pts, cont_xy, cont_z)
    ok = g[carrier] & gd[dropper]
    if not ok.any():
        return None
    P = pts[ok]
    cost = np.hypot(P[:, 0] - near_xy[0], P[:, 1] - near_xy[1]) + np.hypot(P[:, 0] - cont_xy[0], P[:, 1] - cont_xy[1])
    return P[int(np.argmin(cost))]


def moved(est, xy):
    """The estimate of a thing put down with its footprint centre at xy (the hand kept its rotation: the thing only moved)."""
    import dataclasses

    dx, dy = float(xy[0] - est.centre[0]), float(xy[1] - est.centre[1])
    return dataclasses.replace(est, points=est.points + np.array([dx, dy, 0.0]), centre=(float(xy[0]), float(xy[1])), views=[],
                               info=dict(est.info, relayed=True))


# ---------------------------------------------------------------------- the sub-scripts


def monitor(ctx, st):
    """Every step: were both hands open (the gate), did a carried thing slip out?"""
    while not st.done:
        g = [float(ctx.grip[0]), float(ctx.grip[1])]
        if min(g) >= OPEN_READ:
            st.both_open = True
        for a in (0, 1):
            if st.carrying[a] is not None and st.slipped[a] is None:
                empty = g[a] < (EMPTY_READ if st.thin[a] else SLIP_READ)
                if empty:
                    st.slipped[a] = S.tcp_xy(ctx, a)
                    ctx.note("slipped while carrying", a, round(g[a], 3), np.round(st.slipped[a], 3).tolist())
        yield
    return None


def _carry(ctx, st, held, target, carry_bottom, release_bottom):
    """transport with the slip watch on; -> where it slipped (xy) or None."""
    a = held.arm
    st.thin[a] = held.plan.g.cw <= 0.012
    st.carrying[a], st.slipped[a] = held.reading, None
    yield from S.transport(ctx, held, target, carry_bottom, release_bottom, v=V_CARRY, v_down=V_DOWN)
    st.carrying[a] = None
    if st.slipped[a] is None and getattr(held, "lost", False):  # skills.transport stops and opens when the reading falls to empty
        st.slipped[a] = S.tcp_xy(ctx, a)
    return st.slipped[a]


def _find_again(ctx, st, it, arm):
    """The thing was lost (slipped, or a grasp knocked it): the arm backs off, the head camera looks, the thing that looks like it
    (not inside a container) is the one. -> Found or None."""
    yield from S.retreat(ctx, arm)
    found = yield from S.see(ctx, PROMPTS, threshold=0.3)
    rgb = ctx.rgb("cam_head").copy()
    things, descs = W.table_things(st.watcher, [(f.score, f.mask, f.xy, None) for f in found], [], rgb, ctx.head, TZ, min_score=0.3)
    embs = yield from ctx.call(W.embed_job, [(rgb, t_[1]) for t_ in things])
    for d, e in zip(descs, embs):
        d["emb"] = e
    others = [x.desc for x in st.items if x is not it and x.status not in ("in", "failed")]
    best = None
    for (sc, m, xy), d in zip(things, descs):
        c = W.desc_cost(it.desc, d)
        # the same thing seen again from the same camera looks very much alike (twins across the table: 0.1-0.6); and it must not
        # look more like another thing still to be put in (taking that one now would break the order)
        if c > FIND_COST or any(W.desc_cost(o, d) < c for o in others):
            continue
        if best is None or c < best[0]:
            best = (c, S.Found(sc, m, "object", xy))
    ctx.note("find again", it.k, None if best is None else (round(best[0], 3), np.round(best[1].xy[:2], 3).tolist()))
    return None if best is None else best[1]


def _reach(target, ref, carry_bottom, release_bottom):
    """For skills.pick: the TCP positions (same hand rotation) that carry the thing's reference point `ref` over `target` at the carry
    and release heights (bottoms), for a grasp at TCP `pos` (the thing rests on the table when grasped)."""
    target, ref = np.asarray(target, dtype=np.float64), np.asarray(ref, dtype=np.float64)

    def reach(pos):
        xy = target + (np.asarray(pos[:2]) - ref)
        return [np.r_[xy, carry_bottom + pos[2] - TZ], np.r_[xy, release_bottom + pos[2] - TZ]]

    return reach


def _route(ctx, st, it):
    """A thing found again somewhere else: if the dropper cannot take it to the container from there (upright or leaning hand) and
    the carrier can reach it, it goes by a relay spot again (the carrier's loop picks it up)."""
    D, C, cont = st.dropper, st.carrier, st.cont
    it.xy = np.asarray(it.found.xy[:2], dtype=np.float64)
    g, gd, _ = yield from ctx.call(reach_job, ctx.arms, ctx.q.clone(), it.xy[None], TZ + 0.03, cont["centre"], cont["top"] + 0.12, LEANING, pool="cpu")
    if gd[D, 0] or not g[C, 0]:
        it.relay = False
        return
    avoid = [x.xy for x in st.items if x is not it and x.status not in ("in",)] + [x.spot for x in st.items if x.spot is not None and x is not it]
    spot = yield from ctx.call(spot_job, ctx.arms, ctx.q.clone(), C, D, avoid, cont["centre"], cont["top"] + 0.12, 0.5 * cont["size"][0], TZ + 0.03, it.xy, pool="cpu")
    if spot is None:
        it.relay = False
        return
    it.relay, it.spot, it.est, it.status = True, spot, None, "todo"
    ctx.note("relay again", it.k, np.round(it.xy, 3).tolist(), "spot", np.round(spot, 3).tolist())


def _prefetch(ctx, st, D, cur):
    """Measure the next thing after `cur` that the dropper will take where it lies and has no estimate yet. -> whether it did."""
    k = st.items.index(cur)
    for j in st.items[k + 1:]:
        if not j.relay and j.direct is None and j.est is None and j.status == "todo":
            mid = j.xy[0] > -MID_X
            if mid and not ctx.ws.claim(D, "middle"):
                return False
            j.est = yield from S.inspect(ctx, j.found, PROMPTS, looks=("low", "top"), arm=D, only_arm=True, v=V_LOOK)
            ctx.note("measured ahead", j.k)
            if mid:
                yield from S.retreat(ctx, D)
                ctx.ws.release(D, "middle")
            return True
    return False


def dropper(ctx, st):
    D = st.dropper
    cont = st.cont
    for it in st.items:
        if it.status == "failed":
            break
        got_in = False
        if it.direct is not None and it.status not in ("lost",):  # the carrier puts this one in: out of its way, hold still
            yield from S.retreat(ctx, D)
            st.parked = True
            while it.direct is not None and it.status not in ("in", "failed", "lost"):
                yield
            st.parked = False
            if it.status == "in":
                continue
            if it.status == "failed":
                break
        while it.tries < 4 and not got_in:
            it.tries += 1
            if it.relay and it.status != "lost":
                while it.status not in ("at_spot", "failed"):  # waiting for the other arm: measure a later thing meanwhile
                    did = yield from _prefetch(ctx, st, D, it)
                    if not did:
                        yield
                if it.status == "failed":
                    break
            # the gate: the previous thing is in and both hands have been open since (before taking the middle: the other arm may
            # have to put its thing down there first)
            yield from S.wait_until(ctx, lambda: st.both_open)
            mid = (it.spot if (it.relay and it.status != "lost") else it.xy)[0] > -MID_X
            if mid:
                yield from S.claim(ctx, D, "middle")
            if it.relay and it.status != "lost":
                est, info = yield from S.track_estimate(ctx, it.est, D, PROMPTS)
                ctx.note("relayed look", it.k, info)
            else:
                if it.est is None:
                    it.est = yield from S.inspect(ctx, it.found, PROMPTS, looks=("low", "top"), arm=D, only_arm=True, v=V_LOOK)
                est = it.est
            if est is None or not est.ok:
                f = yield from _find_again(ctx, st, it, D)
                ctx.ws.release(D, "middle")
                if f is None:
                    break
                it.found, it.est, it.status = f, None, "lost"
                yield from _route(ctx, st, it)
                continue
            target = st.drop_xy(st.n_in)
            carry, rel = cont["top"] + 0.05, cont["top"] + 0.012
            ref = np.array(est.centre)
            held = yield from S.pick(ctx, est, arm=D, only_arm=True, lift=0.05, retries=1, relook=PROMPTS, reach=_reach(target, ref, carry, rel), v_move=V_MOVE)
            if held is None:
                f = yield from _find_again(ctx, st, it, D)
                ctx.ws.release(D, "middle")
                if f is None:
                    break
                it.found, it.est, it.status = f, None, "lost"
                yield from _route(ctx, st, it)
                continue
            yield from S.claim(ctx, D, "basket")
            slip = yield from _carry(ctx, st, held, target, carry, rel)
            ctx.ws.release(D, "middle")
            ctx.ws.release(D, "basket")
            if slip is not None and not _over(cont, slip):
                f = yield from _find_again(ctx, st, it, D)
                if f is None:
                    break
                it.found, it.est, it.status = f, None, "lost"
                yield from _route(ctx, st, it)
                continue
            st.n_in += 1
            st.both_open = False
            st.drop_t.append(ctx.t)
            it.status, got_in = "in", True
            ctx.note("in", it.k, "n_in", st.n_in, "slip_over_container" if slip is not None else "")
        if not got_in:
            it.status = "failed"
            ctx.note("give up", it.k)
            break
    ctx.result["n_in"] = st.n_in
    ctx.ws.release(D, "middle")
    yield from S.retreat(ctx, D)
    st.done = True
    return st.n_in


def _over(cont, xy):
    c, yaw, (lo, sh) = cont["centre"], cont["yaw"], cont["size"]
    d = np.asarray(xy[:2]) - np.asarray(c)
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    return abs(float(d @ u)) <= 0.5 * lo and abs(float(d @ v)) <= 0.5 * sh


def carrier(ctx, st):
    """Relays, in the order the things are wanted; also later ones the dropper hands back (a thing found out of its reach)."""
    C = st.carrier
    while not st.done:
        it = next((x for x in st.items if (x.relay or x.direct is not None) and x.status == "todo"), None)
        if it is None:
            yield
            continue
        if it.direct is not None and not it.relay:
            yield from _put_in_direct(ctx, st, it)
            continue
        it.status = "relaying"
        ok = False
        for _ in range(3):
            if st.done:
                break
            if it.xy[0] < MID_X:
                yield from S.claim(ctx, C, "middle")
            est = yield from S.inspect(ctx, it.found, PROMPTS, looks=("low", "top"), arm=C, only_arm=True, v=V_LOOK)
            if est is None or not est.ok:
                ctx.ws.release(C, "middle")
                continue
            ref = np.array(est.centre)
            spot = it.spot
            carry, rel = TZ + est.height + 0.05, TZ + 0.006
            held = yield from S.pick(ctx, est, arm=C, only_arm=True, lift=0.05, retries=1, relook=PROMPTS, reach=_reach(spot, ref, carry, rel), v_move=V_MOVE)
            if held is None:
                ctx.ws.release(C, "middle")
                f = yield from _find_again(ctx, st, it, C)
                if f is None:
                    break
                it.found = f
                continue
            yield from S.claim(ctx, C, "middle")  # the spot is in the middle: the other hand is not there while this one is
            slip = yield from _carry(ctx, st, held, spot, carry, rel)
            yield from S.retreat(ctx, C)
            ctx.ws.release(C, "middle")
            if slip is not None:
                f = yield from _find_again(ctx, st, it, C)
                if f is None:
                    break
                it.found = f
                continue
            it.est = moved(est, spot)
            it.status, ok = "at_spot", True
            ctx.note("at spot", it.k, np.round(spot, 3).tolist())
            break
        if not ok:
            it.status = "failed"
            ctx.note("relay failed", it.k)
    yield from S.retreat(ctx, C)
    return None


def _put_in_direct(ctx, st, it):
    """The carrier puts one thing straight into the container: measure it (any time), wait for its turn (every earlier thing in, both
    hands open since, the dropper parked), grasp it upright, carry it while turning the hand to the leaning drop rotation, let go over the
    container's near side. On failure the thing goes back to the dropper's ways (find again, relay)."""
    C, D = st.carrier, st.dropper
    k = st.items.index(it)
    it.status = "relaying"
    if it.xy[0] < MID_X:
        yield from S.claim(ctx, C, "middle")
    est = yield from S.inspect(ctx, it.found, PROMPTS, looks=("low", "top"), arm=C, only_arm=True, v=V_LOOK)
    ctx.ws.release(C, "middle")
    if est is None or not est.ok:
        it.direct, it.status = None, "lost"
        return
    yield from S.retreat(ctx, C)
    yield from S.wait_until(ctx, lambda: (st.n_in >= k and st.both_open and st.parked) or st.done)
    if st.done:
        return
    yield from S.claim(ctx, C, "middle")
    yield from S.claim(ctx, C, "basket")
    drop, Rd = it.direct
    over = drop + np.array([0.0, 0.0, 0.04])
    held = yield from S.pick(ctx, est, arm=C, only_arm=True, lift=0.05, retries=1, relook=PROMPTS, v_move=V_MOVE,
                             reach=lambda pos, R: [(over, Rd), (drop, Rd)])
    if held is None:
        ctx.ws.release(C, "middle")
        ctx.ws.release(C, "basket")
        yield from S.retreat(ctx, C)
        f = yield from _find_again(ctx, st, it, C)
        it.direct = None
        if f is None:
            it.status = "failed"
            return
        it.found, it.est, it.status = f, None, "lost"
        return
    Rg = np.asarray(held.plan.R.cpu().numpy() if hasattr(held.plan.R, "cpu") else held.plan.R, dtype=np.float64)
    turn = Rd @ Rg.T
    off = held.plan.pos[:2] - np.asarray(held.est.centre, dtype=np.float64)  # the TCP's offset from the thing's centre when grasped
    h0 = held.plan.pos[2] - held.est.table_z  # the TCP's height above the thing's bottom when grasped
    a = held.arm
    st.thin[a] = held.plan.g.cw <= 0.012
    st.carrying[a], st.slipped[a] = held.reading, None
    yield from S.transport(ctx, held, drop[:2] - off, over[2] - h0, drop[2] - h0, v=V_CARRY, v_down=V_DOWN, turn=turn)
    st.carrying[a] = None
    slip = st.slipped[a] if st.slipped[a] is not None else (S.tcp_xy(ctx, a) if getattr(held, "lost", False) else None)
    yield from S.retreat(ctx, C)
    ctx.ws.release(C, "middle")
    ctx.ws.release(C, "basket")
    if slip is not None and not _over(st.cont, slip):
        f = yield from _find_again(ctx, st, it, C)
        it.direct = None
        if f is None:
            it.status = "failed"
            return
        it.found, it.est, it.status = f, None, "lost"
        return
    st.n_in += 1
    st.both_open = False
    st.drop_t.append(ctx.t)
    it.status = "in"
    ctx.note("in", it.k, "n_in", st.n_in, "by the carrier, straight", "slip_over_container" if slip is not None else "")


def run(ctx, st):
    """Both arms side by side until the dropper is done (or gives up)."""
    out = yield from ctx.parallel(dropper(ctx, st), carrier(ctx, st), monitor(ctx, st))
    return out[0]
