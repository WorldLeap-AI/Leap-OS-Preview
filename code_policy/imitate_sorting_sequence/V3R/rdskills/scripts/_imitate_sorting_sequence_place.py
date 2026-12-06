"""Private helper of scripts/imitate_sorting_sequence.py: put things into a container one at a time, in a given order, with two arms.

- Who does what (robot model only: IK): the arm that reaches the container with an upright hand ("dropper") puts in what it can grasp
  upright. A thing it cannot is taken by the other arm ("carrier"): straight into the container if that arm can grasp it upright and then,
  turning its hand on the way, reach over the container's near side with a leaning hand (what the human demonstrations of this kind of
  task do; the dropper parks out of its way meanwhile), else first to a free spot on the table that both reach (a relay), where the
  dropper picks it up after one close look.
- The carrier's grasp and its leaning drop are planned TOGETHER from the measured shape (direct_plan_job): the drop pose is solved
  from the joints of that very grasp, so a grasp is never chosen from which the hand cannot turn to the drop (V2R tested the drop
  with six stand-in grasps and then let the grasp planner check it again from other joints: 14% of those picks found "no reachable
  grasp" and the hand-back that followed could leave the two arms waiting for each other).
- One drop at a time and in order: a hand closes on the next thing only after the previous one was let go over the container AND
  both hands have been open since (each placement is then a separate, finished event, and nothing is dropped out of turn).
- While one arm carries, the other gets ready: it measures its next thing and waits above it with an open hand (outside the middle
  of the table), so that its grasp starts the moment the previous thing has been let go.
- A thing that slips out of the hand on the way (the gripper reading falls to empty while carrying) is looked for again on the table
  (same appearance) and picked up again; if it fell over the container it counts as in.
- Both sub-scripts run side by side (ctx.parallel) with a third one that only watches the gripper readings every step. Neither ever
  waits for the other without the other knowing what it is waited for: the carrier serves the earliest thing that needs it first.
Only perception results (masks, visual-hull estimates, colours) and the robot model are used; nothing knows what the things are.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from .. import calib, grasp as G, skills as S
from ..kin import hand_rot
from ..motion import Grip, Line, safe_joint_move
from . import _imitate_sorting_sequence_watch as W

TZ = calib.TABLE_Z
OPEN_READ = 0.85  # both readings at least this: both hands open (an empty, fully opened hand reads ~1)
GATE_N = 2  # control steps in a row with both hands open after a drop before the next thing may be grasped
SLIP_READ, EMPTY_READ = 0.03, 0.006  # same meaning as in skills.pick (thin things read 0.012-0.023 when held)
PROMPTS = ["object"]
FIND_COST = 0.6  # largest appearance cost for "this is the thing I lost" (W.desc_cost; SAM 3 features: 4 x (1 - cos)); a thing that
# fell lies differently and looks less alike (V1R official: 13 of 135 episodes gave up, several after the lost thing was not accepted)
MID_X = 0.15  # the middle of the table, where both arms can be: whoever works there holds the "middle" station lock
V_CARRY, V_DOWN = 0.015, 0.010  # m per step while holding (library default 0.009 / 0.008: a relayed thing took ~370 steps end to end)
V_LOOK, V_MOVE = 0.18, 0.16  # rad per step for the moves to the look poses and to the pre-grasp (library default 0.13)
HEADINGS = (0.0, math.pi / 2, math.pi / 4, -math.pi / 4)
UPRIGHT, LEANING = (0.0, 0.26, -0.26), (0.0, 0.5, -0.5)  # hand leans tried by the reach tests (rad): "upright" = within 15 deg
MAX_TURN = 1.6  # rad: largest joint change between the lifted grasp and the leaning drop of a straight put
LOOKS = ("low", "top")
SWITCH = {"hover": True, "early_gate": True, "ahead": True, "lift_to_carry": True}  # development switches (all on = this version)


class Item:
    def __init__(self, k, found, desc):
        self.k, self.found, self.desc = k, found, desc
        self.xy = np.asarray(found.xy[:2], dtype=np.float64)
        self.relay, self.spot, self.est = False, None, None
        self.direct = None  # not None: the carrier puts it straight into the container
        self.status = "todo"  # todo -> (relaying -> at_spot) -> in | failed; "lost": to be found / taken again by the dropper's ways
        self.tries = 0
        self.c_tries = 0  # straight puts tried by the carrier

    def brief(self):
        return {"k": self.k, "xy": np.round(self.xy, 3).tolist(), "relay": self.relay, "spot": None if self.spot is None else np.round(self.spot, 3).tolist(),
                "direct": True if self.direct is not None else None, "status": self.status}


class State:
    def __init__(self, items, dropper, cont, watcher, drops=None):
        self.items, self.dropper, self.cont, self.watcher = items, dropper, cont, watcher
        self.carrier = 1 - dropper
        self.drops = drops or []  # leaning drop poses of the carrier over the container's near side: [(TCP point, R, joints)]
        self.n_in = 0
        self.both_open = True
        self.open_run = GATE_N
        self.carrying = [None, None]  # the held reading when the carry started (None: not carrying)
        self.thin = [False, False]
        self.slipped = [None, None]  # TCP xy where the reading fell to empty while carrying
        self.done = False
        self.drop_t = []
        self.parked = False  # the dropper is at its observation pose, holding still (the carrier may reach over the container)
        self.c_clear = True  # the carrier is back on its own side (the dropper may leave its observation pose)
        self.view_req = None  # an arm that needs the head camera's view of the table free of the other arm
        self.hover = [False, False]  # the arm waits above its next thing

    def drop_xy(self, n):
        """Where the n-th thing is let go: spread along the container's long side so that things do not land on each other."""
        c, yaw, (lo, sh) = self.cont["centre"], self.cont["yaw"], self.cont["size"]
        room = max(0.0, 0.5 * lo - 0.06)
        offs = (0.0, -0.6, 0.6, -0.3, 0.3, -0.9, 0.9)
        o = offs[n % len(offs)] * room
        return np.array([c[0] + o * math.cos(yaw), c[1] + o * math.sin(yaw)])

    def current(self):
        """The first thing not in the container yet."""
        return next((x for x in self.items if x.status != "in"), None)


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


def drops_job(arms, q_now, arm, cont, q_other_park, min_gap=0.06, inset=0.06):
    """The leaning drop poses of `arm` (the carrier) over the container: TCP points inside the container's outline (inset from its
    walls) on the side nearest the arm, 9-12 cm above its top, hand leaning 52-75 deg, reachable and clear of the other arm parked
    at its observation pose (two-arm body model). -> [(TCP point (3,), R (3, 3) tensor, joints (6,))]."""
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
    return [(x, R, q) for (x, R), (q, ok) in zip(cands, sol) if ok and _gap(arms, arm, q, q_other_park) >= min_gap]


def _gap(arms, arm, q, q_other):
    """Clearance between `arm` at joints q and the other arm at q_other (two-arm body model)."""
    return arms.gap(q_other, q) if arm == 1 else arms.gap(q, q_other)


def direct_ok_job(arms, q_now, arm, pts, z_pts, drops):
    """First sorting, before anything is measured: can `arm` grasp a thing at each table point with an upright hand and turn to one
    of the drop poses without a large joint change (six stand-in grasp headings)? -> [bool]."""
    out = []
    if not drops:
        return [False] * len(pts)
    QD = torch.stack([q for _, _, q in drops])
    for p in pts:
        grasps = [((float(p[0]), float(p[1]), float(z_pts)), hand_rot(a_, 0.0)) for a_ in np.linspace(0, math.pi, 6, endpoint=False)]
        sg = [q for q, ok in arms.solve_many(arm, grasps, q_now[arm], seeds=10, iters=50) if ok]
        out.append(any(float((QD - qg).abs().amax(-1).min()) < MAX_TURN for qg in sg))
    return out


def direct_plan_job(arms, q_now, arm, cands, drops, q_other_park, used=(), lift=0.05, pre_d=0.08, n_cands=8, n_combos=14, min_gap=0.06,
                    tilt_cost=0.003, table_clear=0.003):
    """The carrier's grasp and its leaning drop, planned together. Grasp: as grasp.plan_pick (candidate x hand lean x half turn of the
    hand; grasp, pre-grasp and lift on one IK branch), top grasps only. Drop: among the reachable drop poses the one with the least
    joint change from the LIFTED grasp, solved from those joints (so it is the same branch the hand will be on), at most MAX_TURN rad
    in any joint and clear of the parked other arm. The best grasp that has such a drop wins.
    -> None, or dict(g=Grasp with its one lean, flip, tilt, q_pre, pre, pos, R, drop (3,), Rd (3, 3) numpy, turn_rad, grasp_total)."""
    if not drops:
        return None
    cands = sorted([g for g in cands if not g.side and not G.similar(g, used)], key=lambda g: g.cost)[:n_cands]
    QD = torch.stack([q for _, _, q in drops])
    combos = []
    for g in cands:
        poses, meta = [], []
        for tilt in (g.tilts or G.TILTS):
            for flip in (0.0, math.pi):
                R = hand_rot(g.ang + flip, tilt)
                a = R[:, 0].numpy().astype(np.float64)
                pos = g.pos.copy()
                low = pos[2] + a[2] * G.TIP - 0.011 * abs(math.sin(tilt))
                need = TZ + min(table_clear, g.zt)
                if low < need:
                    pos[2] += need - low
                pre = pos - a * pre_d
                up = pos + np.array([0.0, 0.0, lift])
                meta.append((tilt, flip, R, pos, pre, up, len(poses)))
                poses += [(pos, R), (pre, R), (up, R)]
        sol = arms.solve_many(arm, poses, q_now[arm])
        for tilt, flip, R, pos, pre, up, k0 in meta:
            (q, ok), (qp, okp), (ql, okl) = sol[k0], sol[k0 + 1], sol[k0 + 2]
            if not (ok and okp and okl) or float((qp - q).abs().max()) > 1.2 or float((ql - q).abs().max()) > 1.2:
                continue
            move = float((qp - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
            total = g.cost + tilt_cost * abs(math.degrees(abs(tilt) - g.tilt_pref)) + 0.005 * move
            combos.append((total, g, tilt, flip, R, pos, pre, up, q, qp, ql))
    combos.sort(key=lambda c: c[0])
    best = None
    for total, g, tilt, flip, R, pos, pre, up, q, qp, ql in combos[:n_combos]:
        jd = (QD - ql).abs().amax(-1)
        order = torch.argsort(jd)[:6]
        # the drop poses nearest in joints, solved again from the lifted grasp's joints (the branch the hand is on)
        sol = arms.solve_many(arm, [(tuple(drops[int(j)][0]), drops[int(j)][1]) for j in order], ql, seeds=10, iters=50)
        opt = None
        for j, (qd, okd) in zip(order, sol):
            x, Rd, q0 = drops[int(j)]
            for qq in ((qd,) if okd else ()) + (q0,):
                t = float((qq - ql).abs().max())
                if t < MAX_TURN and _gap(arms, arm, qq, q_other_park) >= min_gap and (opt is None or t < opt[0]):
                    opt = (t, x, Rd)
        if opt is None:
            continue
        val = total + 0.01 * opt[0]
        if best is None or val < best["val"]:
            best = dict(val=val, g=dataclasses.replace(g, tilts=(tilt,)), flip=flip, tilt=tilt, q_pre=qp, pre=pre, pos=pos, R=R,
                        drop=np.asarray(opt[1], dtype=np.float64), Rd=opt[2].numpy().astype(np.float64), turn_rad=opt[0], grasp_total=total)
            if opt[0] < 1.0:
                break  # the best-ranked grasp with an easy turn: no need to look at worse grasps
    if best is not None:
        best["n_combos"] = len(combos)
    return best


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
    dx, dy = float(xy[0] - est.centre[0]), float(xy[1] - est.centre[1])
    return dataclasses.replace(est, points=est.points + np.array([dx, dy, 0.0]), centre=(float(xy[0]), float(xy[1])), views=[],
                               info=dict(est.info, relayed=True))


# ---------------------------------------------------------------------- the sub-scripts


def monitor(ctx, st):
    """Every step: have both hands been open since the last drop (the gate), did a carried thing slip out?"""
    while not st.done:
        g = [float(ctx.grip[0]), float(ctx.grip[1])]
        st.open_run = st.open_run + 1 if min(g) >= OPEN_READ else 0
        if st.open_run >= GATE_N:
            st.both_open = True
        for a in (0, 1):
            if st.carrying[a] is not None and st.slipped[a] is None:
                empty = g[a] < (EMPTY_READ if st.thin[a] else SLIP_READ)
                if empty:
                    st.slipped[a] = S.tcp_xy(ctx, a)
                    ctx.note("slipped while carrying", a, round(g[a], 3), np.round(st.slipped[a], 3).tolist())
        yield
    return None


def _at_wide(ctx, arm, tol=0.06):
    return float((ctx.q[arm] - ctx.shell.q_wide[arm]).abs().max()) < tol


def _let_go(ctx, st, held, it, how=""):
    """Open the hand over the container; the thing counts as put in from here (the next grasp may start once both hands have been
    open); then rise."""
    a = held.arm
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    st.carrying[a] = None
    st.n_in += 1
    st.both_open, st.open_run = False, 0
    st.drop_t.append(ctx.t)
    it.status = "in"
    ctx.note("in", it.k, "n_in", st.n_in, how)
    yield from ctx.steps(2)
    p, R = ctx.arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(ctx.arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.055]), R, 1.0, 0.012, cap=18, what="rise")}, "rise")


def _carry(ctx, st, held, target, carry_bottom, release_bottom, let_go=True, **kw):
    """transport with the slip watch on; let_go=False: stop above the release point, still holding. -> where it slipped (xy) or None."""
    a = held.arm
    st.thin[a] = held.plan.g.cw <= 0.012
    st.carrying[a], st.slipped[a] = held.reading, None
    yield from S.transport(ctx, held, target, carry_bottom, release_bottom, v=V_CARRY, v_down=V_DOWN, let_go=let_go, **kw)
    if let_go:
        st.carrying[a] = None
    if st.slipped[a] is None and getattr(held, "lost", False):  # skills.transport stops and opens when the reading falls to empty
        st.slipped[a] = S.tcp_xy(ctx, a)
    if st.slipped[a] is not None:
        st.carrying[a] = None
    return st.slipped[a]


def _clear_view(ctx, st, arm, max_steps=45):
    """Ask the other arm out of the head camera's view of the table (it leaves a waiting place above its next thing; it does not
    interrupt a carry) and wait until it is back at its observation pose, or carrying, or max_steps have passed."""
    o = 1 - arm
    st.view_req = arm
    for _ in range(max_steps):
        if _at_wide(ctx, o) or st.carrying[o] is not None:
            break
        yield


def _find_again(ctx, st, it, arm):
    """The thing was lost (slipped, or a grasp knocked it): the arm backs off, the head camera looks, the thing that looks like it
    (not inside a container) is the one. -> Found or None."""
    yield from S.retreat(ctx, arm)
    yield from _clear_view(ctx, st, arm)
    found = yield from S.see(ctx, PROMPTS, threshold=0.3)
    st.view_req = None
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
    """Who takes a thing that the planned way did not work for (found again somewhere else, or no straight put from its grasp): the
    dropper where it lies if it can take it to the container from there (upright or leaning hand); else the carrier by a relay spot
    (the carrier's loop picks it up); else the dropper tries anyway."""
    D, C, cont = st.dropper, st.carrier, st.cont
    it.xy = np.asarray(it.found.xy[:2], dtype=np.float64)
    it.direct = None
    g, gd, _ = yield from ctx.call(reach_job, ctx.arms, ctx.q.clone(), it.xy[None], TZ + 0.03, cont["centre"], cont["top"] + 0.12, LEANING, pool="cpu")
    if gd[D, 0] or not g[C, 0]:
        it.relay, it.status = False, "lost"
        ctx.note("route: dropper", it.k)
        return
    avoid = [x.xy for x in st.items if x is not it and x.status not in ("in",)] + [x.spot for x in st.items if x.spot is not None and x is not it]
    spot = yield from ctx.call(spot_job, ctx.arms, ctx.q.clone(), C, D, avoid, cont["centre"], cont["top"] + 0.12, 0.5 * cont["size"][0], TZ + 0.03, it.xy, pool="cpu")
    if spot is None:
        it.relay, it.status = False, "lost"
        ctx.note("route: dropper (no relay spot)", it.k)
        return
    it.relay, it.spot, it.est, it.status = True, spot, None, "todo"
    ctx.note("relay again", it.k, np.round(it.xy, 3).tolist(), "spot", np.round(spot, 3).tolist())


def _measure(ctx, st, it, arm):
    """The wrist looks at one thing (the arm holds the middle while it works there). -> Estimate or None."""
    mid = (it.xy[0] > -MID_X) if arm == st.dropper else (it.xy[0] < MID_X)
    if mid:
        yield from S.claim(ctx, arm, "middle")
    est = yield from S.inspect(ctx, it.found, PROMPTS, looks=LOOKS, arm=arm, only_arm=True, v=V_LOOK)
    if mid:
        ctx.ws.release(arm, "middle")
    return est


def _ahead(ctx, st, D, cur):
    """While the dropper has nothing to put in: measure the next thing it will take where it lies. -> whether it measured one."""
    k = st.items.index(cur)
    for j in st.items[k + 1:]:
        if not j.relay and j.direct is None and j.est is None and j.status == "todo":
            mid = j.xy[0] > -MID_X
            if mid and not ctx.ws.claim(D, "middle"):
                return False
            j.est = yield from S.inspect(ctx, j.found, PROMPTS, looks=LOOKS, arm=D, only_arm=True, v=V_LOOK)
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
        got_in = it.status == "in"
        while it.tries < 4 and not got_in:
            if it.direct is not None and it.status != "lost":
                # the carrier puts this one in. Measure a later thing of mine while the carrier is still getting ready, then out of
                # its way at the observation pose, holding still, until it is done and back on its side.
                if SWITCH["ahead"] and not st.hover[st.carrier] and st.carrying[st.carrier] is None:
                    yield from _ahead(ctx, st, D, it)
                yield from S.retreat(ctx, D)
                st.parked = True
                while it.direct is not None and it.status not in ("in", "failed", "lost"):
                    yield
                yield from S.wait_until(ctx, lambda: st.c_clear, max_steps=80)
                st.parked = False
                if it.status == "in":
                    got_in = True
                    break
                if it.status == "failed":
                    break
                continue  # handed back: by a relay, or to me where it lies
            if it.relay and it.status != "lost":
                while it.status not in ("at_spot", "failed") and it.relay:  # waiting for the other arm: measure a later thing meanwhile
                    did = yield from _ahead(ctx, st, D, it)
                    if not did:
                        yield
                if it.status == "failed":
                    break
                if not it.relay:
                    continue
            it.tries += 1
            mid = (it.spot if (it.relay and it.status != "lost") else it.xy)[0] > -MID_X
            if mid:
                yield from S.claim(ctx, D, "middle")
            if it.relay and it.status != "lost":
                est, info = yield from S.track_estimate(ctx, it.est, D, PROMPTS)
                ctx.note("relayed look", it.k, info)
            else:
                if it.est is None:
                    it.est = yield from S.inspect(ctx, it.found, PROMPTS, looks=LOOKS, arm=D, only_arm=True, v=V_LOOK)
                est = it.est
            if est is None or not est.ok:
                f = yield from _find_again(ctx, st, it, D)
                ctx.ws.release(D, "middle")
                if f is None:
                    break
                it.found, it.est = f, None
                yield from _route(ctx, st, it)
                continue
            target = st.drop_xy(st.n_in)
            carry, rel = cont["top"] + 0.05, cont["top"] + 0.012
            ref = np.array(est.centre)
            # the gate: the previous thing is in and both hands have been open since (the hand narrows on its way down to the grasp)
            yield from S.wait_until(ctx, lambda: st.both_open)
            lift = float(np.clip(carry - TZ, 0.05, 0.16)) if SWITCH["lift_to_carry"] else 0.05
            held = yield from S.pick(ctx, est, arm=D, only_arm=True, lift=lift, retries=1, relook=PROMPTS, reach=_reach(target, ref, carry, rel), v_move=V_MOVE)
            if held is None:
                f = yield from _find_again(ctx, st, it, D)
                ctx.ws.release(D, "middle")
                if f is None:
                    break
                it.found, it.est = f, None
                yield from _route(ctx, st, it)
                continue
            yield from S.claim(ctx, D, "basket")
            slip = yield from _carry(ctx, st, held, target, carry, rel, let_go=not SWITCH["early_gate"])
            ctx.ws.release(D, "middle")
            if slip is not None and not _over(cont, slip):
                ctx.ws.release(D, "basket")
                f = yield from _find_again(ctx, st, it, D)
                if f is None:
                    break
                it.found, it.est = f, None
                yield from _route(ctx, st, it)
                continue
            if slip is None and SWITCH["early_gate"]:
                yield from _let_go(ctx, st, held, it)
            else:
                st.n_in += 1
                st.both_open, st.open_run = False, 0
                st.drop_t.append(ctx.t)
                it.status = "in"
                ctx.note("in", it.k, "n_in", st.n_in, "slip_over_container" if slip is not None else "")
            ctx.ws.release(D, "basket")
            got_in = True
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
    """Serves, in the order the things are wanted, every thing that needs this arm: straight puts and relays (also things the dropper
    hands back: found out of its reach)."""
    C = st.carrier
    while not st.done:
        it = next((x for x in st.items if (x.relay or x.direct is not None) and x.status == "todo"), None)
        if it is None:
            if not _at_wide(ctx, C):
                yield from S.retreat(ctx, C)
            st.hover[C] = False
            yield
            continue
        if it.relay:
            yield from _relay(ctx, st, it)
        else:
            yield from _put_in_direct(ctx, st, it)
    st.hover[C] = False
    yield from S.retreat(ctx, C)
    return None


def _relay(ctx, st, it):
    C = st.carrier
    it.status = "relaying"
    ok = False
    for _ in range(3):
        if st.done:
            break
        if it.xy[0] < MID_X:
            yield from S.claim(ctx, C, "middle")
        est = yield from S.inspect(ctx, it.found, PROMPTS, looks=LOOKS, arm=C, only_arm=True, v=V_LOOK)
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
            it.xy = np.asarray(f.xy[:2], dtype=np.float64)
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
            it.xy = np.asarray(f.xy[:2], dtype=np.float64)
            continue
        it.est = moved(est, spot)
        it.status, ok = "at_spot", True
        ctx.note("at spot", it.k, np.round(spot, 3).tolist())
        break
    if not ok:
        it.status = "failed"
        ctx.note("relay failed", it.k)


def _put_in_direct(ctx, st, it):
    """The carrier puts one thing straight into the container: measure it and plan the grasp with its leaning drop (any time), wait
    above it with an open hand, and when its turn comes (every earlier thing in, both hands open since) grasp it, wait for the dropper
    to be parked, carry it while turning the hand to the drop rotation, let go over the container's near side. An earlier thing that
    comes to need this arm meanwhile is served first. On failure once more from a new look; then the thing goes by the other ways
    (relay, or the dropper where it lies)."""
    C, D = st.carrier, st.dropper
    k = st.items.index(it)

    def earlier():  # an earlier thing was handed to this arm
        return any((x.relay or x.direct is not None) and x.status == "todo" for x in st.items[:k])

    def turn():
        return all(x.status == "in" for x in st.items[:k]) and st.both_open

    def give_back(why):
        ctx.note("straight put given up", it.k, why)
        st.hover[C] = False

    # 1. measure, plan
    if it.est is None:
        it.est = yield from _measure(ctx, st, it, C)
        if it.est is None or not it.est.ok:
            it.est = None
            give_back("no estimate")
            it.direct, it.status = None, "lost"
            return
    cands = yield from ctx.call(G.candidates, it.est, pool="cpu")
    lift = 0.12 if SWITCH["lift_to_carry"] else 0.05
    plan = yield from ctx.call(direct_plan_job, ctx.arms, ctx.q.clone(), C, cands, st.drops, ctx.shell.q_wide[D], (), lift, pool="cpu")
    if plan is None:
        give_back("no grasp with a drop")
        yield from _route(ctx, st, it)
        return
    ctx.note("direct plan", it.k, {"turn_rad": round(plan["turn_rad"], 2), "tilt_deg": round(math.degrees(plan["tilt"]), 1), "combos": plan["n_combos"],
                                   "drop": np.round(plan["drop"], 3).tolist()})
    # 2. wait for the turn: above the thing with an open hand when it lies outside the middle, else back at the observation pose
    #    (first measure the thing after it, if that is a straight put of this arm too: it would otherwise be measured while everything waits)
    side = it.xy[0] >= MID_X if C == 1 else it.xy[0] <= -MID_X
    nxt = st.items[k + 1] if k + 1 < len(st.items) else None
    while not (turn() or st.done):
        if earlier():
            st.hover[C] = False
            return  # (the estimate is kept)
        if st.view_req is not None and st.view_req != C and st.hover[C]:
            st.hover[C] = False
            yield from S.retreat(ctx, C)
        if SWITCH["ahead"] and nxt is not None and nxt.direct is not None and not nxt.relay and nxt.status == "todo" and nxt.est is None and st.view_req is None:
            st.hover[C] = False
            e = yield from _measure(ctx, st, nxt, C)
            nxt.est = e if (e is not None and e.ok) else None
            ctx.note("measured ahead", nxt.k, nxt.est is not None)
            nxt = None
            continue
        if SWITCH["hover"] and side and not st.hover[C] and st.view_req is None:
            yield from ctx.run({C: safe_joint_move(ctx.arms, C, ctx.q[C], plan["q_pre"], 1.0, via=ctx.shell.q_wide[C], v=V_MOVE, tol=0.02, cap=70, what="hover")}, "hover")
            st.hover[C] = True
            continue
        if not side and not _at_wide(ctx, C):
            yield from S.retreat(ctx, C)
            continue
        yield
    if st.done:
        st.hover[C] = False
        return
    # 3. grasp (this very plan), then carry once the dropper is parked
    it.status = "relaying"
    it.c_tries += 1
    st.c_clear = False
    if not side:
        yield from S.claim(ctx, C, "middle")
    if float((ctx.q[C] - plan["q_pre"]).abs().max()) > 0.03:  # to the planned pre-grasp first: the grasp is then solved from these joints
        yield from ctx.run({C: safe_joint_move(ctx.arms, C, ctx.q[C], plan["q_pre"], 1.0, via=ctx.shell.q_wide[C], v=V_MOVE, tol=0.02, cap=70, what="to_plan_pre")}, "to_plan_pre")
    yield from S.wait_until(ctx, lambda: st.both_open)
    held = yield from S.pick(ctx, it.est, arm=C, only_arm=True, lift=lift, retries=0, cands=[plan["g"]], flips=(plan["flip"],), v_move=V_MOVE)
    st.hover[C] = False
    slip = None
    if held is not None:
        yield from S.wait_until(ctx, lambda: st.parked or st.done, max_steps=150)
        yield from S.claim(ctx, C, "middle")
        yield from S.claim(ctx, C, "basket")
        drop, Rd = plan["drop"], plan["Rd"]
        over = drop + np.array([0.0, 0.0, 0.04])
        Rg = np.asarray(held.plan.R.cpu().numpy() if hasattr(held.plan.R, "cpu") else held.plan.R, dtype=np.float64)
        off = held.plan.pos[:2] - np.asarray(held.est.centre, dtype=np.float64)  # the TCP's offset from the thing's centre when grasped
        h0 = held.plan.pos[2] - held.est.table_z  # the TCP's height above the thing's bottom when grasped
        slip = yield from _carry(ctx, st, held, drop[:2] - off, over[2] - h0, drop[2] - h0, let_go=False, turn=Rd @ Rg.T)
        if slip is None or _over(st.cont, slip):
            if slip is None:
                yield from _let_go(ctx, st, held, it, "by the carrier, straight")
            else:
                st.n_in += 1
                st.both_open, st.open_run = False, 0
                st.drop_t.append(ctx.t)
                it.status = "in"
                ctx.note("in", it.k, "n_in", st.n_in, "by the carrier, straight", "slip_over_container")
            yield from S.retreat(ctx, C)
            ctx.ws.release(C, "middle")
            ctx.ws.release(C, "basket")
            st.c_clear = True
            return
    # failed: the grasp closed on nothing / the thing slipped out on the way and lies on the table
    ctx.ws.release(C, "middle")
    ctx.ws.release(C, "basket")
    f = yield from _find_again(ctx, st, it, C)
    st.c_clear = True
    if f is None:
        it.direct, it.status = None, "failed"
        ctx.note("straight put: thing not found again", it.k)
        return
    it.found, it.est = f, None
    it.xy = np.asarray(f.xy[:2], dtype=np.float64)
    if it.c_tries < 2:
        g, _, _ = yield from ctx.call(reach_job, ctx.arms, ctx.q.clone(), it.xy[None], TZ + 0.03, st.cont["centre"], st.cont["top"] + 0.12, UPRIGHT, pool="cpu")
        if g[C, 0]:
            it.status = "todo"  # once more, from a new look (the carrier's loop comes back to it)
            ctx.note("straight put again", it.k, np.round(it.xy, 3).tolist())
            return
    give_back("failed twice / out of upright reach")
    yield from _route(ctx, st, it)


def run(ctx, st):
    """Both arms side by side until the dropper is done (or gives up)."""
    out = yield from ctx.parallel(dropper(ctx, st), carrier(ctx, st), monitor(ctx, st))
    return out[0]
