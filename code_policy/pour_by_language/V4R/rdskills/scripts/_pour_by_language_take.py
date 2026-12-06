"""How to take a bottle that is to be poured, where to tip it and how to leave it (pour_by_language helper, V2R).

plan_tip        rdskills.pour_among.plan_tip (the hand level, rolling about its own pointing direction; a height map of the other
                things under the bottle and the hand) with three changes:
                  * a cost for height: a tipping start that has to be reached high above the table (because the bottle would stand
                    over a tall neighbour there, or because the straight carry to it passes one) costs `lift_w` per metre the hand
                    has to rise above where the grasp lifted it. V1R ranked the directions by the hand's turn alone and poured a
                    bottle from the far side of the row from 20 cm up beside the middle bottle (40 more steps up and down, and the
                    other arm had to wait for the whole pour); standing in front of the row, tipping along it, needs no rise.
                  * the 3D distance check allows `slack` under `margin`: the height map already lifts the bottle exactly `margin`
                    over what is under it, so the old "distance < margin" test passed or failed on tenths of a millimetre (the same
                    layout planned in one run and had "no tip plan" in the next).
                  * a direction whose neck would touch the target's rim is tried with the mouth a little higher, each direction
                    for itself (not only when no direction at all is left).
mouth_and_body  the held bottle for the planner as rings of points on its measured surface (the hull's points thinned to every n-th
                miss the edge of its base by up to a centimetre: a bowl under it was swept aside).
plan_take_and_tip  (grasp height, hand pitch) options in turn (as pour_among.plan_take_and_tip), each with plan_tip from its lift pose.
bodies_gap      how near two arms' body models (with what they hold) come over two sets of poses: whether one arm may work while the
                other pours.
tip             pour_among.tip; waits longer at the pouring angle if the gripper reading shows the bottle turned in the fingers.
put_back        pour_among.put_back with the hand leaving in one move (back along the fingers and up at once).

Category priors only (a filled bottle's centre of mass about a third of the way up; its opening at the top of its axis); every size and
position comes from the perceived shape.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib, grasp as G, jobs as J
from .. import pour_among as PP
from ..motion import Grip, Hold, Line, Path, densify

TZ = calib.TABLE_Z
UP = np.array([0.0, 0.0, 1.0])
# (grasp height as a share of the bottle's height, hand pitch): near a filled bottle's centre of mass first (level hand: the most
# roll left), then the same height with the hand pitched 15 deg down (its back then clears a bowl standing in front of the bottle),
# last higher up with a level hand. A bottle pinched above its centre of mass turns in the fingers when it lies level on the way
# over (held-out trace: the hand at 148 deg, the bottle at 125 deg, a fifth of the liquid left in it).
OPTIONS = ((0.35, 0.0), (0.35, math.radians(15.0)), (0.45, 0.0))


def plan_tip(arms, arm, q_now, R_now, mouth_h, body_h, rim, rim_r, angle=math.radians(148.0), settle=math.radians(110.0), fast=math.radians(6.0),
             slow=math.radians(2.5), start=0.128, back=0.018, up=0.02, bottom_clear=0.024, n_dirs=16, lim=0.11, lim_back=0.17, back_stride=3,
             table_clear=0.015, obstacles=None, target_pts=None, margin=0.012, side=None, side_w=1.0, high_ok=0.045, slack=0.003,
             lift_cost=None, guard=None, guard_margin=0.03, early=0.008, early_to=math.radians(60.0), extras=(0.0, 0.012, 0.03, 0.05),
             extra_w=4.0):
    # [src:hand-set] Use the empty-return joint slew used for moving to a grasp.
    """Where and how to tip a held upright container over a target's mouth: pour_among.plan_tip's geometry and checks (see there).
    lift_cost(stand_xy, start_z) -> a cost for how high the hand must rise to get to that start (added to the direction's cost).
    early: more height (m) over the other things for the container while it is tipped less than `early_to`: its base swings sideways
    then, a centimetre above what it stood over (measured heights are a few mm off, the arm lags a little in the fast turn).
    extras: how much higher than `up` over the rim the mouth may end (tried in turn for each direction whose neck would touch the
    rim; `extra_w` cost per metre).
    guard: (points (K, 3), radii (K,)) of something that is not on the table and must be kept `guard_margin` away from by the
    container and the hand through the whole tipping: the other arm where it waits (kin.Arms.body at its observation pose).
    -> TipPlan or None (plan_tip.why: what stopped each direction)."""
    R0 = PP._np(R_now)
    mouth_h, body_h, rim = np.asarray(mouth_h, dtype=np.float64), np.asarray(body_h, dtype=np.float64), np.asarray(rim, dtype=np.float64)
    if len(body_h) > 600:
        body_h = body_h[:: len(body_h) // 600]
    body_c = body_h  # for the clearance test: all of them (surface points from mouth_and_body: a few hundred)
    obst = np.zeros((0, 3)) if obstacles is None or len(obstacles) == 0 else np.asarray(obstacles, dtype=np.float64)
    tgt = np.zeros((0, 3)) if target_pts is None or len(target_pts) == 0 else np.asarray(target_pts, dtype=np.float64)
    if len(obst) > 900:
        obst = obst[:: len(obst) // 900]
    if len(tgt) > 600:
        tgt = tgt[:: len(tgt) // 600]
    hand_obst = np.concatenate((obst, tgt)) if len(tgt) else obst
    body_map, hand_map = PP.TopMap(obst), PP.TopMap(hand_obst)
    q_now = torch.as_tensor(q_now, dtype=torch.float32)
    ax = R0[:, 0]
    yaw_now = math.atan2(ax[1], ax[0])
    length = float((body_h @ R0.T)[:, 2].max() - (body_h @ R0.T)[:, 2].min())
    c_h = np.array([float(np.mean(body_h[:, 0])), float(np.mean(body_h[:, 1])), float(np.mean(body_h[:, 2]))])  # body middle, hand frame
    thetas = PP.tip_angles(angle, settle, fast, slow)
    coarse = sorted(set(list(range(0, len(thetas), 4)) + [len(thetas) - 1]))
    coarse_all = sorted(set(list(range(0, len(thetas), 2)) + [len(thetas) - 1]))
    why = {}
    hand_p = arms.hand_pts.cpu().numpy().astype(np.float64)
    hand_r = arms.hand_rad.cpu().numpy().astype(np.float64)
    side = None if side is None else np.asarray(side, dtype=np.float64)[:2] / max(1e-9, float(np.linalg.norm(side)))

    def bump(key):
        why[key] = why.get(key, 0) + 1

    def near(i, pts, Rths):  # smallest clearance of the container and of the hand to the other things at tipping step i
        Pw = pts[i] + body_c @ Rths[i].T
        Hw = pts[i] + hand_p @ Rths[i].T
        dc = PP._min_dist(Pw, obst)
        if len(hand_obst):
            d = torch.cdist(torch.as_tensor(Hw, dtype=torch.float32), torch.as_tensor(hand_obst, dtype=torch.float32)).min(1).values.numpy() - hand_r
            dh = float(d.min())
        else:
            dh = math.inf
        return min(dc, dh)

    g_pts = None if guard is None else torch.as_tensor(np.asarray(guard[0], dtype=np.float32).reshape(-1, 3))
    g_rad = None if guard is None else torch.as_tensor(np.asarray(guard[1], dtype=np.float32).reshape(-1))

    def off_guard(i, pts, Rths):  # smallest distance of the container and of the hand to the guarded body at tipping step i
        if g_pts is None or len(g_pts) == 0:
            return math.inf
        Pw = torch.as_tensor(pts[i] + body_c @ Rths[i].T, dtype=torch.float32)
        Hw = torch.as_tensor(pts[i] + hand_p @ Rths[i].T, dtype=torch.float32)
        dc = float((torch.cdist(Pw, g_pts) - g_rad[None, :]).min())
        dh = float((torch.cdist(Hw, g_pts) - g_rad[None, :] - torch.as_tensor(hand_r, dtype=torch.float32)[:, None]).min())
        return min(dc, dh)

    # every direction x hand side, each with the mouth as low over the rim as the container's neck allows (`extras`: a direction
    # whose neck would touch the rim is tried again with the mouth a little higher; pour_among raised it for all directions only
    # when no direction at all was left, so one arm's pours from the far side kept the 20 cm rise although standing in front of
    # the row was free with the mouth 12 mm higher)
    cands = []
    for k in range(n_dirs):
        phi = 2.0 * math.pi * k / n_dirs
        p = np.array([math.cos(phi), math.sin(phi), 0.0])
        for s in (1.0, -1.0):
            a = s * np.cross(UP, p)  # the level direction the hand points along: rolling about it tips the top towards p
            psi = (math.atan2(a[1], a[0]) - yaw_now + math.pi) % (2.0 * math.pi) - math.pi
            Rs = PP._rot(UP, psi) @ R0
            Rths = [PP._rot(a, s * th) @ Rs for th in thetas]
            lows = [float((body_h @ Rth.T)[:, 2].min() - (Rth @ mouth_h)[2]) for Rth in Rths]
            hlow = [float(((hand_p @ Rth.T)[:, 2] - hand_r).min() - (Rth @ mouth_h)[2]) for Rth in Rths]
            M0 = np.array([rim[0] - start * p[0], rim[1] - start * p[1], TZ + bottom_clear + length])
            for extra in extras:
                F = np.array([rim[0] - back * p[0], rim[1] - back * p[1], rim[2] + up + extra])
                Ms = [M0 + (F - M0) * min(1.0, th / settle) for th in thetas]
                zs = [max(M[2], TZ + table_clear + 0.004 - lo, TZ + 0.012 - hl) for M, lo, hl in zip(Ms, lows, hlow)]
                # over the other things: every point of the container and of the hand stays `margin` above what is under it
                for i in coarse_all:
                    Rth = Rths[i]
                    m_rel = Rth @ mouth_h
                    base = np.array([Ms[i][0], Ms[i][1]]) - m_rel[:2]
                    if not body_map.empty:
                        Bw = body_c @ Rth.T
                        tops = body_map.at(base + Bw[:, :2], 0.004)
                        # the first part of the turn sweeps the container's base sideways just over what it stands above
                        m_body = margin + (early if thetas[i] < early_to else 0.0)
                        need = float(np.max(tops + m_body - Bw[:, 2] + m_rel[2])) if np.isfinite(tops).any() else -np.inf
                        zs[i] = max(zs[i], need)
                    if not hand_map.empty:
                        Hw = hand_p @ Rth.T
                        tops = hand_map.at(base + Hw[:, :2], 0.01)
                        need = float(np.max(tops + margin + hand_r - Hw[:, 2] + m_rel[2])) if np.isfinite(tops).any() else -np.inf
                        zs[i] = max(zs[i], need)
                for i in range(len(zs) - 2, -1, -1):
                    zs[i] = max(zs[i], zs[i + 1])
                if zs[-1] > F[2] + high_ok:
                    bump("mouth ends too high")
                    break
                pts = [np.array([Ms[i][0], Ms[i][1], zs[i]]) - Rths[i] @ mouth_h for i in range(len(thetas))]
                rim_hit = False
                for i in coarse:
                    Pw = pts[i] + body_h @ Rths[i].T
                    close = np.linalg.norm(Pw[:, :2] - rim[:2], axis=1) < rim_r + 0.012
                    if close.any() and float(Pw[close, 2].min()) < rim[2] + 0.004:
                        rim_hit = True
                        break
                if rim_hit:
                    bump("container at the target's rim")
                    continue  # the same direction with the mouth higher
                p0 = np.array([M0[0], M0[1], max(M0[2], zs[0])]) - Rs @ mouth_h
                clear_min = min(min(near(i, pts, Rths) for i in coarse), PP._min_dist(p0 + body_h @ Rs.T, obst))
                if clear_min < margin - slack:
                    bump("near another thing")
                    break
                if min(off_guard(i, pts, Rths) for i in coarse) < guard_margin:
                    bump("near the waiting arm")
                    break
                stand = p0 + Rs @ c_h
                cost = abs(psi) + 0.5 * max(0.0, 0.04 - clear_min) / 0.04 + extra_w * extra
                if side is not None:
                    cost += side_w * max(0.0, -float((stand[:2] - rim[:2]) @ side)) / 0.128
                if lift_cost is not None:
                    cost += float(lift_cost(stand[:2], float(p0[2])))
                cands.append([cost, phi, s, psi, Rs, p0, None, pts, Rths, zs, clear_min, stand, extra])
                break
    # the start of each (IK nearest the arm's joints now), then the whole tipping in coarse steps, all directions in one batch
    live = []
    for c in cands:
        q, ok = arms.solve(arm, tuple(c[5]), torch.tensor(c[4], dtype=torch.float32), q_now, seeds=16, iters=50)
        if ok:
            c[6] = q
            c[0] += float((q - q_now).abs().max())
            live.append(c)
        else:
            bump("start out of reach")
    if live:
        Q = torch.stack([c[6] for c in live])
        alive = torch.ones(len(live), dtype=torch.bool)
        for i in coarse:
            Q, okb = PP._ik(arms, arm, Q, [c[7][i] for c in live], [c[8][i] for c in live], iters=60)
            for j in range(len(live)):
                if alive[j] and not bool(okb[j]):
                    bump("tip out of reach at %d deg" % (10 * int(math.degrees(thetas[i]) / 10)))
            alive &= okb
        live = [c for c, a in zip(live, alive.tolist()) if a]
    live.sort(key=lambda c: c[0])
    best = live[:6]
    if best:  # the full tipping path, one IK per control step, for the best few at once
        Q = torch.stack([c[6] for c in best])
        trajs = [[] for _ in best]
        alive = torch.ones(len(best), dtype=torch.bool)
        for i in range(len(thetas)):
            Qn, okb = PP._ik(arms, arm, Q, [c[7][i] for c in best], [c[8][i] for c in best], iters=30)
            jump = (Qn - Q).abs().amax(-1) > 0.35
            for j in range(len(best)):
                if alive[j] and (not bool(okb[j]) or bool(jump[j])):
                    bump("tip not followable at %d deg" % (10 * int(math.degrees(thetas[i]) / 10)))
            alive &= okb & ~jump
            Q = Qn
            for j in range(len(best)):
                trajs[j].append(Qn[j].clone())
        body_obst = hand_obst if len(hand_obst) else None
        for j, c in enumerate(best):
            if not bool(alive[j]):
                continue
            cost, phi, s, psi, Rs, p0, q_start, pts, Rths, zs, clear_min, stand, extra = c
            traj = trajs[j]
            if not bool(arms.clear(arm, torch.stack(traj[::4] + [traj[-1]]), table_margin=0.005, static=True, obstacles=body_obst, obstacle_margin=0.008).all()):
                bump("arm not clear")
                continue
            if g_pts is not None and len(g_pts):  # the whole arm (hand and links), not only the hand, against the waiting arm
                Pb, rb = arms.body(arm, torch.stack(traj[::4] + [traj[-1]]))
                if float((torch.cdist(Pb.cpu(), g_pts.expand(Pb.shape[0], -1, -1)) - rb.cpu()[None, :, None] - g_rad[None, None, :]).min()) < guard_margin:
                    bump("arm near the waiting arm")
                    continue
            plan_tip.why = why
            back_pts = traj[-1::-back_stride][1:] + [q_start]
            return PP.TipPlan(arm, q_start, p0, Rs, densify(q_start, traj, lim), densify(traj[-1], back_pts, lim_back),
                              {"dir_deg": round(math.degrees(phi), 1), "side": s, "yaw_deg": round(math.degrees(psi), 1), "steps": len(traj), "up": round(up + extra, 3),
                               "mouth_end_up": round(zs[-1] - rim[2], 3), "start": np.round(p0, 3).tolist(), "clear_mm": round(1000 * clear_min, 1),
                               "cost": round(cost, 3), "hand_xy": [np.round(pts[i][:2], 4).tolist() for i in (0, len(pts) // 2, len(pts) - 1)],
                               "why": dict(why)},
                              stand[:2].copy(), np.asarray(pts[-1], dtype=np.float64)[:2].copy())
    plan_tip.why = why
    return None


def mouth_and_body(plan, est, n_ring=16, n_base=28):
    """The container's mouth (top of its measured axis) and points ON ITS SURFACE, in the hand frame of a pick plan: a ring of points
    on each centimetre circle of its measured profile (pour_among.profile_of), a denser ring at its base and one at its top.
    pour_among.mouth_and_body hands the planner the hull's points, of which it keeps every n-th (about 200 for a whole bottle,
    2 cm apart): the lowest edge of the base, the part that dips as the tipping begins, is then missing by up to a centimetre,
    and a bottle carried 12 mm above a bowl's rim swept the bowl aside (held-out, 25 mm at the start of the tipping)."""
    R0 = PP._np(plan.R)
    pos0 = np.asarray(plan.pos, dtype=np.float64)
    c = plan.g.pos  # on the measured axis
    mouth = np.array([c[0], c[1], est.table_z + est.height])
    prof = PP.profile_of(est)
    if not prof:
        return PP.mouth_and_body(plan, est)
    rings = []
    for k, (z0, z1, cc, r) in enumerate(prof):
        n = n_base if k == 0 else n_ring
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False) + (0.5 * math.pi / n if k % 2 else 0.0)
        rings.append(np.stack([cc[0] + r * np.cos(ang), cc[1] + r * np.sin(ang), np.full(n, est.table_z + z0)], 1))
    z0, z1, cc, r = prof[-1]
    ang = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    rings.append(np.stack([cc[0] + r * np.cos(ang), cc[1] + r * np.sin(ang), np.full(n_ring, est.table_z + z1)], 1))
    z0, z1, cc, r = prof[0]  # the base itself (a few points inside its edge)
    rings.append(np.array([[cc[0], cc[1], est.table_z + z0]] + [[cc[0] + 0.5 * r * math.cos(a), cc[1] + 0.5 * r * math.sin(a), est.table_z + z0]
                                                             for a in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)]))
    P = np.concatenate(rings)
    return R0.T @ (mouth - pos0), (P - pos0) @ R0


def plan_take_and_tip(arms, arm, q_now, est, rim, rim_r, things=(), pick_obstacles=None, tip_obstacles=None, target_pts=None, side=None, cam=None,
                      other_mask=None, options=OPTIONS, lift=0.03, lift_w=10.0, **kw):
    """A side grasp of the container and a tipping plan from it, chosen together (pour_among.plan_take_and_tip): the (height, hand
    pitch) `options` in turn, each with the best reachable grasp (grasp.plan_pick, as skills.pick will plan it) and plan_tip from its
    lift pose, the tipping ranked with the height the hand has to rise to (plan_tip's lift_cost): things [(xy, radius, height)] are
    what stands on the table (jobs.carry_bottom's format).
    -> (PickPlan, TipPlan or None, info); (None, None, info) if nothing can be grasped; info[-1] is (option, "ok", ...) for the
    option taken. Runs in a worker thread."""
    info, first = [], None
    for frac, pitch in options:
        tag = (frac, round(math.degrees(pitch)))
        cands, ginfo = PP.side_grasps(est, frac=frac)
        if not cands:
            info.append((tag, "no side grasp", ginfo))
            continue
        for g in cands:
            g.tilts = (pitch,)
        pp = G.plan_pick(arms, cands, q_now, (arm,), lift=lift, cam=cam, other_mask=other_mask, obstacles=pick_obstacles, compare_arms=False)
        if pp is None:
            info.append((tag, "no reachable grasp", ginfo))
            continue
        first = first or pp
        mouth_h, body_h = mouth_and_body(pp, est)
        pos = np.asarray(pp.pos, dtype=np.float64)
        z_lift = float(pos[2]) + lift
        tcp_over_bottom = float(pos[2]) - float(est.points[:, 2].min())  # upright: the TCP above the container's lowest point
        a_xy, r_held = np.asarray(pp.g.pos[:2], dtype=np.float64), 0.5 * float(pp.g.cw)

        def lift_cost(stand_xy, start_z, a_xy=a_xy, r_held=r_held, tcp_over_bottom=tcp_over_bottom, z_lift=z_lift):
            z_carry = J.carry_bottom(things, a_xy, stand_xy, r_held) + tcp_over_bottom
            return lift_w * max(0.0, max(start_z, z_carry) - z_lift)

        pl = plan_tip(arms, arm, pp.q_lift, pp.R, mouth_h, body_h, rim, rim_r, obstacles=tip_obstacles, target_pts=target_pts, side=side,
                      lift_cost=lift_cost, **kw)
        if pl is not None:
            info.append((tag, "ok", ginfo))
            return pp, pl, info
        info.append((tag, "no tip", dict(getattr(plan_tip, "why", {}) or {})))
    return first, None, info


def bodies_gap(arms, arm_a, Qa, held_a, arm_b, Qb, held_b):
    """Smallest distance (m) between arm_a's body model at any of the joint poses Qa and arm_b's at any of Qb (kin.Arms.body: hand,
    wrist camera, links from the elbow on; radii subtracted), each with what its hand holds (points in its hand frame, or None).
    kin.Arms.gap compares one pose with one pose and knows nothing of a held bottle, which reaches 15-20 cm beyond the hand."""
    def cloud(arm, Q, held):
        Q = torch.stack([torch.as_tensor(q, dtype=torch.float32) for q in Q])
        P, rad = arms.body(arm, Q)
        P, rad = P.cpu().reshape(-1, 3), rad.cpu().repeat(len(Q))
        if held is not None and len(held):
            Pt, Rt, _ = arms.fk_batch(arm, Q)
            H = torch.as_tensor(np.asarray(held, dtype=np.float32))
            W = (Pt.cpu()[:, None, :] + H @ Rt.cpu().transpose(1, 2)).reshape(-1, 3)
            P, rad = torch.cat((P, W)), torch.cat((rad, torch.zeros(len(W))))
        return P, rad

    Pa, ra = cloud(arm_a, Qa, held_a)
    Pb, rb = cloud(arm_b, Qb, held_b)
    best = math.inf
    for k in range(0, len(Pa), 2048):
        d = torch.cdist(Pa[k : k + 2048], Pb) - ra[k : k + 2048, None] - rb[None, :]
        best = min(best, float(d.min()))
    return best


def rank_of(info):
    """Which of plan_take_and_tip's options its plan uses (0 = the first), from its info; None if it found none."""
    for i, row in enumerate(info):
        if row[1] == "ok":
            return i
    return None


def tip(ctx, held, pl, wait=30, more=30, drop=0.04, on_full=None):
    """Tip over the target along the plan, hold `wait` steps at the pouring angle, roll back upright (pour_among.tip). If the
    gripper reading has fallen by more than `drop` since the tipping began, the container has turned in the fingers and is not as
    far over as the hand: `more` steps longer at the pouring angle. on_full(): called once at the pouring angle."""
    a = held.arm
    cg = float(ctx.tg[a])
    g0 = float(ctx.grip[a])
    yield from ctx.run({a: Path(pl.out, cg, settle_tol=0.02, cap=6, what="pour_tip")}, "pour_tip")
    if on_full is not None:
        on_full()
    yield from ctx.run({a: Hold(None, cg, n=wait, what="pour_wait")}, "pour_wait")
    g1 = float(ctx.grip[a])
    if g0 - g1 > drop and g1 > 0.1:
        ctx.note("the container turned in the hand while tipping: waiting longer", round(g0, 3), round(g1, 3))
        yield from ctx.run({a: Hold(None, cg, n=more, what="pour_wait")}, "pour_wait")
    yield from ctx.run({a: Path(pl.back, cg, settle_tol=0.02, cap=6, what="pour_back")}, "pour_back")


def put_back(ctx, held, things, r_held, clear=0.004, v=0.02, v_vert=0.025, back=0.09, up=0.05):
    """Stand the held container where it was grasped (its bottom `clear` above the table), let go and leave: back out along the
    fingers and up in one straight move (pour_among.put_back backs out, then rises: 12 more steps before the arm is out of the way)."""
    arms, a = ctx.arms, held.arm
    cg = float(ctx.tg[a])
    pos0 = np.asarray(held.plan.pos, dtype=np.float64)
    p, R = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    here = p[:2] + (PP._np(R) @ (PP._np(held.plan.R).T @ (held.plan.g.pos - pos0)))[:2]
    z = max(p[2], pos0[2] + 0.04, PP.carry_tcp_z(held, things, here, held.plan.g.pos[:2], r_held))
    legs = (("back_up", p, np.array([p[0], p[1], z]), R, None),
            ("back_carry", np.array([p[0], p[1], z]), np.array([pos0[0], pos0[1], z]), R, held.plan.R),
            ("back_down", np.array([pos0[0], pos0[1], z]), pos0 + np.array([0.0, 0.0, clear]), held.plan.R, None))
    yield from PP._legs(ctx, a, legs, cg, v, held.plan.q, v_vert)
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="open")}, "open")
    p, R = arms.fk(a, ctx.q[a])
    p, ax = p.numpy().astype(np.float64), PP._np(R)[:, 0]
    # the first centimetres straight back (the fingers leave the container without touching it), then back and up together
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p - 0.03 * ax, R, 1.0, v, cap=6, what="back_out")}, "back_out")
    p, R = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    q2 = p - (back - 0.03) * ax + np.array([0.0, 0.0, up])
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, q2, R, 1.0, 0.025, cap=10, what="back_rise")}, "back_rise")
