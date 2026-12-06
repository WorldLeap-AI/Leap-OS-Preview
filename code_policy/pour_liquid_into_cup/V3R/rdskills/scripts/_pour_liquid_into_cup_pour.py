"""The pouring motion for this task: rdskills.pouring (the 2026-11-11 00:32 version of plan_pour and pour) with these changes
(temporary, see requests/pour_liquid_into_cup.md R3):
- a pouring direction is taken only if the held bottle can also be carried to its start upright: the carry is straight lines
  (straight, or turn-then-move / move-then-turn, or through a point nearer the arm's shoulder); the planner goes down its list of
  directions until one can be reached that way (held-out: the cheapest direction's straight carry was not followable, the plain
  joint-space fallback turned the wrist over on the way and the bottle emptied itself on the table). Last resort: a joint-space
  carry along which the bottle stays within 25 deg of upright;
- the plan is returned (the script counts the pours that ran).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib, pouring as PR
from ..motion import Hold, JointMove, Line, Path, densify, slerp_R

UP = np.array([0.0, 0.0, 1.0])
TZ = calib.TABLE_Z
MAX_TILT_DEG = 25.0
CLUTTER_CLEAR = 0.012  # [src:hand-set] the held bottle and the hand keep this far (m) from the other things' measured points while pouring
CLUTTER_DOWN = (0.0, 0.04, 0.08, 0.12)  # [src:hand-set] heights (m) above the pouring start checked for the straight way down to it


def _tilt(arms, a, q, u_h):
    _, R = arms.fk(a, q)
    return math.degrees(math.acos(float(np.clip((PR._np(R) @ u_h) @ UP, -1.0, 1.0))))


def _end(m, q0):
    return m.traj[-1] if getattr(m, "traj", None) else q0


def _leg(arms, a, q0, pa, pb, Ra, Rb, cg, v, name):
    """One leg pa -> pb (hand rotation Ra -> Rb) as straight lines the IK follows, or None."""
    Rb = Ra if Rb is None else Rb
    turn = float(np.linalg.norm(Ra - Rb)) > 1e-6
    m = Line(arms, a, q0, pa, pb, Ra, cg, v=v, R1=Rb if turn else None, lim=0.05, eased=name == "pour_carry", cap=0, what=name)
    if m.ok:
        return [m]
    tries = []
    if turn:  # turn where it is, then move; or move, then turn
        tries += [((pa, pa, Ra, Rb), (pa, pb, Rb, None)), ((pa, pb, Ra, None), (pb, pb, Ra, Rb))]
    base = np.asarray(calib.ARM_BASE_POS[a][:2], dtype=np.float64)
    mid = 0.5 * (pa + pb)
    d = base - mid[:2]
    d = d / max(np.linalg.norm(d), 1e-9)
    Rm = slerp_R(Ra, Rb, 0.5) if turn else Ra
    for pull, dz in ((0.08, 0.0), (0.14, 0.0), (0.06, 0.05)):
        W = mid + np.array([d[0] * pull, d[1] * pull, dz])
        tries.append(((pa, W, Ra, Rm if turn else None), (W, pb, Rm, Rb if turn else None)))
    for (p1, p2, R1a, R1b), (p3, p4, R2a, R2b) in tries:
        m1 = Line(arms, a, q0, p1, p2, R1a, cg, v=v, R1=R1b, lim=0.05, cap=0, what=name + "_a")
        if not m1.ok:
            continue
        m2 = Line(arms, a, _end(m1, q0), p3, p4, R2a, cg, v=v, R1=R2b, lim=0.05, cap=0, what=name + "_b")
        if m2.ok:
            return [m1, m2]
    return None


def carry_moves(arms, a, q_now, p_now, R0, p0, Rs, top, cg, v=0.012):
    """Straight-line motions that take the held, upright bottle from the hand's pose now (p_now, R0) up to `top`, across and down to
    the pouring start (p0, Rs), or None."""
    legs = (("pour_up", p_now, np.array([p_now[0], p_now[1], top]), R0, None),
            ("pour_carry", np.array([p_now[0], p_now[1], top]), np.array([p0[0], p0[1], top]), R0, Rs),
            ("pour_down", np.array([p0[0], p0[1], top]), p0, Rs, None))
    q, out = q_now, []
    for name, pa, pb, Ra, Rb in legs:
        if np.linalg.norm(pb - pa) < 1e-4 and (Rb is None or float(np.linalg.norm(Ra - Rb)) < 1e-6):
            continue
        ms = _leg(arms, a, q, pa, pb, Ra, Rb, cg, v, name)
        if ms is None:
            return None
        out += ms
        q = _end(ms[-1], q)
    return out


def joint_carry(arms, a, q_now, q_start, cg, u_h):
    """A joint-space move to the start if the bottle stays within MAX_TILT_DEG of upright all along it, else None."""
    worst = max(_tilt(arms, a, q_now + (q_start - q_now) * (k / 16.0), u_h) for k in range(1, 17))
    return [JointMove(q_start, cg, v=0.05, tol=0.02, cap=120, what="pour_carry_joint")] if worst <= MAX_TILT_DEG else None


def _clutter_tree(clutter):
    if clutter is None or len(clutter) == 0:
        return None
    from scipy.spatial import cKDTree

    return cKDTree(np.asarray(clutter, dtype=np.float64))


def _clutter_gap(tree, body_h, hand_p, hand_r, poses, cap=0.2):
    """Smallest distance (m, at most cap) from the bottle's points and the hand's points (radii subtracted) to a clutter point, over
    the (TCP, R) poses."""
    gap = cap
    for tcp, R in poses:
        d, _ = tree.query(tcp + body_h @ R.T, k=1, distance_upper_bound=cap)
        gap = min(gap, float(np.min(d)))
        d, _ = tree.query(tcp + hand_p @ R.T, k=1, distance_upper_bound=cap + float(hand_r.max()))
        gap = min(gap, float(np.min(d - hand_r)))
    return gap


def plan_pour(arms, arm, q_now, R_now, mouth_h, body_h, rim, rim_r, angle=math.radians(135.0), settle=math.radians(70.0), start=0.128, back=0.018, up=0.02,
              bottom_clear=0.024, n_dirs=16, lim=0.05, table_clear=0.015, tcp_now=None, carry=None, n_full=8, clutter=None):
    """rdskills.pouring.plan_pour (00:32 version) + carry(q_start, p0, Rs) -> motions or None: a direction is taken only if the
    bottle can be carried to its start; up to n_full of the cheapest directions are tried in full. -> (PourPlan, motions) or None."""
    R0 = PR._np(R_now)
    mouth_h, body_h, rim = np.asarray(mouth_h, dtype=np.float64), np.asarray(body_h, dtype=np.float64), np.asarray(rim, dtype=np.float64)
    if len(body_h) > 400:
        body_h = body_h[:: len(body_h) // 400]
    q_now = torch.as_tensor(q_now, dtype=torch.float32)
    ax = R0[:, 0]
    yaw_now = math.atan2(ax[1], ax[0])
    length = float((body_h @ R0.T)[:, 2].max() - (body_h @ R0.T)[:, 2].min())
    thetas = list(np.arange(math.radians(2.5), settle, math.radians(2.5))) + list(np.arange(settle, angle + 1e-6, math.radians(1.5)))
    coarse = sorted(set(list(range(0, len(thetas), 5)) + [len(thetas) - 1]))
    why = {}
    hand_p = arms.hand_pts.cpu().numpy().astype(np.float64)
    hand_r = arms.hand_rad.cpu().numpy().astype(np.float64)
    tree = _clutter_tree(clutter)  # the other things on the table (not the bottle, not the cup), as the scene look measured them
    bottom_h = float(-(body_h @ R0.T)[:, 2].min())  # the bottle's bottom below the hand (as carry_moves' callers compute the carry height)

    def bump(key):
        why[key] = why.get(key, 0) + 1

    for extra in (0.0, 0.012, 0.03, 0.05):
        cands = []
        for k in range(n_dirs):
            phi = 2.0 * math.pi * k / n_dirs
            p = np.array([math.cos(phi), math.sin(phi), 0.0])
            for s in (1.0, -1.0):
                a = s * np.cross(UP, p)
                psi = (math.atan2(a[1], a[0]) - yaw_now + math.pi) % (2.0 * math.pi) - math.pi
                Rs = PR._rot(UP, psi) @ R0
                M0 = np.array([rim[0] - start * p[0], rim[1] - start * p[1], TZ + bottom_clear + length])
                F = np.array([rim[0] - back * p[0], rim[1] - back * p[1], rim[2] + up + extra])
                Rths = [PR._rot(a, s * th) @ Rs for th in thetas]
                Ms = [M0 + (F - M0) * min(1.0, th / settle) for th in thetas]
                lows = [float((body_h @ Rth.T)[:, 2].min() - (Rth @ mouth_h)[2]) for Rth in Rths]
                hlow = [float(((hand_p @ Rth.T)[:, 2] - hand_r).min() - (Rth @ mouth_h)[2]) for Rth in Rths]
                zs = [max(M[2], TZ + table_clear + 0.004 - lo, TZ + 0.012 - hl) for M, lo, hl in zip(Ms, lows, hlow)]
                for i in range(len(zs) - 2, -1, -1):
                    zs[i] = max(zs[i], zs[i + 1])
                if zs[-1] > F[2] + 0.03:
                    bump("mouth ends too high")
                    continue
                pts = [np.array([Ms[i][0], Ms[i][1], zs[i]]) - Rths[i] @ mouth_h for i in range(len(thetas))]
                rim_hit = False
                for i in coarse:
                    Pw = pts[i] + body_h @ Rths[i].T
                    near = np.linalg.norm(Pw[:, :2] - rim[:2], axis=1) < rim_r + 0.012
                    if near.any() and float(Pw[near, 2].min()) < rim[2] + 0.004:
                        rim_hit = True
                        break
                if rim_hit:
                    bump("container at the target's rim")
                    continue
                p0 = np.array([M0[0], M0[1], max(M0[2], zs[0])]) - Rs @ mouth_h
                gap = 1.0
                if tree is not None:
                    poses = [(p0 + np.array([0.0, 0.0, dz]), Rs) for dz in CLUTTER_DOWN] + [(pts[i], Rths[i]) for i in coarse]
                    if tcp_now is not None:  # the way up from the hand's place and across at the carry height (as pour() will carry)
                        top = max(float(tcp_now[2]), float(p0[2]), float(rim[2]) + 0.03 + bottom_h)
                        a_up, a_top = np.asarray(tcp_now, dtype=np.float64), np.array([p0[0], p0[1], top])
                        a_up_top = np.array([a_up[0], a_up[1], top])
                        poses += [(a_up + (a_up_top - a_up) * f, R0) for f in (0.5, 1.0)]
                        poses += [(a_up_top + (a_top - a_up_top) * f, R0 if f < 0.5 else Rs) for f in np.linspace(0.0, 1.0, 7)]
                    gap = _clutter_gap(tree, body_h, hand_p, hand_r, poses)
                    if gap < CLUTTER_CLEAR:
                        bump("another thing near")
                q, ok = arms.solve(arm, tuple(p0), torch.tensor(Rs, dtype=torch.float32), q_now, seeds=16, iters=50)
                if not ok:
                    bump("start out of reach")
                    continue
                q_start, good = q, True
                for i in coarse:
                    q, okf = arms.follow(arm, torch.tensor(pts[i], dtype=torch.float32), torch.tensor(Rths[i], dtype=torch.float32), q, iters=60)
                    if not okf:
                        good = False
                        bump("tip out of reach at %d deg" % (10 * int(math.degrees(thetas[i]) / 10)))
                        break
                if not good:
                    continue
                cost = 1.5 * abs(psi) + float((q_start - q_now).abs().max()) + 4.0 * float(np.linalg.norm(p0[:2] - tcp_now[:2])) if tcp_now is not None else \
                    abs(psi) + float((q_start - q_now).abs().max())
                cands.append((cost, phi, s, psi, Rs, p0, q_start, pts, Rths, zs, gap))
        # directions clear of the other things first (cheapest first); then the others, the clearest first
        cands.sort(key=lambda c: (0, c[0]) if c[10] >= CLUTTER_CLEAR else (1, -c[10]))
        for cost, phi, s, psi, Rs, p0, q_start, pts, Rths, zs, gap in cands[:n_full]:
            q, traj, good = q_start, [], True
            for i in range(len(thetas)):
                qn, okf = arms.follow(arm, torch.tensor(pts[i], dtype=torch.float32), torch.tensor(Rths[i], dtype=torch.float32), q, iters=30)
                if not okf or float((qn - q).abs().max()) > 0.35:
                    good = False
                    bump("tip not followable at %d deg" % (10 * int(math.degrees(thetas[i]) / 10)))
                    break
                q = qn
                traj.append(q)
            if not good:
                continue
            if not bool(arms.clear(arm, torch.stack(traj[::4] + [traj[-1]]), table_margin=0.005, static=True).all()):
                bump("arm not clear")
                continue
            moves = carry(q_start, p0, Rs) if carry is not None else []
            if moves is None:
                bump("no upright carry to the start")
                continue
            plan_pour.why = why
            pl = PR.PourPlan(arm, q_start, p0, Rs, densify(q_start, traj, lim), densify(traj[-1], traj[-1::-4][1:] + [q_start], 2.0 * lim),
                             {"dir_deg": round(math.degrees(phi), 1), "side": s, "yaw_deg": round(math.degrees(psi), 1), "steps": len(traj), "up": round(up + extra, 3),
                              "clutter_mm": round(1000 * gap, 1),
                              "mouth_end_up": round(zs[-1] - rim[2], 3), "start": np.round(p0, 3).tolist(), "carry": [getattr(m, "what", "?") for m in moves]})
            return pl, moves
        if "container at the target's rim" not in why:
            break
    plan_pour.why = why
    return None


def pour(ctx, held, rim, rim_r, mouth, angle=math.radians(135.0), wait=32, v=0.012, **kw):
    """Carry the held upright bottle to beside the cup, tip it over the cup's mouth (rim: x, y, z of the mouth's middle; rim_r: its
    outer radius; mouth: the bottle's own mouth in the env frame as it stood when grasped), wait `wait` steps, roll back upright.
    -> the PourPlan, or None when no pouring motion with an upright carry is reachable (nothing has moved then)."""
    arms, a = ctx.arms, held.arm
    R0 = PR._np(held.plan.R)
    pos0 = np.asarray(held.plan.pos, dtype=np.float64)
    est = held.est
    mouth_h = R0.T @ (np.asarray(mouth, dtype=np.float64) - pos0)
    body_h = (est.points - pos0) @ R0
    u_h = R0.T @ UP  # the bottle's axis in the hand frame
    cg = float(ctx.tg[a])
    q_now = ctx.q[a].clone()
    p_t, R_t = arms.fk(a, q_now)
    p_now, R_now = p_t.numpy().astype(np.float64), PR._np(R_t)
    # across at a height where the bottle's bottom clears the cup's rim (a bottle carried low takes the cup with it)
    bottom = float(-(body_h @ R0.T)[:, 2].min())
    rim = np.asarray(rim, dtype=np.float64)

    def top_for(p0):
        return max(p_now[2], p0[2], float(rim[2]) + 0.03 + bottom)

    def straight(q_start, p0, Rs):
        return carry_moves(arms, a, q_now, p_now, R_now, p0, Rs, top_for(p0), cg, v)

    res = yield from ctx.call(plan_pour, arms, a, q_now, held.plan.R, mouth_h, body_h, rim, float(rim_r), angle=angle, tcp_now=p_now, carry=straight,
                              pool="cpu", **kw)
    if res is None:  # last resort: a joint-space carry that keeps the bottle upright
        ctx.note("pour: no straight carry", getattr(plan_pour, "why", None))
        res = yield from ctx.call(plan_pour, arms, a, q_now, held.plan.R, mouth_h, body_h, rim, float(rim_r), angle=angle, tcp_now=p_now,
                                  carry=lambda qs, p0, Rs: joint_carry(arms, a, q_now, qs, cg, u_h), pool="cpu", **kw)
    if res is None:
        ctx.note("pour: no reachable pouring motion with the bottle upright on the way", getattr(plan_pour, "why", None))
        return None
    pl, moves = res
    ctx.note("pour plan", pl.info, getattr(plan_pour, "why", None))
    ctx.mem["pour_top"] = top_for(pl.p_start)
    for k, m in enumerate(moves):
        yield from ctx.run({a: m}, getattr(m, "what", f"carry_{k}"))
    yield from ctx.run({a: Path(pl.out, cg, settle_tol=0.02, cap=6, what="pour_tip")}, "pour_tip")
    yield from ctx.run({a: Hold(None, cg, n=wait, what="pour_wait")}, "pour_wait")
    yield from ctx.run({a: Path(pl.back, cg, settle_tol=0.02, cap=6, what="pour_back")}, "pour_back")
    return pl
