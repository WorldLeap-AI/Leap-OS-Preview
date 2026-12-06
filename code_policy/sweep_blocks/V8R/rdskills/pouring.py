"""Pouring from a held upright container (a bottle, a cup) into an open one (a cup, a bowl, a vase).

The manner is the one of the official human demonstrations: the hand takes the container from the side with its fingers level, lifts
it, carries it upright to beside the target and rolls about its own pointing direction, so the container tips sideways over the
target's mouth; then it rolls back, puts the container back where it stood and goes home.
Why this way: a two-finger pinch is a hinge about the line between the fingers. Rolling about the hand's pointing direction keeps
the container's weight on that line (if it is held near its centre of mass), so it does not swing in the fingers; tipping it forwards
or backwards would turn it about the hinge itself.

Everything is measured: the source's axis, height and width at the grasp height come from its visual hull (skills.inspect), the
target's mouth from objects.rim_circle. Category priors only: a filled bottle's centre of mass is about a third of the way up; liquid
starts to leave a bottle past ~110 deg and needs about a second and a half to run out. Nothing here knows which objects they are.

    cands = pouring.side_grasps(est_source)
    held = yield from skills.pick(ctx, est_source, cands=cands, lift=0.03)
    ok = yield from pouring.pour(ctx, held, rim_xyz, rim_radius)          # carry, tip, wait, back upright
    yield from pouring.put_back(ctx, held)                                # where it stood, open, back out
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from . import calib, grasp as G
from .motion import Grip, Hold, JointMove, Line, Path, densify

TZ = calib.TABLE_Z
UP = np.array([0.0, 0.0, 1.0])


def _np(R):
    return np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)


def _rot(axis, ang):
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _stays_upright(arms, arm, q0, q1, up_h, max_tilt=math.radians(25.0), n=12):
    """Whether a straight joint-space move from q0 to q1 keeps the held container's axis (up_h, hand frame) within max_tilt of vertical."""
    q0, q1 = torch.as_tensor(q0, dtype=torch.float32), torch.as_tensor(q1, dtype=torch.float32)
    for k in range(1, n + 1):
        _, R = arms.fk(arm, q0 + (q1 - q0) * (k / n))
        if float((_np(R) @ up_h)[2]) < math.cos(max_tilt):
            return False
    return True


def side_grasps(est, height=None, n=16, frac=0.35, clear=0.003):
    """Side grasps of an upright round thing: the TCP on its axis `height` m above the table (default: `frac` of its height, where a
    filled bottle's centre of mass is), the fingers level either side of it, from n headings.
    The width between the fingers and the middle of it are measured per heading, across that heading (the visual hull is fat along
    the cameras' depth and true across their view), and headings that reach away from the robot come first: there the fingers pass
    either side of the thing in the direction the cameras measure best. A bottle 8 cm wide leaves the open hand 4 mm a side.
    Headings where it is too wide for the open hand are left out. -> [grasp.Grasp] (side grasps; plan_pick tries the hand level and
    pitched down 15 deg)."""
    h = float(height if height is not None else min(max(frac * est.height, 0.03), max(est.height - 0.02, 0.03)))
    P = est.slice(h - 0.012, h + 0.012)
    if len(P) < 8:
        return []
    c = P[:, :2].mean(0)
    out = []
    for k in range(n):
        ang = 2.0 * math.pi * k / n
        u = np.array([-math.sin(ang), math.cos(ang)])  # the closing axis for this heading
        s = (P[:, :2] - c) @ u
        lo, hi = np.percentile(s, 2), np.percentile(s, 98)
        cw = float(hi - lo)
        if cw > calib.OPEN_GAP - 2.0 * clear:
            continue
        mid = c + 0.5 * (lo + hi) * u
        off = abs((ang - math.pi / 2 + math.pi) % (2.0 * math.pi) - math.pi)  # how far the approach is from 'away from the robot'
        out.append(G.Grasp(np.array([mid[0], mid[1], TZ + h]), ang, 0.5 * calib.OPEN_GAP, cw, 0.004 * off, h, True, "side", info={"clutter": 0.0}))
    out.sort(key=lambda g: g.cost)
    return out


@dataclass
class PourPlan:
    arm: int
    q_start: torch.Tensor  # the container upright beside the target
    p_start: np.ndarray
    R_start: np.ndarray
    out: list  # joint targets, one per control step, from upright to the pouring angle
    back: list  # and back upright
    info: dict


def plan_pour(arms, arm, q_now, R_now, mouth_h, body_h, rim, rim_r, angle=math.radians(135.0), settle=math.radians(70.0), start=0.128, back=0.018, up=0.02,
              bottom_clear=0.024, n_dirs=16, lim=0.05, table_clear=0.015, tcp_now=None):
    """Where and how to tip a held upright container over a target's mouth. R_now: the hand's rotation as it holds the container
    upright; mouth_h: the middle of the container's mouth in the hand frame; body_h: points of the container in the hand frame (N, 3).
    rim: the middle of the target's mouth (x, y, z); rim_r: its radius.
    The pouring direction (n_dirs headings) and the side the hand stands on are chosen so that the whole motion has an IK path: the
    container starts upright `start` m back from the target's middle, its bottom `bottom_clear` above the table; while it tips to
    `settle`, its mouth moves to `back` m short of the target's middle, `up` above the rim, and stays there until `angle`. At every
    angle the mouth is high enough for the container's lowest point to clear the table, and it never rises as the tipping goes on.
    The hand counts too (rolled on its side its cross beam stands upright), so over a low target the mouth comes down late.
    If the container's own mouth would dip below the target's rim (a wide cup), the same is tried with the mouth higher.
    tcp_now: where the hand is now (x, y, z); with it, starts near the hand are preferred (a short carry: what is held creeps).
    -> PourPlan or None (plan_pour.why: what stopped each direction)."""
    R0 = _np(R_now)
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
    hand_p = arms.hand_pts.cpu().numpy().astype(np.float64)  # the hand's own body (fingers, cross beam, palm, wrist camera), hand frame
    hand_r = arms.hand_rad.cpu().numpy().astype(np.float64)

    def bump(key):
        why[key] = why.get(key, 0) + 1

    for extra in (0.0, 0.012, 0.03, 0.05):
        cands = []
        for k in range(n_dirs):
            phi = 2.0 * math.pi * k / n_dirs
            p = np.array([math.cos(phi), math.sin(phi), 0.0])
            for s in (1.0, -1.0):
                a = s * np.cross(UP, p)  # the level direction the hand must point along: rolling about it tips the top towards p
                psi = (math.atan2(a[1], a[0]) - yaw_now + math.pi) % (2.0 * math.pi) - math.pi
                Rs = _rot(UP, psi) @ R0
                M0 = np.array([rim[0] - start * p[0], rim[1] - start * p[1], TZ + bottom_clear + length])
                F = np.array([rim[0] - back * p[0], rim[1] - back * p[1], rim[2] + up + extra])
                Rths = [_rot(a, s * th) @ Rs for th in thetas]
                Ms = [M0 + (F - M0) * min(1.0, th / settle) for th in thetas]
                lows = [float((body_h @ Rth.T)[:, 2].min() - (Rth @ mouth_h)[2]) for Rth in Rths]  # lowest point relative to the mouth
                # the hand: rolled on its side its cross beam (18 cm along the closing axis) stands upright and needs ~10 cm of height
                hlow = [float(((hand_p @ Rth.T)[:, 2] - hand_r).min() - (Rth @ mouth_h)[2]) for Rth in Rths]
                zs = [max(M[2], TZ + table_clear + 0.004 - lo, TZ + 0.012 - hl) for M, lo, hl in zip(Ms, lows, hlow)]
                for i in range(len(zs) - 2, -1, -1):
                    zs[i] = max(zs[i], zs[i + 1])
                if zs[-1] > F[2] + 0.03:
                    bump("mouth ends too high")
                    continue
                pts = [np.array([Ms[i][0], Ms[i][1], zs[i]]) - Rths[i] @ mouth_h for i in range(len(thetas))]
                rim_hit = False
                for i in coarse:  # the container against the target's rim (no IK needed)
                    Pw = pts[i] + body_h @ Rths[i].T
                    near = np.linalg.norm(Pw[:, :2] - rim[:2], axis=1) < rim_r + 0.012
                    if near.any() and float(Pw[near, 2].min()) < rim[2] + 0.004:
                        rim_hit = True
                        break
                if rim_hit:
                    bump("container at the target's rim")
                    continue
                p0 = np.array([M0[0], M0[1], max(M0[2], zs[0])]) - Rs @ mouth_h
                q, ok = arms.solve(arm, tuple(p0), torch.tensor(Rs, dtype=torch.float32), q_now, seeds=16, iters=50)
                if not ok:
                    bump("start out of reach")
                    continue
                q_start, good = q, True
                for i in coarse:  # a coarse pass first: most directions fail here, cheaply
                    q, okf = arms.follow(arm, torch.tensor(pts[i], dtype=torch.float32), torch.tensor(Rths[i], dtype=torch.float32), q, iters=60)
                    if not okf:
                        good = False
                        bump("tip out of reach at %d deg" % (10 * int(math.degrees(thetas[i]) / 10)))
                        break
                if not good:
                    continue
                # what is held creeps in the fingers at every control step: a short carry counts for more than a small arm motion
                cost = 1.5 * abs(psi) + float((q_start - q_now).abs().max()) + 4.0 * float(np.linalg.norm(p0[:2] - tcp_now[:2])) if tcp_now is not None else \
                    abs(psi) + float((q_start - q_now).abs().max())
                cands.append((cost, phi, s, psi, Rs, p0, q_start, pts, Rths, zs))
        cands.sort(key=lambda c: c[0])
        for cost, phi, s, psi, Rs, p0, q_start, pts, Rths, zs in cands[:4]:  # the full path for the best few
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
            plan_pour.why = why
            return PourPlan(arm, q_start, p0, Rs, densify(q_start, traj, lim), densify(traj[-1], traj[-1::-4][1:] + [q_start], 2.0 * lim),
                            {"dir_deg": round(math.degrees(phi), 1), "side": s, "yaw_deg": round(math.degrees(psi), 1), "steps": len(traj), "up": round(up + extra, 3),
                             "mouth_end_up": round(zs[-1] - rim[2], 3), "start": np.round(p0, 3).tolist()})
        if "container at the target's rim" not in why:
            break  # raising the mouth only helps against the rim
    plan_pour.why = why
    return None


def pour(ctx, held, rim, rim_r, angle=math.radians(135.0), wait=32, v=0.012, mouth=None, **kw):
    """Carry the held upright container to beside the target, tip it over the target's mouth (rim: x, y, z of the mouth's middle;
    rim_r: its radius), wait `wait` control steps at `angle`, roll back upright. The hand keeps holding it (then put_back).
    mouth: the middle of the container's mouth in the env frame as it stood when grasped (default: the top of its axis).
    -> True, or False when no pouring motion is reachable (nothing has moved then)."""
    arms, a = ctx.arms, held.arm
    R0 = _np(held.plan.R)
    pos0 = np.asarray(held.plan.pos, dtype=np.float64)
    est = held.est
    if mouth is None:
        mouth = np.array([est.centre[0], est.centre[1], est.table_z + est.height])
    mouth_h = R0.T @ (np.asarray(mouth, dtype=np.float64) - pos0)
    body_h = (est.points - pos0) @ R0
    p_now, _ = arms.fk(a, ctx.q[a])
    pl = yield from ctx.call(plan_pour, arms, a, ctx.q[a].clone(), held.plan.R, mouth_h, body_h, np.asarray(rim, dtype=np.float64), float(rim_r), angle=angle,
                             tcp_now=p_now.numpy().astype(np.float64), pool="cpu", **kw)
    if pl is None:
        ctx.note("pour: no reachable pouring motion", getattr(plan_pour, "why", None))
        return False
    ctx.note("pour plan", pl.info)
    cg = float(ctx.tg[a])
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    # across at a height where the container's bottom clears the target's rim (the straight way to the start often leads over it:
    # held-out pour_liquid, a bottle carried 3 cm above the table took the cup with it)
    bottom = float(-(body_h @ R0.T)[:, 2].min())  # the container's bottom below the TCP
    top = max(p[2], pl.p_start[2], float(rim[2]) + 0.03 + bottom)
    ctx.mem["pour_top"] = top
    legs = (("pour_up", p, np.array([p[0], p[1], top]), held.plan.R, None),
            ("pour_carry", np.array([p[0], p[1], top]), np.array([pl.p_start[0], pl.p_start[1], top]), held.plan.R, pl.R_start),
            ("pour_down", np.array([pl.p_start[0], pl.p_start[1], top]), pl.p_start, pl.R_start, None))
    for name, pa, pb, Ra, Rb in legs:
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        m = Line(arms, a, ctx.q[a], pa, pb, Ra, cg, v=v, R1=Rb, lim=0.05, eased=name == "pour_carry", cap=0, what=name)
        if not m.ok:
            # the straight line has no IK path. A joint-space move is taken only if it keeps the container upright all the way (an
            # unconstrained one turned the wrist over on the way and emptied the bottle above the table: acct2-pour_liquid_into_cup)
            if not _stays_upright(arms, a, ctx.q[a], pl.q_start, R0.T @ UP):
                ctx.note("pour: no upright way to the start", name)
                return False
            m = JointMove(pl.q_start, cg, v=0.05, tol=0.02, cap=120, what=name + "_joint")
            yield from ctx.run({a: m}, name)
            break
        yield from ctx.run({a: m}, name)
    yield from ctx.run({a: Path(pl.out, cg, settle_tol=0.02, cap=6, what="pour_tip")}, "pour_tip")
    yield from ctx.run({a: Hold(None, cg, n=wait, what="pour_wait")}, "pour_wait")
    yield from ctx.run({a: Path(pl.back, cg, settle_tol=0.02, cap=6, what="pour_back")}, "pour_back")
    ctx.mem["pour_start"] = (pl.p_start, pl.R_start)
    return True


def put_back(ctx, held, clear=0.004, v=0.012, back=0.09):
    """Stand the held container where it was grasped (its bottom `clear` above the table, then let go), back out along the fingers."""
    arms, a = ctx.arms, held.arm
    cg = float(ctx.tg[a])
    pos0 = np.asarray(held.plan.pos, dtype=np.float64)
    p, R = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    top = max(p[2], pos0[2] + 0.04, float(ctx.mem.get("pour_top", 0.0)))
    for name, pa, pb, Ra, Rb in (("back_up", p, np.array([p[0], p[1], top]), R, None),
                                 ("back_carry", np.array([p[0], p[1], top]), np.array([pos0[0], pos0[1], top]), R, held.plan.R),
                                 ("back_down", np.array([pos0[0], pos0[1], top]), pos0 + np.array([0.0, 0.0, clear]), held.plan.R, None)):
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        m = Line(arms, a, ctx.q[a], pa, pb, Ra, cg, v=v, R1=Rb, lim=0.05, eased=name == "back_carry", cap=0, what=name)
        if not m.ok:
            R0 = _np(held.plan.R)
            if not _stays_upright(arms, a, ctx.q[a], held.plan.q, R0.T @ UP):
                # no upright way back to where it stood: stand it down right here instead of turning it over on the way
                ctx.note("put_back: no upright way back, standing it down here", name)
                pn, Rn = arms.fk(a, ctx.q[a])
                pn = pn.numpy().astype(np.float64)
                yield from ctx.run({a: Line(arms, a, ctx.q[a], pn, np.array([pn[0], pn[1], pos0[2] + clear]), Rn, cg, v=v, lim=0.05, cap=0, what="back_down_here")}, "back_down_here")
                break
            m = JointMove(held.plan.q, cg, v=0.05, tol=0.02, cap=120, what=name + "_joint")
            yield from ctx.run({a: m}, name)
            break
        yield from ctx.run({a: m}, name)
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="open")}, "open")
    p, R = arms.fk(a, ctx.q[a])
    p, ax = p.numpy().astype(np.float64), _np(R)[:, 0]
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p - back * ax, R, 1.0, v, cap=10, what="back_out")}, "back_out")
