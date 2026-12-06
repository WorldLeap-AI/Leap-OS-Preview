"""Pouring from a held upright bottle into a bowl beside other things, as one step of a series of pours.

The same sideways roll as rdskills.pouring (the hand level, turning about its own pointing direction), with what a row of bottles and
bowls a few centimetres apart needs:

  round_section / profile_of / profile_points
        an upright round thing measured slab by slab: radius = the narrowest half width of the hull slice (a hull from a few views is
        a polygon around the true circle; its 95th-percentile radius runs 5-15 % wide), axis = the middle of those narrowest slabs.
        As obstacles the other things are their per-centimetre circles: the raw hull is 1-3 cm too fat along the viewing rays (it
        blocks every direction of the middle bowl), a full cylinder is too conservative (bowl feet, bottle necks).
  side_grasps(est, ...)
        level side grasps only (tilts 0): a hand pitched 15 deg cannot roll to 148 deg over a bowl near its own base. The width check
        allows 3 mm over the opening (a hull section still reads 8.4-8.7 cm on an 8.0 cm bottle); a bottle that really is too wide
        shows as a missed grasp.
  plan_tip(..., obstacles=, target_pts=, margin=0.012)
        the tipping plan with a height map of the other things (TopMap): at every angle the bottle's points and the hand's points
        (arms.hand_pts + radius; the rolled hand stands 18 cm tall along its closing axis) stay `margin` above what is under them, else
        the mouth is raised (never rising again through the turn); then a 3D distance check and arms.clear(obstacles=). The angle
        sequence is a parameter (tip_angles: fast to `settle`, slow through the range where liquid leaves; back upright fast): one
        pour in about 115 steps instead of 160.
  plan_take_and_tip(arms, arm, q_now, est, rim, rim_r, ...)
        grasp and pour planned together: grasp heights of 0.35 / 0.45 of the container's height are tried, each with grasp.plan_pick,
        and the grasp is taken only if the pour can be planned from its lifted pose (the flip and the hand's attitude decide how much
        wrist turn is left); flip_of(plan) gives the flip to pass to skills.pick(cands=[...], flips=(...)).
  approach / tip / put_back
        the motions: carried at a height that clears the things near the straight path (jobs.carry_bottom).

For a low look at something that will be grasped from the side, look from the side (inspect(azims=(45, 30, 60, 0))): head camera and a
frontal low look both see it from the robot's side, the hull is loose in depth and the centre sits 8-10 mm too far back; from the side
the centre error is 1-4 mm.

Category priors only (a filled bottle's centre of mass about a third of the way up; its opening at the top of its axis); every size and
position comes from the perceived shape. rdskills.pouring is unchanged.

Merged 2026-11-11 from acct2-pour_by_language (_pour_by_language_pour.py, the whole file; identical to its frozen V1R).
Evidence given with the request: CPU planning on 34 held-out layouts 102/102 pours have a plan with >= 12 mm clearance (4-6 s each);
held-out simulation with the frozen V1R: in every successful pour 1800-1900 of 1921 particles land in the bowl, 3-90 outside, 13-76
stay in the bottle; a middle bottle is graspable at 35 % height in 0/10 layouts and at 45 % in 10/10.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from . import calib, grasp as G, jobs as J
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


def round_section(P, centre, res=0.0025, n_dir=36, keep=4):
    """Centre (x, y) and radius of a round body from points of a horizontal slice of its hull: the narrowest slabs that hold the
    points touch the true circle (a hull from a few views is a polygon around it), so the radius is the smallest half width and the
    centre the least-squares middle of the `keep` narrowest slabs. -> (centre (2,), radius) or (None, None)."""
    xy = np.asarray(P, dtype=np.float64)[:, :2]
    if len(xy) < 8:
        return None, None
    c0 = np.asarray(centre, dtype=np.float64)[:2]
    rows = []
    for th in np.linspace(0.0, math.pi, n_dir, endpoint=False):
        n = np.array([math.cos(th), math.sin(th)])
        d = (xy - c0) @ n
        lo, hi = float(np.percentile(d, 1)), float(np.percentile(d, 99))
        rows.append((0.5 * (hi - lo) + 0.5 * res, n, 0.5 * (hi + lo)))
    rows.sort(key=lambda r: r[0])
    A = np.array([r[1] for r in rows[:keep]])
    b = np.array([r[2] for r in rows[:keep]])
    try:
        off, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        off = np.zeros(2)
    if not np.isfinite(off).all() or float(np.linalg.norm(off)) > 0.02:
        off = np.zeros(2)
    return c0 + off, float(rows[0][0])


def cylinder_of(est, step=0.01):
    """A measured thing as an upright cylinder: (centre (2,), radius, height) from the widest of its horizontal slices' round_section
    circles (a visual hull from a few views reaches 1-3 cm too far along the line of sight; the narrowest slabs do not). For clearance
    and carry heights around things that are round in plan (bottles, bowls, cups); a conservative stand-in for anything else."""
    if est is None or not est.ok:
        return None
    best_c, best_r = None, 0.0
    for z in np.arange(0.5 * step, max(est.height, step), step):
        P = est.slice(z - 0.5 * step, z + 0.5 * step)
        c, r = round_section(P, est.centre, est.res)
        if c is not None and r > best_r:
            best_c, best_r = c, r
    if best_c is None:
        return None
    return np.asarray(best_c, dtype=np.float64), float(best_r), float(est.height)


def profile_of(est, step=0.01):
    """A measured thing as a stack of horizontal circles, one per `step` of height: [(z_lo, z_hi, centre (2,), radius)] from each
    slice's round_section (a bowl narrows towards its foot, a bottle towards its neck; the hand passes close to both)."""
    if est is None or not est.ok:
        return []
    out = []
    for z in np.arange(0.0, max(est.height, step), step):
        P = est.slice(z, z + step)
        c, r = round_section(P, est.centre, est.res)
        if c is not None:
            out.append((float(z), float(min(z + step, est.height)), np.asarray(c, dtype=np.float64), float(r)))
    return out


def profile_points(prof, step=0.01, table_z=TZ):
    """Points on the side of each circle of a profile and on its top (for clearance maps and distance checks)."""
    out = []
    for k, (z0, z1, c, r) in enumerate(prof):
        n = max(8, int(2 * math.pi * r / step))
        ang = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
        for z in (z0, z1):
            out.append(np.stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang), np.full(n, table_z + z)], 1))
    if prof:
        z0, z1, c, r = prof[-1]
        for rr in np.arange(r - step, 0.0, -step):
            m = max(6, int(2 * math.pi * rr / step))
            a2 = np.linspace(0.0, 2 * math.pi, m, endpoint=False)
            out.append(np.stack([c[0] + rr * np.cos(a2), c[1] + rr * np.sin(a2), np.full(m, table_z + z1)], 1))
        out.append(np.array([[c[0], c[1], table_z + z1]]))
    return np.concatenate(out) if out else np.zeros((0, 3))


def cylinder_points(c, r, h, step=0.01, table_z=TZ):
    """Points on the side and the top of an upright cylinder (for clearance maps and distance checks)."""
    out = []
    n = max(8, int(2 * math.pi * r / step))
    ang = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    ring = np.stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)], 1)
    for z in np.arange(0.0, h + 1e-9, step):
        out.append(np.concatenate([ring, np.full((n, 1), table_z + z)], 1))
    for rr in np.arange(r - step, 0.0, -step):
        m = max(6, int(2 * math.pi * rr / step))
        a2 = np.linspace(0.0, 2 * math.pi, m, endpoint=False)
        out.append(np.stack([c[0] + rr * np.cos(a2), c[1] + rr * np.sin(a2), np.full(m, table_z + h)], 1))
    out.append(np.array([[c[0], c[1], table_z + h]]))
    return np.concatenate(out)


def side_grasps(est, height=None, n=16, frac=0.35, slack=0.003, band=0.012):
    """Side grasps of an upright round thing (as rdskills.pouring.side_grasps, with round_section for its axis and radius): the TCP on
    the axis `height` m above the table (default `frac` of its height), the fingers level either side, from n headings.
    -> ([grasp.Grasp], info); [] if it is too wide for the open hand there."""
    h = float(height if height is not None else min(max(frac * est.height, 0.03), max(est.height - 0.02, 0.03)))
    P = est.slice(h - band, h + band)
    c, r = round_section(P, est.centre, est.res)
    info = {"h": round(h, 4), "r": None if r is None else round(r, 4), "c": None if c is None else np.round(c, 4).tolist(), "n_pts": int(len(P))}
    if c is None:
        return [], info
    if 2.0 * r > calib.OPEN_GAP + slack:  # the measured width runs up to ~3 mm wide; a thing truly too wide is a miss at the close
        info["why"] = "too wide"
        return [], info
    half = min(0.5 * calib.OPEN_GAP, r + 0.012)
    # the hand level (tilts=(0,)): rolling about a pointing direction that dips 15 deg runs out of wrist range near the arm's own base
    return [G.Grasp(np.array([c[0], c[1], TZ + h]), 2.0 * math.pi * k / n, half, 2.0 * r, 0.0, h, True, "side", tilts=(0.0,), info={"clutter": 0.0})
            for k in range(n)], info


def tip_angles(angle, settle, fast, slow):
    """Tipping angles, one per control step: `fast` steps up to `settle`, then `slow` steps to `angle`."""
    a = list(np.arange(fast, settle, fast)) + list(np.arange(settle, angle, slow)) + [angle]
    out = []
    for v in a:
        if not out or v > out[-1] + 1e-6:
            out.append(float(v))
    return out


def _min_dist(A, B):
    if len(A) == 0 or len(B) == 0:
        return math.inf
    d = torch.cdist(torch.as_tensor(A, dtype=torch.float32), torch.as_tensor(B, dtype=torch.float32))
    return float(d.min())


class TopMap:
    """Highest point of a set of points over each cell of the table (cell `res` m): what something passing over must stay above."""

    def __init__(self, pts, res=0.01, grow=1):
        self.res = res
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        self.empty = len(pts) == 0
        if self.empty:
            return
        self.lo = pts[:, :2].min(0) - (grow + 1) * res
        ij = np.floor((pts[:, :2] - self.lo) / res).astype(int)
        shape = ij.max(0) + grow + 2
        top = np.full(shape, -np.inf)
        np.maximum.at(top, (ij[:, 0], ij[:, 1]), pts[:, 2])
        out = top.copy()
        for di in range(-grow, grow + 1):  # each cell also holds its neighbours' tops (points between cells)
            for dj in range(-grow, grow + 1):
                out = np.maximum(out, np.roll(np.roll(top, di, 0), dj, 1))
        self.top = out

    def at(self, xy, rad=0.0):
        """(N,) highest obstacle point within about rad + res of each xy (-inf where there is nothing)."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if self.empty:
            return np.full(len(xy), -np.inf)
        k = int(math.ceil(rad / self.res))
        ij = np.floor((xy - self.lo) / self.res).astype(int)
        best = np.full(len(xy), -np.inf)
        for di in range(-k, k + 1):
            for dj in range(-k, k + 1):
                i, j = ij[:, 0] + di, ij[:, 1] + dj
                ok = (i >= 0) & (j >= 0) & (i < self.top.shape[0]) & (j < self.top.shape[1])
                v = np.full(len(xy), -np.inf)
                v[ok] = self.top[i[ok], j[ok]]
                best = np.maximum(best, v)
        return best


def _ik(arms, arm, Q, P, R, iters, pos_tol=0.003, rot_tol=0.03):
    """Batched IK follow: from joints Q (B, 6) to TCP poses P (B, 3), R (B, 3, 3) in the env frame. -> (Q, ok (B,))."""
    P = torch.as_tensor(np.asarray(P), dtype=torch.float32, device=arms.device)
    R = torch.as_tensor(np.asarray(R), dtype=torch.float32, device=arms.device)
    pb = (P - arms.base[arm]) @ arms.BR
    rb = arms.BR.T @ R
    q, pe, re = arms.kin.ik(Q, pb, rb, arms.q_lo, arms.q_hi, iters=iters)
    return q, (pe < pos_tol) & (re < rot_tol)


@dataclass
class TipPlan:
    arm: int
    q_start: torch.Tensor  # the container upright beside the target
    p_start: np.ndarray
    R_start: np.ndarray
    out: list  # joint targets, one per control step, from upright to the pouring angle
    back: list  # and back upright
    info: dict
    stand_xy: np.ndarray  # where the container's axis stands at the start (table xy)
    hand_xy: np.ndarray  # where the hand is at the pouring angle


def plan_tip(arms, arm, q_now, R_now, mouth_h, body_h, rim, rim_r, angle=math.radians(148.0), settle=math.radians(110.0), fast=math.radians(6.0),
             slow=math.radians(2.5), start=0.128, back=0.018, up=0.02, bottom_clear=0.024, n_dirs=16, lim=0.11, lim_back=0.12, back_stride=3,
             table_clear=0.015, obstacles=None, target_pts=None, margin=0.012, side=None, side_w=1.0, high_ok=0.045):
    """Where and how to tip a held upright container over a target's mouth (rdskills.pouring.plan_pour's geometry: the container
    starts upright `start` m back from the target's middle, its bottom `bottom_clear` above the table; while it tips to `settle` its
    mouth moves to `back` m short of the target's middle, `up` above the rim, and stays there to `angle`; the mouth is high enough for
    the container's lowest point and for the rolled hand to clear the table and it never rises as the tipping goes on).
    obstacles: points (N, 3) of the other things on the table: the container, the hand and the arm keep `margin` away from them;
    target_pts: the target's own points (the hand and the arm keep clear of them; the container is checked against its rim).
    side: a table direction (x, y) the container should preferably stand on, seen from the target (the arm's own side).
    -> TipPlan or None (plan_tip.why: what stopped each direction)."""
    R0 = _np(R_now)
    mouth_h, body_h, rim = np.asarray(mouth_h, dtype=np.float64), np.asarray(body_h, dtype=np.float64), np.asarray(rim, dtype=np.float64)
    if len(body_h) > 400:
        body_h = body_h[:: len(body_h) // 400]
    body_c = body_h[:: max(1, len(body_h) // 200)]  # for the clearance test
    obst = np.zeros((0, 3)) if obstacles is None or len(obstacles) == 0 else np.asarray(obstacles, dtype=np.float64)
    tgt = np.zeros((0, 3)) if target_pts is None or len(target_pts) == 0 else np.asarray(target_pts, dtype=np.float64)
    if len(obst) > 900:
        obst = obst[:: len(obst) // 900]
    if len(tgt) > 600:
        tgt = tgt[:: len(tgt) // 600]
    hand_obst = np.concatenate((obst, tgt)) if len(tgt) else obst
    body_map, hand_map = TopMap(obst), TopMap(hand_obst)
    q_now = torch.as_tensor(q_now, dtype=torch.float32)
    ax = R0[:, 0]
    yaw_now = math.atan2(ax[1], ax[0])
    length = float((body_h @ R0.T)[:, 2].max() - (body_h @ R0.T)[:, 2].min())
    c_h = np.array([float(np.mean(body_h[:, 0])), float(np.mean(body_h[:, 1])), float(np.mean(body_h[:, 2]))])  # body middle, hand frame
    thetas = tip_angles(angle, settle, fast, slow)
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
        dc = _min_dist(Pw, obst)
        if len(hand_obst):
            d = torch.cdist(torch.as_tensor(Hw, dtype=torch.float32), torch.as_tensor(hand_obst, dtype=torch.float32)).min(1).values.numpy() - hand_r
            dh = float(d.min())
        else:
            dh = math.inf
        return min(dc, dh)

    for extra in (0.0, 0.012, 0.03, 0.05):
        cands = []
        for k in range(n_dirs):
            phi = 2.0 * math.pi * k / n_dirs
            p = np.array([math.cos(phi), math.sin(phi), 0.0])
            for s in (1.0, -1.0):
                a = s * np.cross(UP, p)  # the level direction the hand points along: rolling about it tips the top towards p
                psi = (math.atan2(a[1], a[0]) - yaw_now + math.pi) % (2.0 * math.pi) - math.pi
                Rs = _rot(UP, psi) @ R0
                M0 = np.array([rim[0] - start * p[0], rim[1] - start * p[1], TZ + bottom_clear + length])
                F = np.array([rim[0] - back * p[0], rim[1] - back * p[1], rim[2] + up + extra])
                Rths = [_rot(a, s * th) @ Rs for th in thetas]
                Ms = [M0 + (F - M0) * min(1.0, th / settle) for th in thetas]
                lows = [float((body_h @ Rth.T)[:, 2].min() - (Rth @ mouth_h)[2]) for Rth in Rths]
                hlow = [float(((hand_p @ Rth.T)[:, 2] - hand_r).min() - (Rth @ mouth_h)[2]) for Rth in Rths]
                zs = [max(M[2], TZ + table_clear + 0.004 - lo, TZ + 0.012 - hl) for M, lo, hl in zip(Ms, lows, hlow)]
                # over the other things: every point of the container and of the hand stays `margin` above what is under it
                # (the mouth is raised for it; neighbouring bowls are 4 cm tall, the rolled hand reaches 9 cm below its centre)
                for i in coarse_all:
                    Rth = Rths[i]
                    m_rel = Rth @ mouth_h
                    base = np.array([Ms[i][0], Ms[i][1]]) - m_rel[:2]
                    if not body_map.empty:
                        Bw = body_c @ Rth.T
                        tops = body_map.at(base + Bw[:, :2], 0.004)
                        need = float(np.max(tops + margin - Bw[:, 2] + m_rel[2])) if np.isfinite(tops).any() else -np.inf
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
                    continue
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
                    continue
                p0 = np.array([M0[0], M0[1], max(M0[2], zs[0])]) - Rs @ mouth_h
                clear_min = min(min(near(i, pts, Rths) for i in coarse), _min_dist(p0 + body_h @ Rs.T, obst))
                if clear_min < margin:
                    bump("near another thing")
                    continue
                stand = p0 + Rs @ c_h
                cost = abs(psi) + 0.5 * max(0.0, 0.04 - clear_min) / 0.04
                if side is not None:
                    cost += side_w * max(0.0, -float((stand[:2] - rim[:2]) @ side)) / 0.128
                cands.append([cost, phi, s, psi, Rs, p0, None, pts, Rths, zs, clear_min, stand])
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
                Q, okb = _ik(arms, arm, Q, [c[7][i] for c in live], [c[8][i] for c in live], iters=60)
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
                Qn, okb = _ik(arms, arm, Q, [c[7][i] for c in best], [c[8][i] for c in best], iters=30)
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
                cost, phi, s, psi, Rs, p0, q_start, pts, Rths, zs, clear_min, stand = c
                traj = trajs[j]
                if not bool(arms.clear(arm, torch.stack(traj[::4] + [traj[-1]]), table_margin=0.005, static=True, obstacles=body_obst, obstacle_margin=0.008).all()):
                    bump("arm not clear")
                    continue
                plan_tip.why = why
                back_pts = traj[-1::-back_stride][1:] + [q_start]
                return TipPlan(arm, q_start, p0, Rs, densify(q_start, traj, lim), densify(traj[-1], back_pts, lim_back),
                               {"dir_deg": round(math.degrees(phi), 1), "side": s, "yaw_deg": round(math.degrees(psi), 1), "steps": len(traj), "up": round(up + extra, 3),
                                "mouth_end_up": round(zs[-1] - rim[2], 3), "start": np.round(p0, 3).tolist(), "clear_mm": round(1000 * clear_min, 1),
                                "cost": round(cost, 3), "hand_xy": [np.round(pts[i][:2], 4).tolist() for i in (0, len(pts) // 2, len(pts) - 1)]},
                               stand[:2].copy(), np.asarray(pts[-1], dtype=np.float64)[:2].copy())
        if "container at the target's rim" not in why:
            break
    plan_tip.why = why
    return None


def mouth_and_body(plan, est):
    """The container's mouth (top of its measured axis) and its points, in the hand frame of a pick plan."""
    R0 = _np(plan.R)
    pos0 = np.asarray(plan.pos, dtype=np.float64)
    c = plan.g.pos  # on the measured axis
    mouth = np.array([c[0], c[1], est.table_z + est.height])
    return R0.T @ (mouth - pos0), (est.points - pos0) @ R0


def flip_of(plan):
    """0 or pi: which way up the hand of a side-grasp plan is (kin.side_rot's flip)."""
    from .kin import side_rot

    R = _np(plan.R)
    d0 = float(np.abs(R - side_rot(plan.g.ang, plan.tilt, False).numpy()).max())
    d1 = float(np.abs(R - side_rot(plan.g.ang, plan.tilt, True).numpy()).max())
    return 0.0 if d0 <= d1 else math.pi


def plan_take_and_tip(arms, arm, q_now, est, rim, rim_r, pick_obstacles=None, tip_obstacles=None, target_pts=None, side=None, cam=None, other_mask=None,
                      fracs=(0.35, 0.45), lift=0.03, **kw):
    """A side grasp of the container and a tipping plan from it, chosen together (the grasp decides the wrist's range for the roll):
    grasp heights `fracs` of the container's height in turn (lowest first: nearest a filled bottle's centre of mass; the higher one
    keeps the level hand's back over what stands in front of the container; higher still reaches a bottle's shoulder, which slips), for each the best reachable grasp (grasp.plan_pick, as
    skills.pick will plan it), then plan_tip from its lift pose. -> (PickPlan, TipPlan or None, info); (None, None, info) if nothing
    can be grasped. Runs in a worker thread."""
    from . import grasp as G2

    info, first = [], None
    for frac in fracs:
        cands, ginfo = side_grasps(est, frac=frac)
        if not cands:
            info.append((frac, "no side grasp", ginfo))
            continue
        pp = G2.plan_pick(arms, cands, q_now, (arm,), lift=lift, cam=cam, other_mask=other_mask, obstacles=pick_obstacles, compare_arms=False)
        if pp is None:
            info.append((frac, "no reachable grasp", ginfo))
            continue
        first = first or pp
        mouth_h, body_h = mouth_and_body(pp, est)
        pl = plan_tip(arms, arm, pp.q_lift, pp.R, mouth_h, body_h, rim, rim_r, obstacles=tip_obstacles, target_pts=target_pts, side=side, **kw)
        if pl is not None:
            info.append((frac, "ok", ginfo))
            return pp, pl, info
        info.append((frac, "no tip", dict(getattr(plan_tip, "why", {}) or {})))
    return first, None, info


def _legs(ctx, a, legs, cg, v, fallback_q, v_vert=None):
    """Straight legs (name, from, to, R_from, R_to) one after the other. A leg the IK cannot follow is replaced by a joint move to an IK
    solution of that leg's own end (not to the final pose: a joint move straight there could sweep what the hand holds through
    something); the next legs start from wherever the arm then is. Every leg is noted (ok, control steps)."""
    for name, pa, pb, Ra, Rb in legs:
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        p_now, R_now = ctx.arms.fk(a, ctx.q[a])
        p_now = p_now.numpy().astype(np.float64)
        vv = v_vert if (v_vert is not None and np.linalg.norm((pb - pa)[:2]) < 1e-3) else v
        m = Line(ctx.arms, a, ctx.q[a], p_now, pb, R_now, cg, v=vv, R1=Rb if Rb is not None else Ra, lim=0.07, eased=name.endswith("carry"), cap=0, what=name)
        if not m.ok:
            q_end, ok_end = ctx.arms.solve(a, tuple(pb), torch.as_tensor(_np(Rb if Rb is not None else Ra), dtype=torch.float32), ctx.q[a], seeds=16, iters=50)
            ctx.note("leg not followable", name, "end solved" if ok_end else "end unreachable: to the final pose")
            m = JointMove(q_end if ok_end else fallback_q, cg, v=0.06, tol=0.02, cap=80, what=name + "_joint")
        else:
            ctx.note("leg", name, len(m.traj))
        yield from ctx.run({a: m}, name)


def carry_tcp_z(held, things, a_xy, b_xy, r_held):
    """TCP height for carrying the held container upright from a_xy to b_xy (container axis positions) with its bottom over the
    things near that line (jobs.carry_bottom)."""
    bottom_rel = float(held.est.points[:, 2].min()) - float(held.plan.pos[2])  # upright: its lowest point relative to the TCP
    zb = J.carry_bottom(things, np.asarray(a_xy)[:2], np.asarray(b_xy)[:2], r_held)
    return zb - bottom_rel


def approach(ctx, held, pl, things, r_held, v=0.016, v_vert=0.02):
    """Carry the held container upright from where it was lifted to the tipping start: up to a height that clears the things near
    the way, across (turning the hand to the start rotation), down."""
    arms, a = ctx.arms, held.arm
    cg = float(ctx.tg[a])
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    off = held.plan.g.pos[:2] - np.asarray(held.plan.pos, dtype=np.float64)[:2]  # the axis relative to the TCP when grasped (level hand)
    z = max(p[2], pl.p_start[2], carry_tcp_z(held, things, p[:2] + off, pl.stand_xy, r_held))
    legs = (("pour_up", p, np.array([p[0], p[1], z]), held.plan.R, None),
            ("pour_carry", np.array([p[0], p[1], z]), np.array([pl.p_start[0], pl.p_start[1], z]), held.plan.R, pl.R_start),
            ("pour_down", np.array([pl.p_start[0], pl.p_start[1], z]), pl.p_start, pl.R_start, None))
    yield from _legs(ctx, a, legs, cg, v, pl.q_start, v_vert)


def tip(ctx, held, pl, wait=40, on_full=None):
    """Tip over the target along the plan, hold `wait` steps at the pouring angle, roll back upright. on_full(): called once at the
    pouring angle."""
    a = held.arm
    cg = float(ctx.tg[a])
    yield from ctx.run({a: Path(pl.out, cg, settle_tol=0.02, cap=6, what="pour_tip")}, "pour_tip")
    if on_full is not None:
        on_full()
    yield from ctx.run({a: Hold(None, cg, n=wait, what="pour_wait")}, "pour_wait")
    yield from ctx.run({a: Path(pl.back, cg, settle_tol=0.02, cap=6, what="pour_back")}, "pour_back")


def put_back(ctx, held, things, r_held, clear=0.004, v=0.02, v_vert=0.025, back=0.09, up=0.08):
    """Stand the held container where it was grasped (its bottom `clear` above the table), let go, back out along the fingers and
    rise; carried at a height that clears the things on the way."""
    arms, a = ctx.arms, held.arm
    cg = float(ctx.tg[a])
    pos0 = np.asarray(held.plan.pos, dtype=np.float64)
    p, R = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    here = p[:2] + (_np(R) @ (_np(held.plan.R).T @ (held.plan.g.pos - pos0)))[:2]
    z = max(p[2], pos0[2] + 0.04, carry_tcp_z(held, things, here, held.plan.g.pos[:2], r_held))
    legs = (("back_up", p, np.array([p[0], p[1], z]), R, None),
            ("back_carry", np.array([p[0], p[1], z]), np.array([pos0[0], pos0[1], z]), R, held.plan.R),
            ("back_down", np.array([pos0[0], pos0[1], z]), pos0 + np.array([0.0, 0.0, clear]), held.plan.R, None))
    yield from _legs(ctx, a, legs, cg, v, held.plan.q, v_vert)
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="open")}, "open")
    p, R = arms.fk(a, ctx.q[a])
    p, ax = p.numpy().astype(np.float64), _np(R)[:, 0]
    q1 = p - back * ax
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, q1, R, 1.0, v, cap=10, what="back_out")}, "back_out")
    p, R = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, up]), R, 1.0, 0.015, cap=10, what="back_rise")}, "back_rise")
