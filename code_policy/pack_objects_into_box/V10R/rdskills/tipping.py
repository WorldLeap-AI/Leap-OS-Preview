"""Tipping a held, open-topped container over a narrow, tall target's mouth so that what is in it rolls out over its lip (planning only).

The manner is that of people (and of the official human demonstrations of this kind of task): the container is held from the side with
the fingers level, carried upright to beside the target, and the hand rolls about its own level pointing direction, so the container
tips sideways towards one finger. Rolling about that axis keeps gravity from turning it about the line between the fingertips (the one
rotation a two-finger pinch holds weakly), wherever along its height it is held. This is the same roll as pouring.plan_pour (16 tipping
directions x the side the hand stands on). What this planner adds:

  - it aims the pouring LIP (the point of the rim on the side it tips to), not the middle of the mouth: past ~80 deg the contents roll
    along the low wall and leave over that lip, ~3.5 cm from the middle of a wide cup's mouth. The lip is held a little short of the
    middle of the target's mouth (`back`) and just above it (`lip_up`); what leaves the lip flies on ~1 cm;
  - at every angle the container's hull, the finger pads along their length and the whole hand (cross beam, wrist camera) must clear
    the target's WHOLE measured hull (a KD tree over its points) by a margin (container 6 mm, hand 2 mm); where they do not, the lip
    is raised. plan_pour only checks points near the rim and does not know the hand's cross beam;
  - through the range where things roll out (up to `pour_to`, 115 deg) the lip never rises again as the turn goes on (the container
    comes down onto the mouth, never up into it); after that it may rise again if needed (the wrist camera swings over the rim past
    ~120 deg). info["lip_dz_pour"] = how far above the aim point the lip is in that range: the number to choose a grasp by (a side
    grasp with the hand pitched down 30-40 deg puts the hand's lower edge so low at 90 deg that the lip can only pour from 5-7 cm
    above the mouth and everything flies past: plan once per arm and hand pitch, take the smallest lip_dz_pour);
  - the turn is slow where things roll out (tilt_profile: 0.8 deg per step from 45 to 115 deg, 2 deg per step elsewhere; a fast turn
    throws them against the outside of the mouth), holds at the last angle (130 deg, 10 steps), then the hand rises 4 cm BEFORE it
    turns back upright along the same path, faster (an arm turning back fast lags its reference and would clip the rim);
  - the IK of all candidates is solved in batches (_ik_batch: one call per angle) and the full path is interpolated in joint space
    between IK solutions every third angle: the same plan as solving one by one on 4 of 4 synthetic scenes, 28-45 s -> 3.7 s on CPU.

    cup = tipping.cup_in_hand(est, tcp_pos, R_grasp, width, rim_r)         # the held container's hull, mouth and rim in the hand frame
    vase = tipping.Vase(points, mouth_xyz, rim_r)                          # the target as measured: hull points, top middle of the mouth, rim radius
    plan = tipping.plan_tip(arms, arm, q_upright, R_upright, cup, vase)    # -> TipPlan or None (tipping.plan_tip.why: what stopped each candidate)
    # TipPlan: q_start (container upright above the target), out (one joint target per control step, upright -> last angle, incl. the hold),
    #          up (rising at the last angle), back (turning back upright, raised), p_start / p_back (TCP), info (dir_deg, side, lip_dz_pour, ...)
Run q_start with a checked joint move, then out / up / back with motion.Path. The container is assumed not to move in the fingers, and
the target is only its measured visual hull, never a model of it.

Merged 2026-11-11 from acct2-pour_balls_into_vase (rdskills/scripts/_pour_balls_into_vase_pour.py, the whole file: _rot, _np, tilt_profile,
Cup, Vase, TipPlan, hand_points, plan_tip, _ik_batch, cup_in_hand), bodies unchanged and identical to the task's frozen first version.
Held-out simulation: the frozen version s101 20-29 8/10; the same method before freezing s101 10-19 8/10 and s102 0-9 8/10; every
failure was 1-2 balls bouncing out of the target, none a planning failure. pouring.py is unchanged (liquid from a bottle: mouth-centre
aim, rim-only clearance); for a wide container over a narrow mouth use this planner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import calib
from .motion import densify

TZ = calib.TABLE_Z
UP = np.array([0.0, 0.0, 1.0])


def _rot(axis, ang):
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _np(R):
    return np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)


def tilt_profile(th_end=130.0, fast=2.0, slow=0.8, slow_from=45.0, slow_to=115.0):
    """Cup angles (rad), one per control step: `fast` deg/step outside [slow_from, slow_to), `slow` inside it (the balls roll out there)."""
    out, th = [], 0.0
    while th < th_end - 1e-6:
        out.append(th)
        th += slow if slow_from <= th < slow_to else fast
    out.append(th_end)
    return np.radians(out)


@dataclass
class Cup:
    """The held cup in the hand frame (as grasped, upright): its hull points, the middle of its mouth and its rim radius."""

    body_h: np.ndarray  # (N, 3)
    mouth_h: np.ndarray  # (3,)
    rim_r: float
    width: float  # across the fingers where held (m)


@dataclass
class Vase:
    """The target as measured: hull points (env frame), the middle of its mouth (x, y, z of the top) and the rim radius."""

    points: np.ndarray
    mouth: np.ndarray
    rim_r: float
    tree: object = None
    sub: np.ndarray | None = None  # a few hundred points for the arm-body clearance test

    def __post_init__(self):
        self.tree = cKDTree(self.points)
        P = self.points
        if len(P) > 1500:
            P = P[np.random.default_rng(0).choice(len(P), 1500, replace=False)]
        self.sub = P


@dataclass
class TipPlan:
    arm: int
    p_start: np.ndarray  # TCP with the cup upright above the vase, lip over the aim point (raised as needed)
    R_start: np.ndarray
    q_start: torch.Tensor
    out: list  # joint targets, one per control step, upright -> last angle
    up: list  # rising at the last angle
    back: list  # turning back upright, raised
    p_back: np.ndarray  # TCP when back upright
    info: dict = field(default_factory=dict)


def hand_points(arms, half):
    """Points of the hand in the TCP frame and their radii, with the fingers at `half` from the axis (holding something that wide)."""
    hp = arms.hand_pts.cpu().numpy().astype(np.float64).copy()
    hr = arms.hand_rad.cpu().numpy().astype(np.float64).copy()
    hp[:4, 1] = np.sign(hp[:4, 1]) * (half + 0.5 * calib.FINGER_THICK)
    # the finger pads along their length (a cup tipped over a mouth passes close to it with the low finger)
    extra, er = [], []
    for s in (-1.0, 1.0):
        for t in np.linspace(calib.TIP, calib.TIP - 0.6 * calib.FINGER_LEN, 5):
            extra.append((t, s * (half + 0.5 * calib.FINGER_THICK), 0.0))
            er.append(0.009)
    return np.concatenate([hp, np.array(extra)]), np.concatenate([hr, np.array(er)])


def plan_tip(arms, arm, q_up, R_up, cup: Cup, vase: Vase, back=0.018, lip_up=0.010, clear_cup=0.006, clear_hand=0.002, n_dirs=16,
             profile=None, hold=10, rise=0.04, back_every=4.0, max_dz=0.14, dz_step=0.005, lim=0.06, coarse_every=3, keep=4,
             start_near=None, pour_to=115.0, iters_coarse=40):
    """The whole tipping motion for `arm` holding the cup upright with hand rotation R_up (joints q_up, the cup as grasped).
    Tries n_dirs tipping directions x the two sides the hand can stand on; the hand's yaw is turned about the vertical to point square
    to the tipping direction. back: the lip this far short of the vase mouth's middle (along the tipping direction); lip_up: above the
    vase's top. -> TipPlan or None (plan_tip.why: what stopped each candidate)."""
    R0 = _np(R_up)
    q_up = torch.as_tensor(q_up, dtype=torch.float32)
    ths = tilt_profile() if profile is None else np.asarray(profile)
    nth = len(ths)
    coarse = sorted(set(list(range(0, nth, coarse_every)) + [nth - 1]))
    body = cup.body_h
    if len(body) > 500:
        body = body[np.random.default_rng(1).choice(len(body), 500, replace=False)]
    hp, hr = hand_points(arms, 0.5 * cup.width)
    ax = R0[:, 0]
    yaw_now = math.atan2(ax[1], ax[0])
    why = {}

    def bump(k):
        why[k] = why.get(k, 0) + 1

    vc = vase.points[:, :2].mean(0)
    v_r = float(np.linalg.norm(vase.points[:, :2] - vc, axis=1).max())
    v_top = float(vase.points[:, 2].max())

    def near(Q, r):
        """Which points can be within r of the vase at all (a cylinder around it): the rest needs no tree query."""
        return (np.linalg.norm(Q[:, :2] - vc, axis=1) < v_r + r) & (Q[:, 2] < v_top + r)

    def hits(P, R):
        """Whether the cup or the hand at TCP P, rotation R, comes within its margin of the vase's hull."""
        Pc = P + body @ R.T
        m = near(Pc, clear_cup + 0.003)
        if m.any():
            d, _ = vase.tree.query(Pc[m], k=1, distance_upper_bound=clear_cup + 0.003)
            if (d < clear_cup).any():
                return True
        Ph = P + hp @ R.T
        m = near(Ph, float(hr.max()) + clear_hand + 0.003)
        if not m.any():
            return False
        d, _ = vase.tree.query(Ph[m], k=1, distance_upper_bound=float(hr.max()) + clear_hand + 0.003)
        return bool((d < hr[m] + clear_hand).any())

    pour_rng = [i for i, th in enumerate(ths) if math.radians(60.0) <= th <= math.radians(pour_to)] or [nth - 1]
    i_pour_end = max(c for c in coarse if ths[c] <= math.radians(pour_to) + 1e-6)

    def needed(P_of, R, part):
        """How much the lip must rise for only the cup (part 'cup') or only the hand (part 'hand') to clear the vase at rotation R."""
        dz = 0.0
        while dz <= max_dz:
            P = P_of(dz)
            if part == "cup":
                d, _ = vase.tree.query(P + body @ R.T, k=1, distance_upper_bound=clear_cup + 0.003)
                if not (d < clear_cup).any():
                    return dz
            else:
                d, _ = vase.tree.query(P + hp @ R.T, k=1, distance_upper_bound=float(hr.max()) + clear_hand + 0.003)
                if not (d < hr + clear_hand).any():
                    return dz
            dz += dz_step
        return dz

    geo = []  # per tipping direction x side: the poses along the turn (no IK yet)
    for k in range(n_dirs):
        phi = 2.0 * math.pi * k / n_dirs
        p = np.array([math.cos(phi), math.sin(phi), 0.0])
        kax = np.cross(UP, p)  # rolling about this tips the cup's top towards p
        aim = np.array([vase.mouth[0], vase.mouth[1], vase.mouth[2] + lip_up]) - back * p
        for s in (1.0, -1.0):
            a = s * kax  # the level direction the hand points along
            psi = (math.atan2(a[1], a[0]) - yaw_now + math.pi) % (2.0 * math.pi) - math.pi
            Rs = _rot(UP, psi) @ R0
            lip_h = cup.mouth_h + cup.rim_r * (Rs.T @ p)
            Rths = [_rot(kax, th) @ Rs for th in ths]
            # how high the lip must be above the aim point at each (coarse) angle for everything to clear the vase
            need = {}
            ok = True
            for i in coarse:
                R = Rths[i]
                dz = 0.0
                while dz <= max_dz and hits(aim + dz * UP - R @ lip_h, R):
                    dz += dz_step
                if dz > max_dz:
                    ok = False
                    break
                need[i] = dz
            if not ok:
                bump("vase in the way at every height")
                continue
            # up to the end of the pouring range the lip never rises (it comes down onto the mouth, never up into it; and the balls
            # leave from as low as anything later allows); after it, it rises where the hand needs it (the wrist camera swings over the
            # mouth past ~120 deg) - the balls are out by then
            dz_c = {}
            run = 0.0
            for i in reversed([c for c in coarse if c <= i_pour_end]):
                run = max(run, need[i])
                dz_c[i] = run
            run = dz_c[max(c for c in coarse if c <= i_pour_end)]
            for i in [c for c in coarse if c > i_pour_end]:
                run = max(run, need[i])
                dz_c[i] = run
            dzs = np.zeros(nth)
            for j in range(len(coarse) - 1):  # between coarse samples the larger neighbour (a dip in between was never checked)
                i0, i1 = coarse[j], coarse[j + 1]
                dzs[i0:i1 + 1] = max(dz_c[i0], dz_c[i1])
            dzs[coarse[-1]] = dz_c[coarse[-1]]
            pts = np.array([aim + dzs[i] * UP - Rths[i] @ lip_h for i in range(nth)])
            if min(float(P[2] + (body @ R.T)[:, 2].min()) for P, R in zip(pts[::coarse_every], Rths[::coarse_every])) < TZ + 0.01:
                bump("cup at the table")
                continue
            geo.append({"phi": phi, "s": s, "psi": psi, "Rs": Rs, "lip_h": lip_h, "Rths": np.array(Rths), "pts": pts, "dzs": dzs,
                        "dz_pour": float(max(dzs[i] for i in pour_rng))})
    if not geo:
        plan_tip.why = why
        return None
    # the IK, batched over all candidates at once (one call per angle instead of one per candidate and angle)
    q_near = q_up if start_near is None else torch.as_tensor(start_near, dtype=torch.float32)
    sols = arms.solve_many(arm, [(g["pts"][0], g["Rs"]) for g in geo], q_near, seeds=16, iters=50)
    live = []
    for g, (q0, okq) in zip(geo, sols):
        if okq:
            g["q0"] = q0
            live.append(g)
        else:
            bump("start out of reach")
    if not live:
        plan_tip.why = why
        return None
    Q = torch.stack([g["q0"] for g in live])
    alive = torch.ones(len(live), dtype=torch.bool)
    keys = []  # joints at the coarse angles, all candidates
    for i in coarse:
        Qn, ok = _ik_batch(arms, arm, np.stack([g["pts"][i] for g in live]), np.stack([g["Rths"][i] for g in live]), Q, iters_coarse)
        jump = (Qn - Q).abs().amax(-1) > 0.25 * coarse_every  # a branch flip between neighbouring angles would fling the cup
        for j in torch.nonzero(alive & ~(ok & ~jump)).flatten().tolist():
            bump("tip out of reach at %d deg" % (10 * int(math.degrees(ths[i]) / 10)))
        alive &= ok & ~jump
        Q = torch.where(ok[:, None], Qn, Q)
        keys.append(Q.clone())
    for j, g in enumerate(live):
        g["keys"] = [K[j] for K in keys]
    cands = []
    for g, ok in zip(live, alive.tolist()):
        if ok:
            # a low lip where the balls leave matters most (they scatter when they fall far onto a narrow mouth)
            g["cost"] = abs(g["psi"]) + float((g["q0"] - q_up).abs().max()) + 2.0 * float(g["dzs"][0] - g["dzs"][-1] > 0.10) + 10.0 * g["dz_pour"]
            cands.append(g)
    cands.sort(key=lambda g: g["cost"])
    top = cands[:keep]
    if not top:
        plan_tip.why = why
        return None
    for g in top:
        # one target per angle: the IK at the coarse angles, joints in between interpolated (the turn between them is <= 6 deg)
        traj = [g["keys"][0]]
        for j in range(len(coarse) - 1):
            n = coarse[j + 1] - coarse[j]
            for st in range(1, n + 1):
                traj.append(g["keys"][j] + (g["keys"][j + 1] - g["keys"][j]) * (st / n))
        pts, Rths, q0, s, phi, psi, Rs, lip_h, dzs = g["pts"], g["Rths"], g["q0"], g["s"], g["phi"], g["psi"], g["Rs"], g["lip_h"], g["dzs"]
        Qc = torch.stack(traj[::3] + [traj[-1]])
        if not bool(arms.clear(arm, Qc, table_margin=0.005, obstacles=vase.sub, obstacle_margin=0.004, static=True, half=0.5 * cup.width).all()):
            bump("arm body at the vase or table")
            continue
        # rise at the last angle, then back upright along the same angles (raised), faster
        p_end, R_end = pts[-1], Rths[-1]
        up, qq, okr = [], traj[-1], True
        nr = max(2, int(math.ceil(rise / 0.008)))
        for j in range(1, nr + 1):
            qq, okf = arms.follow(arm, torch.tensor(p_end + UP * rise * j / nr, dtype=torch.float32), torch.tensor(R_end, dtype=torch.float32), qq, iters=30)
            if not okf:
                okr = False
                break
            up.append(qq)
        if not okr:
            bump("no rise after the turn")
            continue
        bk = []
        idx = list(np.arange(nth - 1, -1, -back_every).round().astype(int))
        if idx[-1] != 0:
            idx.append(0)
        for i in idx[1:]:
            qn, okf = arms.follow(arm, torch.tensor(pts[i] + UP * rise, dtype=torch.float32), torch.tensor(Rths[i], dtype=torch.float32), qq, iters=30)
            if not okf or float((qn - qq).abs().max()) > 0.4:
                okr = False
                break
            qq = qn
            bk.append(qq)
        if not okr:
            bump("no way back upright")
            continue
        out = densify(q0, traj, lim) + [traj[-1]] * hold
        i90 = int(np.argmin(np.abs(ths - math.radians(90.0))))
        aim90 = np.array([vase.mouth[0], vase.mouth[1], vase.mouth[2] + lip_up]) - back * np.array([math.cos(phi), math.sin(phi), 0.0])
        R90 = Rths[i90]
        lim_by = {part: round(needed(lambda dz: aim90 + dz * UP - R90 @ lip_h, R90, part), 3) for part in ("cup", "hand")}
        plan_tip.why = why
        return TipPlan(arm, pts[0], Rs, q0, out, densify(traj[-1], up, lim), densify(up[-1], bk, 0.09), pts[0] + UP * rise,
                       {"dir_deg": round(math.degrees(phi), 1), "side": s, "yaw_deg": round(math.degrees(psi), 1), "steps": len(out),
                        "lip_dz_start": round(float(dzs[0]), 3), "lip_dz_pour": round(g["dz_pour"], 3),
                        "lip_dz_end": round(float(dzs[-1]), 3), "at90_needs": lim_by, "aim": np.round(pts[0], 3).tolist(), "n_ok": len(cands),
                        "cost": round(float(g["cost"]), 3)})
    plan_tip.why = why
    return None


def _ik_batch(arms, arm, P, R, Q0, iters, pos_tol=0.003, rot_tol=0.03):
    """Arms.follow for a batch: TCP positions P (B, 3), rotations R (B, 3, 3), each from its own joints Q0 (B, 6). -> (Q, ok (B,))"""
    P = torch.as_tensor(np.asarray(P), dtype=torch.float32)
    R = torch.as_tensor(np.asarray(R), dtype=torch.float32)
    pb = (P - arms.base[arm]) @ arms.BR  # BR^T v for each row
    rb = arms.BR.T @ R
    q, pe, re = arms.kin.ik(Q0, pb, rb, arms.q_lo, arms.q_hi, iters=iters)
    return q, (pe < pos_tol) & (re < rot_tol)


def cup_in_hand(est, pos, R, width, rim_r):
    """The cup's hull, mouth and rim in the hand frame for a grasp at TCP pos with rotation R (the cup assumed not to move in the fingers)."""
    R = _np(R)
    pos = np.asarray(pos, dtype=np.float64)
    mouth = np.array([est.centre[0], est.centre[1], est.table_z + est.height])
    return Cup((est.points - pos) @ R, R.T @ (mouth - pos), float(rim_r), float(width))
