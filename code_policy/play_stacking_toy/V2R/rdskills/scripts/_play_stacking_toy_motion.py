"""Grasp, carry and drop for the peg-toy script (play_stacking_toy). A flat piece with a hole in its middle is taken from above across
two parallel faces (the fingers centre it along the closing axis), carried with the hand's tilt unchanged (it stays level), turned
about the vertical so that the closing axis is across the row of pegs (the fingers never reach a neighbouring peg), lowered until
its underside is just above the peg's tip with its hole on the peg's axis, and let go: it falls onto the tip and slides down.

Inputs: the piece's footprint and centre (vision), the peg's axis and tip (vision), the robot model. The joints are servoed onto the
drop pose with an integral term on the measured joints (the arm sags under load); nothing here reads the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from rdskills import calib, grasp as G
from rdskills.kin import hand_rot
from rdskills.motion import Grip, Hold, JointMove, Line, safe_joint_move

TZ = calib.TABLE_Z
TIP = calib.TIP


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------------- where to take a flat piece


@dataclass
class Chord:
    phi: float  # heading of the closing axis
    d: float  # offset of the closing line from the centre, across it
    cu: float  # middle of the chord along the closing axis, from the centre (the hand centres the piece there)
    width: float  # widest material between the fingers
    flat: float  # how far the two contact faces are from parallel (m)
    ext: float  # largest extent of the piece across the closing axis, from the centre (along the peg row when it is put down)
    cost: float
    info: dict = field(default_factory=dict)

    def tcp_xy(self, centre):
        u = np.array([math.cos(self.phi), math.sin(self.phi)])
        v = np.array([-math.sin(self.phi), math.cos(self.phi)])
        return np.asarray(centre, dtype=np.float64) + self.cu * u + self.d * v


def chords(points, centre, max_width=0.072, pad_half=0.0065, finger_half=0.012, step_deg=3.0, ext_max=None, n=8):
    """Two-finger chords on a flat outline (points (N, 2) on the table, the filled footprint): closing axis at heading phi, closing line
    offset d from the centre; contact faces parallel within a few mm over the pad width; nothing of the piece where the fingers come
    down. Cost: off-centre lines (the hole must stay near the hand's axis), non-parallel faces, wide grasps.
    ext_max: the piece's half extent across the closing axis (along the peg row at the drop) must stay below it."""
    P = np.asarray(points, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    out = []
    for phi in np.radians(np.arange(0.0, 180.0, step_deg)):
        u = np.array([math.cos(phi), math.sin(phi)])
        v = np.array([-math.sin(phi), math.cos(phi)])
        pu, pv = P @ u, P @ v
        ext = float(np.abs(pv).max())
        if ext_max is not None and ext > ext_max:
            continue
        for d in np.arange(-0.015, 0.01501, 0.0015):
            band = np.abs(pv - d) < pad_half
            if band.sum() < 20:
                continue
            los, his = [], []
            for a0, a1 in ((-pad_half, -pad_half / 3), (-pad_half / 3, pad_half / 3), (pad_half / 3, pad_half)):
                s = band & (pv - d >= a0) & (pv - d < a1)
                if s.sum() < 4:
                    break
                los.append(float(pu[s].min()))
                his.append(float(pu[s].max()))
            if len(los) < 3:
                continue
            lo, hi = min(los), max(his)
            width = hi - lo
            if width > max_width or width < 0.008:
                continue
            flat = (max(los) - min(los)) + (max(his) - min(his))
            col = np.abs(pv - d) < finger_half
            if (col & ((pu > hi + 0.002) | (pu < lo - 0.002))).any():  # material where a finger comes down
                continue
            cu = 0.5 * (lo + hi)
            cost = 8.0 * flat + 4.0 * abs(d) + 2.0 * abs(cu) + 0.5 * width + 0.3 * ext
            out.append(Chord(float(phi), float(d), float(cu), float(width), float(flat), ext, float(cost)))
    out.sort(key=lambda c: c.cost)
    keep = []
    for c in out:
        if any(abs(wrap(2 * (c.phi - k.phi))) < math.radians(16) and abs(c.d - k.d) < 0.004 for k in keep):
            continue
        keep.append(c)
        if len(keep) >= n:
            break
    return keep


# ---------------------------------------------------------------------- planning one piece: grasp + drop on its peg


@dataclass
class Plan:
    arm: int
    chord: Chord
    tilt: float
    ang: float  # hand yaw at the grasp (closing-axis heading, incl. flip)
    dyaw: float  # turn about the vertical between grasp and drop
    R: torch.Tensor
    Rp: torch.Tensor
    tcp: np.ndarray
    pre: np.ndarray
    lift: np.ndarray
    over: np.ndarray
    drop: np.ndarray
    q: torch.Tensor
    q_pre: torch.Tensor
    q_lift: torch.Tensor
    q_over: torch.Tensor
    q_drop: torch.Tensor
    half: float  # finger half opening on approach
    cost: float
    outward: bool = False  # at the drop the wrist camera sticks out away from the other arm's half of the row

    @property
    def info(self):
        return {"arm": self.arm, "phi_deg": round(math.degrees(self.chord.phi), 1), "ang_deg": round(math.degrees(self.ang), 1), "tilt_deg": round(math.degrees(self.tilt)),
                "dyaw_deg": round(math.degrees(self.dyaw)), "d_mm": round(1000 * self.chord.d, 1), "cu_mm": round(1000 * self.chord.cu, 1),
                "w_mm": round(1000 * self.chord.width, 1), "flat_mm": round(1000 * self.chord.flat, 1), "ext_mm": round(1000 * self.chord.ext, 1),
                "tcp": np.round(self.tcp, 4).tolist(), "drop": np.round(self.drop, 4).tolist(), "cost": round(self.cost, 3), "out": self.outward}


TILTS = (0.0, math.radians(15), -math.radians(15), math.radians(25), -math.radians(25), math.radians(35), -math.radians(35))


def plan_piece(arms, arm, q_now, centre, chords_, h, peg_xy, peg_tip, row_dir, carry_bottom, gap=0.003, zf=0.0035, pre_d=0.06,
               tilts=TILTS, other_mask=None, head=None, max_jump=1.0, out_sign=0.0, bias=(0.0, 0.0)):
    """The cheapest (chord, hand flip, tilt, end yaw) for which the pre-grasp, grasp, lift, over-peg and drop poses all have IK
    solutions on one branch. centre: the piece's centre (= its hole) on the table; h: its thickness; peg_xy / peg_tip: the axis and the
    tip height (z); row_dir: heading of the peg row; carry_bottom: z the piece's underside keeps while carried. out_sign: +1 / -1 prefer the
    drop pose whose wrist camera (8.65 cm out along link6 z) points along +row / -row, away from the other arm. bias: the hole is put this
    far (x, y) off the axis, the same way for every piece, so that all pieces of a peg rest against the same side of it (the hole has
    some play around the peg). -> Plan or None."""
    centre = np.asarray(centre, dtype=np.float64)
    peg_xy = np.asarray(peg_xy, dtype=np.float64)
    hole_bottom = np.array([centre[0], centre[1], TZ])
    target = np.array([peg_xy[0] + bias[0], peg_xy[1] + bias[1], peg_tip + gap])
    qn = torch.as_tensor(q_now, dtype=torch.float32)
    for tilt_set in ((0.0,), tuple(t for t in tilts if t != 0.0)):
        combos, poses = [], []
        for ci, ch in enumerate(chords_):
            g_xy = ch.tcp_xy(centre)
            half = 0.5 * ch.width + 0.0075
            clutter = 0.0
            if other_mask is not None and head is not None:
                gg = G.Grasp(np.array([g_xy[0], g_xy[1], TZ + zf + TIP]), ch.phi, half, ch.width, 0.0, zf)
                clutter = G.clutter(gg, head, other_mask)
            for flip in (0.0, math.pi):
                ang = wrap(ch.phi + flip)
                for tilt in tilt_set:
                    R = hand_rot(ang, tilt)
                    Rn = R.numpy().astype(np.float64)
                    a = Rn[:, 0]
                    f = np.array([g_xy[0], g_xy[1], TZ + zf + 0.011 * abs(math.sin(tilt))])
                    tcp = f - a * TIP
                    pre = tcp - a * pre_d
                    lift = tcp + np.array([0.0, 0.0, (carry_bottom - TZ)])
                    for side in (math.pi / 2, -math.pi / 2):
                        ang_p = wrap(row_dir + side)
                        dyaw = wrap(ang_p - ang)
                        Rz = rz(dyaw)
                        Rp = Rz @ Rn
                        drop = target + Rz @ (tcp - hole_bottom)
                        over = drop + np.array([0.0, 0.0, carry_bottom - target[2]])
                        k0 = len(poses)
                        Rt, Rpt = torch.tensor(Rn, dtype=torch.float32), torch.tensor(Rp, dtype=torch.float32)
                        poses += [(pre, Rt), (tcp, Rt), (lift, Rt), (over, Rpt), (drop, Rpt)]
                        combos.append((ci, ch, flip, ang, tilt, dyaw, Rt, Rpt, tcp, pre, lift, over, drop, half, clutter, k0))
        if not poses:
            return None
        sol = arms.solve_many(arm, poses, qn, seeds=10, iters=50)
        best = None
        for ci, ch, flip, ang, tilt, dyaw, Rt, Rpt, tcp, pre, lift, over, drop, half, clutter, k0 in combos:
            (qp, okp), (q, ok), (ql, okl), (qo, oko), (qd, okd) = sol[k0:k0 + 5]
            if not (okp and ok and okl and oko and okd):
                continue
            if float((qp - q).abs().max()) > max_jump or float((ql - q).abs().max()) > max_jump or float((qd - qo).abs().max()) > max_jump:
                continue
            if not bool(arms.clear(arm, torch.stack((qp, ql, qo)), table_margin=0.01).all()):
                continue
            move = float((qp - qn).abs().max()) + 0.5 * float((qo - ql).abs().max())
            cz = Rpt.numpy()[:2, 2]
            outward = out_sign != 0.0 and out_sign * float(cz @ np.array([math.cos(row_dir), math.sin(row_dir)])) > 0.5
            cost = (ch.cost + 0.4 * clutter + 0.004 * abs(math.degrees(tilt)) + 0.02 * move + 0.0005 * abs(math.degrees(dyaw))
                    + (0.0 if outward or out_sign == 0.0 else 0.03))
            if best is None or cost < best.cost:
                best = Plan(arm, ch, tilt, ang, dyaw, Rt, Rpt, tcp, pre, lift, over, drop, q, qp, ql, qo, qd, half, cost, outward)
        if best is not None:
            return best
    return None


def hover_pose(arms, arm, q_now, xy, top_z, angs, heights=(0.085, 0.11, 0.06), tilts=((0.0,), (0.35, -0.35), (0.6, -0.6))):
    """A hand-down pose above a piece for a close wrist look (the wrist camera then sees it from ~16 cm, 30 deg off vertical); far out on
    the table, where the arm cannot point straight down, the hand leans (as the grasp will). -> (q, ang, tcp) or None."""
    qn = torch.as_tensor(q_now, dtype=torch.float32)
    for tilt_set in tilts:
        poses, meta = [], []
        for hz in heights:
            for ang in angs:
                for tilt in tilt_set:
                    R = hand_rot(ang, tilt)
                    a = R[:, 0].numpy().astype(np.float64)
                    tcp = np.array([xy[0], xy[1], top_z + hz]) - a * TIP  # the fingertips hz above the piece's top, over its middle
                    poses.append((tcp, R))
                    meta.append((ang, tcp))
        sol = arms.solve_many(arm, poses, qn, seeds=10, iters=50)
        best = None
        for (q, ok), (ang, tcp) in zip(sol, meta):
            if not ok or not bool(arms.clear(arm, q[None], table_margin=0.01)[0]):
                continue
            move = float((q - qn).abs().max())
            if best is None or move < best[0] - 0.05:
                best = (move, q, ang, tcp)
        if best is not None:
            return best[1:]
    return None


# ---------------------------------------------------------------------- motions


class Servo:
    """Hold a joint goal precisely: command = goal + integrated error (the arm sags under what it holds), until the measured joints are
    within tol of the goal for two steps, or cap steps."""

    def __init__(self, goal, grip, tol=0.0012, gain=0.5, cap=24, min_t=2, what="servo"):
        self.goal = torch.as_tensor(goal, dtype=torch.float32)
        self.grip, self.tol, self.gain, self.cap, self.min_t, self.what = grip, tol, gain, cap, min_t, what
        self.acc = torch.zeros_like(self.goal)
        self.t, self.ok, self.err = 0, 0, 9.0

    def step(self, q, grip):
        self.t += 1
        err = self.goal - q
        self.err = float(err.abs().max())
        self.acc = (self.acc + self.gain * err).clamp(-0.05, 0.05)
        self.ok = self.ok + 1 if self.err < self.tol else 0
        done = (self.ok >= 2 and self.t >= self.min_t) or self.t >= self.cap
        return self.goal + self.acc, self.grip, done

    @property
    def goal_q(self):
        return self.goal


def line(arms, arm, q0, p0, p1, R0, grip, R1=None, v=0.012, lim=0.06, cap=80, what="line", **kw):
    """A Cartesian line; if the IK cannot follow it, a joint move to the end pose solved separately."""
    m = Line(arms, arm, q0, p0, p1, R0, grip, v=v, R1=R1, lim=lim, cap=cap, what=what, **kw)
    if m.ok:
        return m
    q1, ok = arms.solve(arm, tuple(p1), R1 if R1 is not None else R0, q0, seeds=24, iters=60)
    return JointMove(q1, grip, v=lim, tol=0.015, cap=cap, what=what + "_joint")


def run_until_out(ctx, arm, motion, inside, on_out, stop=False):
    """Run one arm's motion (like ctx.run) and call on_out() once in the step its hand leaves the region inside(xy); stop: end the motion
    there (the next motion starts from where the hand is)."""
    fired = False
    while True:
        target, cmd, done = motion.step(ctx.q[arm], float(ctx.grip[arm]))
        ctx.tq[arm] = torch.as_tensor(target, dtype=torch.float32).clone()
        ctx.tg[arm] = float(cmd)
        if not fired:
            p, _ = ctx.arms.fk(arm, ctx.q[arm])
            if not inside(p.numpy()[:2]):
                on_out()
                fired = True
                if stop:
                    break
        if done:
            break
        yield
    if not fired:
        on_out()


__all__ = ["Chord", "chords", "Plan", "plan_piece", "hover_pose", "Servo", "line", "run_until_out", "wrap", "rz", "Grip", "Hold", "JointMove",
           "safe_joint_move"]
