"""Geometry, motions and the two-arm plan of scripts/insert_key.py (its private helper; adapted from an earlier mesh-based expert, with
every object fact replaced by what the episode measures).

The key's frame (as measured, see _insert_key_see.key_top): origin at the centre of its bow (the round head), z_k from the tip
towards the bow, x_k towards the side of the shaft that carries the bits, y_k = z_k x x_k. Lying on the table y_k is vertical.
The keyhole (_insert_key_see.keyhole_top): the centre of its round part on the lock's top face and the heading of its slit.

The plan (one per episode, `Plan.choose`):
  A (the arm on the key's side) takes the shaft from above at the middle of the key's length (fingers across the shaft, which centres
  it and lines x_k up with the fingers), lifts it and brings it level, on edge (x_k vertical), bow towards B, to a meeting point
  between the arms.
  B (the other arm) comes level along the key's axis from the bow's end and closes on the bow's flat faces (closing axis horizontal:
  a soft two-finger grip holds a weight best that way); A opens and backs off.
  B stands the key up (a turn about its closing axis), x_k along the slit, carries it over the keyhole, looks at where the tip
  really is, puts the tip into the hole, straightens, goes down until it is stopped deep in the hole and turns it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from .. import calib
from ..motion import JointMove

TZ = calib.TABLE_Z
TIP = calib.TIP


# ------------------------------------------------------------------ frames
def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_axis(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def frame(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def hand_rot(approach, closing):
    """TCP rotation: x = approach (where the fingers point), y = closing axis, z = x cross y."""
    d = np.asarray(approach, float)
    d = d / np.linalg.norm(d)
    c = np.asarray(closing, float)
    c = c - d * np.dot(c, d)
    c = c / np.linalg.norm(c)
    return np.stack([d, c, np.cross(d, c)], 1)


def key_standing(p, xk_yaw):
    """Bow up (z_k = +z), x_k at this heading."""
    return frame(rot_z(xk_yaw), p)


def rot_log(R):
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if ang < 1e-9:
        return np.array([0.0, 0.0, 1.0]), 0.0
    if math.pi - ang < 1e-6:
        M = (R + np.eye(3)) / 2
        k = int(np.argmax(np.diag(M)))
        axis = M[:, k] / math.sqrt(max(M[k, k], 1e-12))
        return axis / np.linalg.norm(axis), ang
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return axis, ang


def pose_poses(G0, G1, step_m=0.01, step_rad=0.12):
    axis, ang = rot_log(G1[:3, :3] @ G0[:3, :3].T)
    dist = float(np.linalg.norm(G1[:3, 3] - G0[:3, 3]))
    n = max(1, int(math.ceil(max(dist / step_m, ang / step_rad))))
    return [(G0[:3, 3] + (k / n) * (G1[:3, 3] - G0[:3, 3]), rot_axis(axis, ang * k / n) @ G0[:3, :3]) for k in range(1, n + 1)]


def ease_poses(poses, n_ease=4):
    """Extra poses at both ends of a pose list: the speed ramps up and down."""
    if len(poses) < 2:
        return poses
    out = []

    def mid(a, b, f):
        (p0, R0), (p1, R1) = a, b
        axis, ang = rot_log(R1 @ R0.T)
        return (p0 + f * (p1 - p0), rot_axis(axis, ang * f) @ R0)

    for i, pr in enumerate(poses):
        if (i < n_ease or i >= len(poses) - n_ease) and i > 0:
            for f in (0.33, 0.67):
                out.append(mid(poses[i - 1], pr, f))
        out.append(pr)
    return out


def line_poses(p0, p1, R, v, v_end=None, end_len=0.0):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = float(np.linalg.norm(p1 - p0))
    s, out = 0.0, []
    v_end = v_end or v
    while s < length - 1e-9:
        s = min(length, s + (v_end if length - s <= end_len else v))
        out.append((p0 + (p1 - p0) * (s / max(length, 1e-9)), R))
    return out or [(p1, R)]


# ------------------------------------------------------------------ IK
def follow(arms, arm, p, R, q0, iters=40):
    """IK from a nearby solution (staying on its branch): (q, ok, position error m)."""
    pb, rb = arms._targets(arm, torch.as_tensor(np.asarray(p), dtype=torch.float32), torch.as_tensor(np.asarray(R), dtype=torch.float32))
    q, pe, re = arms.kin.ik(torch.as_tensor(q0, dtype=torch.float32)[None], pb[None], rb[None], arms.q_lo, arms.q_hi, iters=iters)
    return q[0], bool(pe[0] < 0.002 and re[0] < 0.02), float(pe[0])


def solve(arms, arm, p, R, q_near, seeds=32, iters=60, tries=2):
    q = None
    for _ in range(tries):
        q, ok = arms.solve(arm, torch.as_tensor(np.asarray(p), dtype=torch.float32), torch.as_tensor(np.asarray(R), dtype=torch.float32), q_near,
                           seeds=seeds, iters=iters)
        if ok:
            q, _, _ = follow(arms, arm, p, R, q, iters=40)
            return q, True
    return q, False


def tcp_T(arms, arm, q):
    p, R = arms.fk(arm, q)
    return frame(R.cpu().numpy().astype(np.float64), p.cpu().numpy().astype(np.float64))


# ------------------------------------------------------------------ motions (step(q, grip) -> target, gripper command, done)
class PosePath:
    """Through TCP poses solved ahead (each from the previous solution), one per step."""

    def __init__(self, arms, arm, q0, poses, grip, settle_tol=0.01, cap=30, what="path", iters=40):
        self.grip, self.settle_tol, self.cap, self.what = grip, settle_tol, cap, what
        q, ok = torch.as_tensor(q0, dtype=torch.float32), True
        self.traj, self.err = [], 0.0
        for p, R in poses:
            q, good, pe = follow(arms, arm, p, R, q, iters)
            ok &= good
            self.err = max(self.err, pe)
            self.traj.append(q)
        self.ok = ok
        self.i, self.t = 0, 0

    def step(self, q, grip):
        self.t += 1
        ref = self.traj[min(self.i, len(self.traj) - 1)]
        self.i += 1
        done = self.i >= len(self.traj) and (float((self.traj[-1] - q).abs().max()) < self.settle_tol or self.t >= self.cap + len(self.traj))
        return ref, self.grip, done

    @property
    def goal_q(self):
        return self.traj[-1]


class GuardedPath:
    """Through solved poses, waiting for the TCP to follow: if the measured TCP stays more than `lag` m behind the last command for
    `patience` steps, it stops (blocked = True). Contact is felt as the arm being held back (the joints' own position error)."""

    def __init__(self, arms, arm, q0, poses, grip, lag=0.003, patience=4, what="guarded"):
        self.arms, self.arm, self.grip, self.lag, self.patience, self.what = arms, arm, grip, lag, patience, what
        q, ok = torch.as_tensor(q0, dtype=torch.float32), True
        self.traj, self.pts = [], []
        for p, R in poses:
            q, good, _ = follow(arms, arm, p, R, q, 40)
            ok &= good
            self.traj.append(q)
            self.pts.append(np.asarray(p, float))
        self.ok = ok
        self.i, self.t, self.stuck, self.blocked = 0, 0, 0, False

    def step(self, q, grip):
        self.t += 1
        p_now = self.arms.fk(self.arm, q)[0].cpu().numpy()
        if self.i > 0 and np.linalg.norm(p_now - self.pts[self.i - 1]) > self.lag:
            self.stuck += 1
            if self.stuck >= self.patience:
                self.blocked = True
                return self.traj[self.i - 1], self.grip, True
            return self.traj[self.i - 1], self.grip, False
        self.stuck = 0
        if self.i >= len(self.traj):
            return self.traj[-1], self.grip, True
        ref = self.traj[self.i]
        self.i += 1
        return ref, self.grip, False

    @property
    def goal_q(self):
        return self.traj[-1]


class SoftJointMove(JointMove):
    """A joint move with a low acceleration: for a hand holding the key (fast starts and stops turn it in the fingers)."""

    def __init__(self, *a, acc=0.006, **k):
        super().__init__(*a, **k)
        self.acc = acc


# ------------------------------------------------------------------ the key as measured
@dataclass
class Key:
    K0: np.ndarray  # 4x4 key frame lying on the table (origin = bow centre)
    L: float  # tip distance from the origin along -z_k
    R_bow: float  # bow radius (in the x_k z_k plane)
    w: float  # shaft width
    grip_zk: float  # where A holds the shaft (z_k coordinate): the middle of the key's length
    info: dict = field(default_factory=dict)


@dataclass
class Hole:
    p: np.ndarray  # centre of the keyhole's round part on the top face (x, y, z_top)
    yaw: float  # heading of the slit (from the round part outwards)
    info: dict = field(default_factory=dict)


def open_cmd(gap):
    return float(min(1.0, (gap / 2 + 0.01) / 0.054))


class Plan:
    """Both arms' routes for one episode (pure planning; no motion). Parameters as in the held-out runs."""

    V_MOVE = 0.12
    V_CARRY = 0.06
    V_CARRY_B = 0.05
    ACC_B = 0.006
    V_DOWN = 0.010
    V_END = 0.004
    V_INSERT = 0.002
    GRASP_CLEAR = 0.002  # fingertips above the table when A closes
    A_LIFT = 0.10
    A_LOW = 0.075  # A's TCP stays this high over the table while it carries the key
    ROLL_UP = 0.04
    B_ZK = 0.002  # B's TCP this far past the bow's centre towards the bow's end
    HAND_X, HAND_Y, HAND_Z = 0.0, -0.20, TZ + 0.115  # meeting point (bow centre), between the arms
    PRE_BACK = 0.06
    RETREAT = 0.07
    STAND_STEP = 0.09
    INSERT_ABOVE = 0.012  # tip above the top face before going in
    FINGER_CLEAR = 0.006  # [src:hand-set] B's fingertips stay this far above the face while the key goes in
    TURN = math.radians(-60.0)  # the turn: clockwise seen from above (the usual way a key turns)
    TURN_STEPS = 15
    ALPHAS = (90.0, 75.0, 105.0, 60.0, 120.0, 45.0, 30.0)  # bow heading at the meeting point: 90 = at B (along x), 0 = at the robot

    def __init__(self, arms, A, key: Key, hole: Hole, q_home):
        self.arms, self.A, self.B = arms, A, 1 - A
        self.key, self.hole, self.q_home = key, hole, q_home
        self.route = None
        self.log = []

    # -------------------------------------------------------------- pieces
    def grasp_A(self, sgn, key=None):
        key = key or self.key
        K0 = key.K0
        g = K0[:3, 3] + key.grip_zk * K0[:3, 2]
        G0 = frame(hand_rot((0, 0, -1), sgn * K0[:3, 0]), (g[0], g[1], TZ + TIP + self.GRASP_CLEAR))
        return G0, inv(G0) @ K0

    def _jmove_ok(self, arm, q0, q1, min_z):
        for f in np.linspace(0, 1, 11):
            p, _ = self.arms.fk(arm, q0 + (q1 - q0) * float(f))
            if float(p[2]) < min_z:
                return False
        return True

    def a_route(self, sa, K_H, q_from, key=None):
        """A: grasp (closing sign sa), straight up, one joint move to above the meeting pose, down onto it.
        -> dict(G0, T_KA, q_up, q_roll, q_h, cost) or None."""
        G0, T_KA = self.grasp_A(sa, key)
        G1 = K_H @ inv(T_KA)
        q_g, ok = solve(self.arms, self.A, G0[:3, 3], G0[:3, :3], q_from)
        if not ok:
            return None
        Gup = frame(G0[:3, :3], G0[:3, 3] + (0, 0, self.A_LIFT))
        q_up, ok, _ = follow(self.arms, self.A, Gup[:3, 3], Gup[:3, :3], q_g, iters=40)
        if not ok:
            return None
        Groll = frame(G1[:3, :3], G1[:3, 3] + (0, 0, self.ROLL_UP))
        q_roll, ok = solve(self.arms, self.A, Groll[:3, 3], Groll[:3, :3], q_up)
        if not ok or not self._jmove_ok(self.A, q_up, q_roll, TZ + self.A_LOW):
            return None
        q_h, ok, _ = follow(self.arms, self.A, G1[:3, 3], G1[:3, :3], q_roll, iters=60)
        if not ok:
            return None
        return {"G0": G0, "T_KA": T_KA, "G1": G1, "q_g": q_g, "q_up": q_up, "q_roll": q_roll, "q_h": q_h,
                "cost": float((q_roll - q_up).abs().max())}

    def keyhole_axis(self, yaw=None):
        return np.array(self.hole.p, dtype=np.float64), (self.hole.yaw if yaw is None else yaw)

    def z_above(self):
        """Key origin height with the tip INSERT_ABOVE over the top face."""
        return float(self.hole.p[2]) + self.INSERT_ABOVE + self.key.L

    def max_deep(self, T_KB):
        """How far below the face the tip may go: until B's fingertips (robot model: TIP along the approach axis, through the grasp
        T_KB) are FINGER_CLEAR above the face. The key's measured length L and where B holds it, nothing about the hole."""
        tip_k = inv(T_KB) @ np.array([TIP, 0.0, 0.0, 1.0])  # the fingertip point in the key's frame (z_k: along the key, bow up)
        below = -float(tip_k[2])  # fingertips this far below the key's origin (the bow centre) when it stands
        return self.key.L - below - self.FINGER_CLEAR

    def insert_ok(self, T_KB, q_from):
        """B over the keyhole and turned at depth, for the slit heading and +-30 deg (the heading estimate can be off)."""
        p_axis, yaw0 = self.keyhole_axis()
        z_deep = float(self.hole.p[2]) - self.max_deep(T_KB) + self.key.L
        for yaw in (yaw0, yaw0 - 0.52, yaw0 + 0.52):
            G2 = key_standing((p_axis[0], p_axis[1], self.z_above()), yaw) @ inv(T_KB)
            q2, ok = solve(self.arms, self.B, G2[:3, 3], G2[:3, :3], q_from)
            if not ok:
                return False
            Gt = key_standing((p_axis[0], p_axis[1], z_deep), yaw + self.TURN) @ inv(T_KB)
            _, ok, _ = follow(self.arms, self.B, Gt[:3, 3], Gt[:3, :3], q2, iters=80)
            if not ok:
                return False
        return True

    def b_route(self, sb, K_H, d, q_from):
        """B: level, along the key's axis from the bow's end, fingers across the bow's faces (closing +-y_k, horizontal); then the
        stand-up (a turn about y_k through the bow) to bow up with x_k along the slit. -> dict or None."""
        H = K_H[:3, 3]
        yk = K_H[:3, 1]
        GB = frame(hand_rot(-d, sb * yk), H + self.B_ZK * d)
        T_KB = inv(GB) @ K_H
        Gpre = frame(GB[:3, :3], GB[:3, 3] + self.PRE_BACK * d)
        q_pre, ok = solve(self.arms, self.B, Gpre[:3, 3], Gpre[:3, :3], q_from)
        if not ok:
            return None
        q_g, ok, _ = follow(self.arms, self.B, GB[:3, 3], GB[:3, :3], q_pre, iters=60)
        if not ok:
            return None
        K_up = frame(rot_z(self.hole.yaw), H + (0, 0, 0.02))
        G_up = K_up @ inv(T_KB)
        q_ins, ok = solve(self.arms, self.B, G_up[:3, 3], G_up[:3, :3], q_g)
        if not ok or not self.insert_ok(T_KB, q_ins):
            return None
        poses = ease_poses(pose_poses(GB, G_up, step_m=0.005, step_rad=self.STAND_STEP))
        stand = PosePath(self.arms, self.B, q_g, poses, 0.0, iters=80, settle_tol=0.01, cap=8, what="B_stand_up")
        if not stand.ok:
            return None
        return {"GB": GB, "T_KB": T_KB, "q_pre": q_pre, "q_g": q_g, "stand": stand, "K_up": K_up,
                "cost": float((q_pre - torch.as_tensor(q_from)).abs().max() + (stand.goal_q - q_g).abs().max())}

    def choose(self):
        """In order of preference (bow heading, height) the first meeting pose both arms can do. The key there is level, on edge
        (y_k level, x_k vertical), bow towards B (z_k = d)."""
        home = self.q_home
        sideB = 1.0 if self.B == 1 else -1.0
        order = []
        if self.A == 1:
            order += [(self.HAND_Z + 0.03, 45.0), (self.HAND_Z + 0.03, 30.0), (self.HAND_Z + 0.03, 60.0), (self.HAND_Z, 45.0)]
        else:
            order += [(self.HAND_Z + 0.03, 45.0), (self.HAND_Z + 0.03, 30.0), (self.HAND_Z, 45.0), (self.HAND_Z + 0.03, 60.0)]
        order += [(self.HAND_Z + 0.03, al) for al in self.ALPHAS] + [(self.HAND_Z, al) for al in self.ALPHAS]
        order += [(self.HAND_Z - 0.03, al) for al in self.ALPHAS]
        seen = set()
        for hz, al in order:
            if (hz, al) in seen:
                continue
            seen.add((hz, al))
            a = math.radians(al)
            d = np.array([sideB * math.sin(a), -math.cos(a), 0.0])
            H = np.array([sideB * self.HAND_X, self.HAND_Y, hz])
            for sy in (-sideB, sideB):
                yk = sy * np.cross((0, 0, 1), d)
                xk = np.cross(yk, d)
                K_H = frame(np.stack([xk, yk, d], 1), H)
                ra = [r for r in (self.a_route(sa, K_H, home[self.A]) for sa in (1.0, -1.0)) if r is not None]
                if not ra:
                    continue
                rb = None
                for sb in (-1.0, 1.0):
                    rb = self.b_route(sb, K_H, d, home[self.B])
                    if rb is not None:
                        break
                if rb is None:
                    continue
                A_r = min(ra, key=lambda r: r["cost"])
                self.log.append(f"meeting alpha {al:.0f} z {hz - TZ:.3f} y_k {sy:+.0f}")
                self.route = {"K_H": K_H, "d": d, "H": H, "A": A_r, "B": rb}
                return self.route
        self.log.append("no meeting pose")
        return None
