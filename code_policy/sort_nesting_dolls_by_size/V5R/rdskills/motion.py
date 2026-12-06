"""Motion primitives: every one has step(q, grip) -> (joint target (6,), gripper command, done) for one arm, and a `what` label.

Harvested from number.expert (JointMove, Line, Grip), general_pickup (dense_line, Hold), insert_tubes / fasten_screws (Path, Wait),
push_T and swap_blocks (per-step joint limits). Also a per-arm queue runner and a two-arm workspace lock.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import s1_native as _nat


class JointMove:
    """Trapezoidal in the largest joint's distance."""

    ACC = 0.02

    def __init__(self, goal, grip, v=0.13, tol=0.02, cap=120, grip_late=None, late_at=0.3, acc=None, what="move", stall=4):
        self.goal, self.grip, self.v, self.tol, self.cap, self.what = torch.as_tensor(goal, dtype=torch.float32), grip, v, tol, cap, what
        self.grip_late, self.late_at = grip_late, late_at
        self.acc = acc or self.ACC
        self.ref, self.speed, self.t, self.total = None, 0.0, 0, None
        self.stall, self.still, self.last_q, self.stalled = stall, 0, None, False

    def step(self, q, grip):
        if _nat.ENABLED:  # S1 v3 native: continuity, cruise scaling, dynamic settle, chain blending
            return _nat.jm_step(self, q, grip)
        if self.ref is None:
            self.ref = q.clone()
            self.total = float((self.goal - self.ref).abs().max()) + 1e-6
        self.t += 1
        err = self.goal - self.ref
        d = float(err.abs().max())
        self.speed = min(self.v, self.speed + self.acc, math.sqrt(2 * self.acc * d))
        if d > 1e-6:
            self.ref = self.ref + err * min(1.0, self.speed / d)
        cmd = self.grip
        if self.grip_late is not None and d < self.late_at * self.total:
            cmd = self.grip_late
        done = float((self.goal - q).abs().max()) < self.tol or self.t >= self.cap
        if not done and self.stall and d < 1e-6:  # the reference has arrived; the arm has stopped short of it (it leans on something)
            self.still = self.still + 1 if self.last_q is not None and float((q - self.last_q).abs().max()) < 0.002 else 0
            if self.still >= self.stall:
                done, self.stalled = True, True
        self.last_q = q.clone()
        return self.ref, cmd, done

    @property
    def goal_q(self):
        return self.goal

    def peek(self, H):
        """The next H references after the current one, without changing the motion (S1 lookahead)."""
        if _nat.ENABLED:
            return _nat.jm_peek(self, H)
        if self.ref is None:
            return []
        ref, speed, out = self.ref.clone(), self.speed, []
        for _ in range(H):
            err = self.goal - ref
            d = float(err.abs().max())
            speed = min(self.v, speed + self.acc, math.sqrt(2 * self.acc * d))
            if d > 1e-6:
                ref = ref + err * min(1.0, speed / d)
            out.append(ref)
        return out


class SoftJointMove(JointMove):
    """Low acceleration: for a hand holding something that may turn in the fingers (insert_key)."""

    ACC = 0.006


class Path:
    """Follow a list of joint waypoints, one per step; done when the last is reached (settle_tol) or after cap extra steps."""

    def __init__(self, traj, grip, settle_tol=0.015, cap=30, what="path"):
        self.traj = [torch.as_tensor(q, dtype=torch.float32) for q in traj]
        self.grip, self.settle_tol, self.cap, self.what = grip, settle_tol, cap, what
        self.i, self.t = 0, 0

    def step(self, q, grip):
        if _nat.ENABLED and not self.__dict__.get("_n_ready"):
            _nat.traj_prepare(self, q, grip)
        self.t += 1
        ref = self.traj[min(self.i, len(self.traj) - 1)]
        self.i += 1
        done = self.i >= len(self.traj) and (float((self.traj[-1] - q).abs().max()) < self.settle_tol or self.t >= len(self.traj) + self.cap)
        if _nat.ENABLED:
            done = _nat.traj_done(self, q, done)
        return ref, self.grip, done

    @property
    def goal_q(self):
        return self.traj[-1]

    def peek(self, H):
        return [self.traj[min(self.i + k, len(self.traj) - 1)] for k in range(H)]


def densify(q0, traj, lim):
    """Insert points so that no joint moves more than lim rad between consecutive targets (a fast wrist flings what the hand holds)."""
    out, prev = [], torch.as_tensor(q0, dtype=torch.float32)
    for q in traj:
        q = torch.as_tensor(q, dtype=torch.float32)
        n = int(math.ceil(float((q - prev).abs().max()) / lim))
        for k in range(1, n + 1):
            out.append(prev + (q - prev) * (k / n))
        if n == 0:
            out.append(q)
        prev = q
    return out


def ease(n):
    """Cosine ease-in/out fractions for n segments (n values in (0, 1])."""
    k = np.arange(1, n + 1) / n
    return 0.5 - 0.5 * np.cos(np.pi * k)


def slerp_R(R0, R1, t):
    """Interpolate rotation matrices (numpy 3x3) by fraction t."""
    R0, R1 = np.asarray(R0, dtype=np.float64), np.asarray(R1, dtype=np.float64)
    D = R0.T @ R1
    ang = math.acos(max(-1.0, min(1.0, (np.trace(D) - 1) / 2)))
    if ang < 1e-8:
        return R0
    axis = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / (2 * math.sin(ang))
    a = ang * t
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return R0 @ (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K)


class Line:
    """Straight in Cartesian space (optionally with the rotation slerped), IK followed every `v` metres from q0; slower for the last bit;
    extra joint waypoints so that no joint moves more than `lim` rad per step. `ok` False if the IK could not follow (then use the
    fallback the caller chooses: a JointMove to the end pose solved separately)."""

    def __init__(self, arms, arm, q0, p0, p1, R0, grip, v=0.012, R1=None, v_end=None, end_len=0.015, lim=0.08, settle_tol=0.012, cap=80,
                 eased=False, what="line"):
        self.grip, self.settle_tol, self.cap, self.what = grip, settle_tol, cap, what
        self.s1_v = min(v, v_end or v)  # S1: lines at contact-approach speed run compliant
        p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
        R0 = np.asarray(R0.cpu().numpy() if hasattr(R0, "cpu") else R0, dtype=np.float64)
        R1 = None if R1 is None else np.asarray(R1.cpu().numpy() if hasattr(R1, "cpu") else R1, dtype=np.float64)
        length = float(np.linalg.norm(p1 - p0))
        rot_len = 0.0
        if R1 is not None:
            D = R0.T @ R1
            rot_len = math.acos(max(-1.0, min(1.0, (np.trace(D) - 1) / 2))) * 0.08  # 8 cm per rad of turn
        total = max(length, rot_len)
        v_end = v_end or v
        s, stops = 0.0, []
        while s < total:
            s += v_end if total - s <= end_len else v
            stops.append(min(s, total))
        if eased and len(stops) > 2:
            stops = list(total * ease(len(stops)))
        q, ok = torch.as_tensor(q0, dtype=torch.float32), True
        self.traj = []
        for st in stops or [0.0]:
            f = st / max(total, 1e-9)
            p = p0 + (p1 - p0) * f
            R = R0 if R1 is None else slerp_R(R0, R1, f)
            q, good = arms.follow(arm, p, torch.tensor(R, dtype=torch.float32), q)
            ok &= good
            self.traj.append(q)
        self.ok = ok
        if lim:
            self.traj = densify(q0, self.traj, lim)
        self.i, self.t = 0, 0

    def step(self, q, grip):
        if _nat.ENABLED and not self.__dict__.get("_n_ready"):
            _nat.traj_prepare(self, q, grip, line=True)
        self.t += 1
        ref = self.traj[min(self.i, len(self.traj) - 1)]
        self.i += 1
        done = self.i >= len(self.traj) and (float((self.traj[-1] - q).abs().max()) < self.settle_tol or self.t >= max(self.cap, len(self.traj) + 10))
        if _nat.ENABLED:
            done = _nat.traj_done(self, q, done)
        return ref, self.grip, done

    @property
    def goal_q(self):
        return self.traj[-1]

    def peek(self, H):
        return [self.traj[min(self.i + k, len(self.traj) - 1)] for k in range(H)]


def soften_loaded(motion, start):
    """按已有轨迹在起止各四步缓变速度，长行程保留中段速度和原终点。"""
    # [src:hand-set] 四步沿用 holding.soft 的默认起步窗；收尾用对称的时间表。
    if not hasattr(motion, "traj"):
        if hasattr(motion, "acc"):
            motion.acc = min(motion.acc, motion.v / 4)
        return motion
    path = [start] + list(motion.traj)
    n = len(path)-1
    if n < 2:
        return motion
    ramp = min(4, n)
    ticks = n + ramp - 1
    position = 0.0
    trajectory = []
    for step in range(1,ticks+1):
        position += min(step, ramp, ticks+1-step) / ramp
        i = min(int(position), n-1)
        trajectory.append(path[i] + (path[i+1]-path[i]) * (position-i))
    trajectory[-1] = path[-1]
    motion.traj = trajectory
    return motion


def line_or_move(arms, arm, q0, p0, p1, R0, grip, q_fallback, v=0.012, lim=0.08, **kw):
    """A Line; if the IK cannot follow it, a slow JointMove to q_fallback."""
    m = Line(arms, arm, q0, p0, p1, R0, grip, v=v, lim=lim, **kw)
    if m.ok:
        return m
    return JointMove(q_fallback, grip, v=lim, tol=0.02, cap=kw.get("cap", 80), what=kw.get("what", "line") + "_joint")


class Chain:
    """Run several motions one after the other as one motion (e.g. a joint move through a safe waypoint)."""

    def __init__(self, motions, what=None):
        self.motions = [m for m in motions if m is not None]
        self.k = 0
        self.what = what or (self.motions[0].what if self.motions else "chain")

    def step(self, q, grip):
        if _nat.ENABLED:
            if not self.__dict__.get("_n_ready"):
                _nat.chain_prepare(self)
            _nat.chain_sub(self, self.motions[self.k])
        m = self.motions[self.k]
        target, cmd, done = m.step(q, grip)
        if done and self.k + 1 < len(self.motions):
            self.k += 1
            done = False
            if _nat.ENABLED:
                _nat.chain_switch(self, m, self.motions[self.k], grip)
        return target, cmd, done

    @property
    def goal_q(self):
        return self.motions[-1].goal_q

    def peek(self, H):
        if _nat.ENABLED:
            return _nat.chain_peek(self, H)
        m = self.motions[self.k]
        return m.peek(H) if hasattr(m, "peek") else []

    @property
    def s1_mode(self):
        from .s1_supermimic import mode_of

        return mode_of(self.motions[self.k])


def safe_joint_move(arms, arm, q0, goal, grip, via=None, v=0.13, tol=0.02, cap=70, what="move", **clear_kw):
    """JointMove q0 -> goal; if the straight joint-space path dips into the table or the obstacles (Arms.path_clear), go through the
    waypoint `via` first (a pose with the hand high)."""
    if via is None or arms.path_clear(arm, q0, goal, **clear_kw):
        return JointMove(goal, grip, v=v, tol=tol, cap=cap, what=what)
    return Chain([JointMove(via, grip, v=v, tol=0.05, cap=cap, what=what + "_via"), JointMove(goal, grip, v=v, tol=tol, cap=cap, what=what)], what=what)


class Grip:
    """Hold still and move the fingers at a limited rate (RoboDojo moves them to the command within one step otherwise); done once they
    stop moving (contact) or reach the command."""

    def __init__(self, q, cmd, min_t=4, cap=24, ramp=0.03, what="grip"):
        self.q, self.cmd, self.min_t, self.cap, self.ramp, self.what = q, cmd, min_t, cap, ramp, what
        self.t, self.last, self.still, self.val = 0, None, 0, None

    def step(self, q, grip):
        self.t += 1
        if self.q is None:
            self.q = _nat.start_q(self, q) if _nat.ENABLED else q.clone()
        if self.val is None:
            self.val = float(grip)
        self.val = max(self.cmd, self.val - self.ramp) if self.cmd < self.val else min(self.cmd, self.val + self.ramp)
        if self.last is not None and abs(float(grip) - self.last) < 0.002:
            self.still += 1
        else:
            self.still = 0
        self.last = float(grip)
        if self.still >= 2 and self.t >= self.min_t:
            self.val = self.cmd  # they have stopped on the object: the rest of the way is only force
        return self.q, self.val, (self.t >= self.min_t and self.val == self.cmd and self.still >= 2) or self.t >= self.cap

    @property
    def goal_q(self):
        return self.q

    def peek(self, H):
        return [self.q] * H if self.q is not None else []


class Hold:
    """Stay put for n steps (or forever) with a gripper command."""

    def __init__(self, q, grip, n=10**6, what="hold"):
        self.q, self.grip, self.n, self.t, self.what = q, grip, n, 0, what

    def step(self, q, grip):
        if self.q is None:
            self.q = _nat.hold_prepare(self, q, grip, self.n) if _nat.ENABLED else q.clone()
        elif _nat.ENABLED and not self.__dict__.get("_n_ready"):  # a hold given its pose
            _nat.hold_prepare(self, q, grip, self.n)
        self.t += 1
        if _nat.ENABLED:  # S1 v3 native: a settle hold ends once the arm is still where it is held
            return self.q, self.grip, self.t >= self.n or _nat.hold_trim(self, q)
        return self.q, self.grip, self.t >= self.n

    @property
    def goal_q(self):
        return self.q

    def peek(self, H):
        return [self.q] * H if self.q is not None else []


class Wait:
    """Hold still until pred() is true (e.g. a workspace lock is free); on_pass() runs once when it passes."""

    def __init__(self, pred, grip, on_pass=None, cap=10**6, what="wait"):
        self.pred, self.grip, self.on_pass, self.cap, self.what = pred, grip, on_pass, cap, what
        self.q, self.t = None, 0

    def step(self, q, grip):
        if self.q is None:
            self.q = _nat.start_q(self, q) if _nat.ENABLED else q.clone()
        self.t += 1
        ok = bool(self.pred()) or self.t >= self.cap
        if ok and self.on_pass is not None:
            self.on_pass()
            self.on_pass = None
        return self.q, self.grip, ok

    @property
    def goal_q(self):
        return self.q

    def peek(self, H):
        return [self.q] * H if self.q is not None else []


class Do:
    """Run fn() once (bookkeeping), no motion."""

    def __init__(self, fn, grip=None, what="do"):
        self.fn, self.grip, self.what = fn, grip, what
        self.q = None

    def step(self, q, grip):
        self.q = _nat.start_q(self, q) if _nat.ENABLED else q.clone()
        self.fn()
        return self.q, float(grip) if self.grip is None else self.grip, True

    @property
    def goal_q(self):
        return self.q

    def peek(self, H):
        return [self.q] * H if self.q is not None else []


class ArmRunner:
    """A queue of (name, factory(q) -> motion) for one arm; act(q, grip) -> (target, cmd). Keeps a log of starts/ends with the step."""

    def __init__(self, log=None, hold_grip=1.0):
        self.queue, self.motion, self.t = [], None, 0
        self.log = log if log is not None else []
        self.hold_grip = hold_grip
        self.rest = None
        self.last_cmd = hold_grip

    def push(self, name, factory):
        self.queue.append((name, factory))

    def push_front(self, items):
        self.queue = list(items) + self.queue

    def clear(self):
        self.queue, self.motion = [], None

    @property
    def idle(self):
        return self.motion is None and not self.queue

    @property
    def current(self):
        return self.motion.what if self.motion is not None else None

    def act(self, q, grip):
        self.t += 1
        if self.rest is None:
            self.rest = q.clone()
        if self.motion is None and self.queue:
            name, make = self.queue.pop(0)
            self.motion = make(q)
            if self.motion is None:  # a factory may decide there is nothing to do
                return self.act_noop(q)
            self.log.append((self.t, "start", name, round(float(grip), 3)))
        if self.motion is None:
            return self.rest, self.last_cmd
        target, cmd, done = self.motion.step(q, grip)
        self.rest = target.clone() if hasattr(target, "clone") else torch.as_tensor(target)
        self.last_cmd = float(cmd)
        if done:
            self.log.append((self.t, "done", self.motion.what, round(float(grip), 3)))
            self.motion = None
        return target, cmd

    def act_noop(self, q):
        return self.rest, self.last_cmd


class Workspace:
    """Atomic workspace lock for two arms: a region (name) is held by at most one arm; `claim` checks and takes it in one call."""

    def __init__(self):
        self.held = {}

    def claim(self, arm, region):
        owner = self.held.get(region)
        if owner is None or owner == arm:
            self.held[region] = arm
            return True
        return False

    def release(self, arm, region=None):
        for r in list(self.held):
            if self.held[r] == arm and (region is None or r == region):
                del self.held[r]

    def free(self, region, arm=None):
        owner = self.held.get(region)
        return owner is None or owner == arm


def hands_apart(arms, q, min_dist=0.16):
    """Both TCPs at least min_dist apart (a cheap two-arm clash check; the hand cross beam is 17.4 cm wide)."""
    p0, _ = arms.fk(0, q[0])
    p1, _ = arms.fk(1, q[1])
    return float((p0 - p1).norm()) >= min_dist


def skeleton_clearance(arms, q0, q1, step=0.02):
    """Smallest distance between the two arms' skeletons (joint origins + TCP, resampled every `step`)."""
    def cloud(arm, q):
        P = arms.joint_points(arm, q).cpu().numpy()
        out = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            n = max(1, int(np.linalg.norm(b - a) / step))
            for k in range(1, n + 1):
                out.append(a + (b - a) * k / n)
        return np.array(out)
    A, B = cloud(0, q0), cloud(1, q1)
    d = np.linalg.norm(A[:, None] - B[None], axis=-1)
    return float(d.min())
