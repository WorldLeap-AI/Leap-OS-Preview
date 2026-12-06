"""hang_mugs: a learned residual on the turn of the held cup to its peg and the slide onto it (V3R).

The scripted motion (V2R) stays the base: a slow joint move to the pose with the handle's hole beyond the peg's tip, then straight
lines along the peg. Every control step of that stretch a small actor (an MLP run in numpy) nudges the hand's target: a translation in
the peg's frame (along it, up, sideways) and a rotation about the hand's own axes, integrated and bounded. Zero output = V2R exactly.

The actor's inputs are only what the robot has: the holding arm's joint readings and its last targets, the gripper reading (now and
right after the lift), the planned hang (peg axis, pre / goal poses, made from the cup's measured shape), the cup's measured shape, the
phase of the motion and the residual so far. It was trained with RL in simulation (asymmetric actor-critic: the critic saw the
simulator's pose of the cup and the rack's hook points, the actor never does); training code in skills/tasks_dev/hang_mugs/rl/.

The weights are a small .npz in rdskills/data (frozen with the version). RDSK_HANG_ACTOR=none turns the residual off.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import _hang_mugs_move as HM

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ACTOR = os.environ.get("RDSK_HANG_ACTOR", "hang_mugs_actor.npz")  # file in rdskills/data; "none" = no residual

DP = 0.00075  # m per step for a unit action (translation of the hand's target)
DR = math.radians(0.3)  # rad per step for a unit action (rotation of the hand's target)
P_MAX = 0.02  # the residual's bounds: translation (each axis of the peg frame) ...
R_MAX = math.radians(8.0)  # ... and rotation (each axis of the hand)
PHASES = ("turn", "back_out", "slide")
OBS_DIM = 58  # 52 + the in-hand camera estimate (6, zeros until the turn is over); an actor trained on fewer inputs reads the first ones
ACT_DIM = 6


class Actor:
    """MLP with ReLU hidden layers and a tanh output; inputs normalised with the training data's mean / std."""

    def __init__(self, path):
        z = np.load(path)
        n = int(z["n_layers"])
        self.W = [z[f"W{k}"].astype(np.float64) for k in range(n)]
        self.b = [z[f"b{k}"].astype(np.float64) for k in range(n)]
        self.mu, self.sd = z["obs_mu"].astype(np.float64), np.maximum(z["obs_sd"].astype(np.float64), 1e-6)
        self.name = str(z["name"]) if "name" in z.files else os.path.basename(path)
        self.est = Estimator(z) if "est_W" in z.files else None

    def __call__(self, obs):
        obs = np.asarray(obs, dtype=np.float64)[: len(self.mu)]  # an actor trained on fewer inputs (52: no camera estimate)
        x = np.clip((obs - self.mu) / self.sd, -10.0, 10.0)
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if k < len(self.W) - 1:
                x = np.maximum(x, 0.0)
        return np.tanh(x)


class Estimator:
    """Where the cup's handle really is against the planned hook point, right after the turn: a linear map (fitted in simulation on the
    truth; tasks_dev/hang_mugs/rl/fit_est.py) of the actor's real-robot inputs at that moment: the joints' tracking error (the cup's
    weight pulls the hand off its target differently as the cup swings in the fingers), the gripper reading, the cup's measured shape,
    the planned hang and the arm's joints. -> the hand's shift (peg frame) that brings the handle where it is when hangs go well."""

    def __init__(self, z):
        self.cols = z["est_cols"].astype(int)
        self.mu, self.sd = z["est_mu"].astype(np.float64), z["est_sd"].astype(np.float64)
        self.W = z["est_W"].astype(np.float64)
        self.target = z["est_target"].astype(np.float64)  # the handle's offset (along, up, side) on hangs that worked, from the same data
        self.gain = float(z["est_gain"]) if "est_gain" in z.files else 1.0
        self.clip = float(z["est_clip"]) if "est_clip" in z.files else 0.02
        self.axes = z["est_axes"].astype(np.float64) if "est_axes" in z.files else np.array([0.0, 1.0, 1.0])  # which peg-frame axes to correct

    def __call__(self, obs, **_):
        x = (np.asarray(obs, dtype=np.float64)[self.cols] - self.mu) / self.sd
        err = np.concatenate([x, [1.0]]) @ self.W
        return np.clip(-self.gain * (err - self.target) * self.axes, -self.clip, self.clip)


_CACHE = {}


def deployed_actor():
    """The actor shipped in rdskills/data, or None (no file, or RDSK_HANG_ACTOR=none)."""
    if ACTOR.lower() in ("", "none", "0"):
        return None
    if ACTOR not in _CACHE:
        path = ACTOR if os.path.isabs(ACTOR) else os.path.join(DATA, ACTOR)
        _CACHE[ACTOR] = Actor(path) if os.path.exists(path) else None
    return _CACHE[ACTOR]


def _rotvec(R):
    """Rotation vector of a 3x3 rotation matrix (through the unit quaternion, so it holds up to a half turn)."""
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > max(R[0, 0], R[1, 1], R[2, 2]):
        w = math.sqrt(max(1.0 + t, 0.0)) / 2.0
        v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (4.0 * w)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 0.0)) * 2.0
        v = np.zeros(3)
        v[i] = s / 4.0
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        w = (R[k, j] - R[j, k]) / s
    if w < 0:
        w, v = -w, -v
    n = float(np.linalg.norm(v))
    return np.zeros(3) if n < 1e-12 else v / n * (2.0 * math.atan2(n, w))


def _exp(w):
    a = float(np.linalg.norm(w))
    return np.eye(3) if a < 1e-9 else HM.rot_axis(w / a, a)


def _arrived(base):
    """The base motion's reference has reached its end (the arm may still be settling)."""
    if hasattr(base, "traj"):
        return base.i >= len(base.traj)
    if hasattr(base, "goal") and base.ref is not None:
        return float((base.goal - base.ref).abs().max()) < 1e-6
    return False


def _progress(base):
    if hasattr(base, "traj"):
        return min(1.0, base.i / max(1, len(base.traj)))
    if hasattr(base, "goal") and base.ref is not None and base.total:
        return 1.0 - float((base.goal - base.ref).abs().max()) / base.total
    return 0.0


class HangRL:
    """The residual's state for one cup, from the end of the lift to the release."""

    def __init__(self, ctx, arm, cs, peg, T_pre, T_goal, mouth_up, g0, actor=None):
        self.ctx, self.arm, self.cs, self.peg = ctx, arm, cs, peg
        self.actor = actor
        d, hz, side = HM.peg_frame(peg)
        self.F = np.stack((d, hz, np.cross(d, hz)), 1)  # peg frame: columns along the peg (out), up (square to it), sideways
        self.T_pre, self.T_goal = np.asarray(T_pre, dtype=np.float64), np.asarray(T_goal, dtype=np.float64)
        self.mouth_up, self.g0 = float(mouth_up), float(g0)
        self.off = np.zeros(6)  # residual: translation in the peg frame (m), rotation vector in the hand frame (rad)
        self.t0, self.n, self.try_k = ctx.t, 0, 0
        self.last_target = None
        self.hook = ctx.shell.hook
        self.tag = f"{ctx.t}_{arm}"
        sh = cs
        self.shape = np.array([sh.r, (getattr(sh, "r_grip", None) or sh.r) - sh.r, sh.reach, sh.height, sh.h_hi - sh.h_lo,
                               float(getattr(sh, "lean", 0.0) or 0.0)])
        self.hole = HM.hole_local(cs)
        self.inhand = None
        if self.actor is not None and hasattr(self.actor, "begin"):
            self.actor.begin(self.tag)  # development: a training actor picks up its newest weights

    def wrap(self, base, phase):
        return Residual(self, base, phase)

    def base_point(self, p):
        """A TCP point of the actual hand with the residual's translation taken back out (to start base lines from)."""
        return np.asarray(p, dtype=np.float64) - self.F @ self.off[:3]

    # ------------------------------------------------------------------ the actor's inputs (real-robot quantities only)
    def features(self, phase, prog, ref, q, grip):
        arms, arm = self.ctx.arms, self.arm
        p_act, R_act = arms.fk(arm, q)
        p_ref, _ = arms.fk(arm, ref)
        p_act, R_act, p_ref = p_act.numpy().astype(np.float64), R_act.numpy().astype(np.float64), p_ref.numpy().astype(np.float64)
        tip = np.asarray(self.peg.tip, dtype=np.float64)
        Ft = self.F.T
        lag = np.zeros(3) if self.last_target is None else Ft @ (arms.fk(arm, self.last_target)[0].numpy().astype(np.float64) - p_act)
        jerr = np.zeros(6) if self.last_target is None else (self.last_target - q).numpy().astype(np.float64)
        rot = _rotvec(self.T_pre[:3, :3].T @ R_act)
        oh = np.zeros(len(PHASES))
        oh[PHASES.index(phase)] = 1.0
        elev = float(np.asarray(self.peg.d, dtype=np.float64)[2])
        f = np.concatenate([
            oh, [self.try_k / 2.0, prog, (self.ctx.t - self.t0) / 150.0],
            10.0 * (Ft @ (p_act - tip)), 10.0 * (Ft @ (p_ref - tip)), rot,
            self.off[:3] / P_MAX, self.off[3:] / R_MAX,
            100.0 * lag, 10.0 * jerr,
            [10.0 * grip, 10.0 * self.g0, 10.0 * (grip - self.g0)],
            10.0 * self.shape, [self.mouth_up], 10.0 * self.hole,
            [elev, 10.0 * float(self.peg.length), -1.0 if arm == 0 else 1.0],
            q.numpy().astype(np.float64),
            self.inhand_features(),
        ])
        assert f.shape[0] == OBS_DIM, f.shape
        return f

    def inhand_features(self):
        """The wrist-camera estimate made right after the turn (_hang_mugs_inhand.correction): available, the handle's estimated offset from
        where it is on good hangs (up, side; cm), the shift already applied (up, side; cm), the ensemble's spread (cm)."""
        info = getattr(self, "inhand", None)
        if not info or "err_mm" not in info:
            return np.zeros(6)
        e, c = info["err_mm"], info["shift_mm"]
        return np.array([1.0, e[1] / 10.0, e[2] / 10.0, c[1] / 10.0, c[2] / 10.0, info["spread_mm"] / 10.0])

    def act(self, phase, prog, ref, q, grip):
        if self.actor is None and self.hook is None:
            return None
        obs = self.features(phase, prog, ref, q, grip)
        a = np.zeros(ACT_DIM) if self.actor is None else np.clip(np.asarray(self.actor(obs), dtype=np.float64), -1.0, 1.0)
        if self.hook:  # development records (training data); no effect on the motion
            self.hook("rl_step", self.ctx, {"tag": self.tag, "obs": obs, "act": a, "phase": phase, "off": self.off.copy(), "n": self.n, "arm": self.arm,
                                            "F": self.F, "peg_tip": np.asarray(self.peg.tip, dtype=np.float64), "peg_root": np.asarray(self.peg.root, dtype=np.float64)})
        self.n += 1
        return a if self.actor is not None else None

    def correction(self, q, grip):
        """Right after the turn: the hand's shift (world frame, m) from the actor's in-hand estimator, or zeros (no estimator)."""
        est = getattr(self.actor, "est", None)
        if est is None and getattr(self.actor, "net", None) is not None:
            est = getattr(self.actor.net, "est", None)
        if est is None:
            return np.zeros(3), None
        obs = self.features("slide", 0.0, q, q, grip)
        c = est(obs, ctx=self.ctx, rl=self)
        return self.F @ c, c

    def end(self, why):
        if self.hook:
            self.hook("rl_end", self.ctx, {"tag": self.tag, "why": why, "n": self.n, "off": self.off.copy()})


class Residual:
    """A motion primitive wrapped with the residual: same step(q, grip) -> (target, grip, done)."""

    SETTLE = 0.012
    JUMP = 0.03  # rad per step the residual may add to the base motion's own step

    def __init__(self, rl, base, phase):
        self.rl, self.base, self.phase, self.what = rl, base, phase, getattr(base, "what", phase)
        self.ok = getattr(base, "ok", True)

    def step(self, q, grip):
        rl = self.rl
        ref, cmd, done = self.base.step(q, grip)
        ref = torch.as_tensor(ref, dtype=torch.float32)
        a = rl.act(self.phase, _progress(self.base), ref, q, grip)
        if a is not None:
            rl.off[:3] = np.clip(rl.off[:3] + DP * a[:3], -P_MAX, P_MAX)
            rl.off[3:] = np.clip(rl.off[3:] + DR * a[3:], -R_MAX, R_MAX)
        if not rl.off.any():
            rl.last_target = ref.clone()
            return ref, cmd, done
        arms, arm = rl.ctx.arms, rl.arm
        p, R = arms.fk(arm, ref)
        p2 = p.numpy().astype(np.float64) + rl.F @ rl.off[:3]
        R2 = R.numpy().astype(np.float64) @ _exp(rl.off[3:])
        seed = rl.last_target if rl.last_target is not None else ref
        target, good = arms.follow(arm, torch.tensor(p2, dtype=torch.float32), torch.tensor(R2, dtype=torch.float32), seed)
        if not good:
            target, _ = arms.follow(arm, torch.tensor(p2, dtype=torch.float32), torch.tensor(R2, dtype=torch.float32), ref)
        if float((target - ref).abs().max()) > 0.5:  # the IK jumped branches: keep the base motion this step
            target = ref
        target = target.detach().cpu().float()
        if rl.last_target is not None:  # no joint faster than the base motion allows plus a little
            dq = target - rl.last_target
            lim = float((ref - rl.last_target).abs().max()) + self.JUMP
            m = float(dq.abs().max())
            if m > lim:
                target = rl.last_target + dq * (lim / m)
        rl.last_target = target.clone()
        if not done and _arrived(self.base) and float((target - q).abs().max()) < self.SETTLE:
            done = True
        return target, cmd, done

    @property
    def goal_q(self):
        return self.base.goal_q
