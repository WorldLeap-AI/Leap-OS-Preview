"""Continuous motion (p_infra 12-02, MAIN_RULINGS 30): one arm's consecutive free motions run as ONE motion that does not stop, settle or
creep into an end tolerance at the points in between - the way the official demos move (a few long continuous moves per hand).

    from rdskills.flow import Flow
    segs, q = [], ctx.q[a]
    for p1 in points:                                   # build each segment from the PREVIOUS segment's planned end, not from ctx.q
        m = Line(arms, a, q, p0, p1, R, grip, v=0.013, lim=0.06)
        segs.append(m); q, p0 = m.goal_q, p1
    yield from ctx.run({a: Flow(arms, a, segs, q0=ctx.q[a], what="carry")}, "carry", until=...)

Segments: Line, Path (their joint waypoints) and JointMove (straight in joint space at its own cruise `v`). The joined path is the same
sequence of joint waypoints (nothing is skipped or cut: references are interpolated along it), re-timed:
  - each piece keeps its own limits: a Line / Path its cruise hand speed (TCP m/step: the 90th percentile of its own steps) and its
    largest joint step (rad/step, e.g. the `lim` it was built with); a JointMove its `v`;
  - speed changes by at most `acc` rad/step^2 (largest joint; JointMove.ACC = 0.02), so it speeds up once at the start and slows down
    once at the end; a turn in joint space between two steps is taken at a speed whose velocity change stays below `corner_acc`;
  - the slow end stretches (`v_end`, eased ends) of the pieces in the MIDDLE are not kept - only the flow's own end slows down.
  retime=False: the waypoints of all pieces one after the other as they were built (what p_fill's carry_join does by hand).
Gripper: each piece's own command along its stretch; open_to=(cmd, from_fraction[, ramp]) moves the command to `cmd` at `ramp` per step
(default 0.1, the demos' rate) once that fraction of the path is done - an empty hand opens on its way to the pre-grasp pose.
Ends like a Path (the last waypoint reached within settle_tol, or len + cap steps); with NativeMotion on it is a Path to it (v5.1 rule).
ONLY FOR CHAINS WITH AN EMPTY HAND (way out after letting go, approaches, moves to and from look poses). Joining a held thing's
carry doubled pack's slips (p_infra 12-02, pack V8R, same 20 layouts: 4.9 % of lifts -> 10.6 % joined as built, 10.1 % re-timed; the
hand not stopping at the waypoints is enough). Also not for: a run guarded by a contact until= (approach / press / insert), a held
thing's last lowering into place, a grasp (close) or a release - run those on their own as before. Nothing in the library uses this class: behaviour without it is unchanged."""

from __future__ import annotations

import math

import numpy as np
import torch

from .motion import JointMove, Line, Path

ACC = 0.02  # [src:motion.JointMove.ACC] largest-joint speed change per step (rad/step^2)
CORNER_ACC = 0.03  # [src:hand-set] velocity change allowed in one step at a turn of the joint path (rad/step): NativeMotion's free-move acc (1.5 x ACC)
MIN_V = 0.002  # [src:hand-set] rad/step: never slower than this while moving (keeps the last centimetres from crawling)
OPEN_RAMP = 0.1  # [src:official demos, read only] gripper command change per step when opening on the way (demo: ~10 steps full stroke)


def _pts_of(seg):
    if isinstance(seg, (Line, Path)) or hasattr(seg, "traj"):
        return [torch.as_tensor(x, dtype=torch.float64) for x in seg.traj]
    if isinstance(seg, JointMove) or hasattr(seg, "goal"):
        return [torch.as_tensor(seg.goal, dtype=torch.float64)]
    raise TypeError(f"Flow: cannot join a {type(seg).__name__}")


class Flow(Path):
    """See the module docstring. arms / arm: for the TCP speed limits of Line / Path pieces (forward kinematics of their waypoints)."""

    def __init__(self, arms, arm, segments, grip=None, retime=True, acc=ACC, corner_acc=CORNER_ACC, open_to=None, settle_tol=0.015,
                 cap=30, q0=None, what="flow"):
        segs = [s for s in segments if s is not None]
        if not segs:
            raise ValueError("Flow: no segments")
        self.arms, self.arm, self.segments = arms, arm, segs
        self.open_to = open_to
        pts, seg_of, grips = [], [], []
        for k, s in enumerate(segs):
            p = _pts_of(s)
            pts += p
            seg_of += [k] * len(p)
            grips.append(float(s.grip) if getattr(s, "grip", None) is not None else (1.0 if grip is None else float(grip)))
        self._seg_of, self._grips = seg_of, grips
        g0 = grips[0] if grip is None else float(grip)
        if retime:
            start = torch.as_tensor(q0, dtype=torch.float64) if q0 is not None else self._start_of(segs[0], pts[0])
            traj, self._frac_seg = self._retime(start, pts, seg_of, segs, acc, corner_acc)
        else:
            traj = pts
            n = len(pts)
            self._frac_seg = [((i + 1) / n, seg_of[i]) for i in range(n)]
        super().__init__([t.float() for t in traj], g0, settle_tol=settle_tol, cap=cap, what=what)
        self.n_built = sum(len(_pts_of(s)) for s in segs)  # steps the pieces would take one after the other (no settling counted)

    # ------------------------------------------------------------------ timing
    @staticmethod
    def _start_of(seg, first):
        """Without q0 the flow starts at the first piece's first waypoint (pass q0 = ctx.q[arm] to ramp up from where the arm is)."""
        q = getattr(seg, "ref", None)
        return torch.as_tensor(q, dtype=torch.float64) if q is not None else first

    def _limits(self, segs, pts, seg_of, start):
        """Per piece: (largest joint step, cruise TCP step or None) from the steps it was built with."""
        out = []
        prev = start
        for k, s in enumerate(segs):
            idx = [i for i, j in enumerate(seg_of) if j == k]
            P = torch.stack([prev] + [pts[i] for i in idx])
            dj = (P[1:] - P[:-1]).abs().max(dim=1).values.numpy()
            if isinstance(s, JointMove) or not hasattr(s, "traj"):
                out.append((float(min(getattr(s, "v", 0.13), 0.185)), None))
            else:
                tcp = None
                try:
                    X = self.arms.fk_batch(self.arm, P.float())[0].detach().cpu().numpy().astype(np.float64)
                    dt = np.linalg.norm(X[1:] - X[:-1], axis=1)
                    tcp = float(np.percentile(dt, 90)) if len(dt) else None
                except Exception:
                    tcp = None
                out.append((float(dj.max()) if len(dj) else 0.05, tcp))
            prev = pts[idx[-1]] if idx else prev
        return out

    def _retime(self, start, pts, seg_of, segs, acc, corner_acc):
        lim = self._limits(segs, pts, seg_of, start)
        V = [start] + pts
        S = [-1] + seg_of
        # drop zero-length edges (repeated points)
        keep = [0]
        for i in range(1, len(V)):
            if float((V[i] - V[keep[-1]]).abs().max()) > 1e-7:
                keep.append(i)
        V = [V[i] for i in keep]
        S = [S[i] for i in keep]
        if len(V) < 2:
            return [pts[-1]], [(1.0, seg_of[-1])]
        Q = torch.stack(V)
        E = Q[1:] - Q[:-1]  # edges
        d = E.abs().max(dim=1).values.numpy()  # largest-joint length of each edge
        try:
            X = self.arms.fk_batch(self.arm, Q.float())[0].detach().cpu().numpy().astype(np.float64)
            dx = np.linalg.norm(X[1:] - X[:-1], axis=1)
        except Exception:
            dx = None
        n = len(d)
        cap = np.empty(n)
        for i in range(n):
            jl, tl = lim[S[i + 1]]
            c = jl
            if tl is not None and dx is not None and dx[i] > 1e-9:
                c = min(c, tl * d[i] / dx[i])  # the piece's cruise TCP speed, in largest-joint units on this edge
            cap[i] = max(MIN_V, c)
        # speed limit at each vertex: the caps of the edges around it and the turn between them
        vv = np.empty(n + 1)
        vv[0] = 0.0
        vv[n] = 0.0
        En = E.numpy()
        for i in range(1, n):
            a_, b_ = En[i - 1], En[i]
            na, nb = np.linalg.norm(a_), np.linalg.norm(b_)
            cos = float(a_ @ b_) / (na * nb) if na > 1e-12 and nb > 1e-12 else 1.0
            sin_half = math.sqrt(max(0.0, (1.0 - cos) / 2.0))
            vc = corner_acc / (2.0 * sin_half) if sin_half > 1e-9 else float("inf")
            vv[i] = min(cap[i - 1], cap[i], vc)
        for i in range(1, n + 1):  # forward: speed up at most acc per step
            vv[i] = min(vv[i], math.sqrt(vv[i - 1] ** 2 + 2.0 * acc * d[i - 1]))
        for i in range(n - 1, -1, -1):  # backward: able to slow down in time
            vv[i] = min(vv[i], math.sqrt(vv[i + 1] ** 2 + 2.0 * acc * d[i]))
        cum = np.concatenate([[0.0], np.cumsum(d)])
        total = float(cum[-1])
        out, frac = [], []
        s, v, e = 0.0, 0.0, 0
        for _ in range(100000):
            while e < n - 1 and s >= cum[e + 1]:
                e += 1
            x = s - cum[e]
            v_lim = min(cap[e], math.sqrt(vv[e] ** 2 + 2.0 * acc * max(0.0, x)), math.sqrt(vv[e + 1] ** 2 + 2.0 * acc * max(0.0, d[e] - x)))
            v = max(MIN_V, min(v + acc, v_lim))
            s = min(total, s + v)
            while e < n - 1 and s >= cum[e + 1]:
                e += 1
            f = (s - cum[e]) / d[e] if d[e] > 0 else 1.0
            out.append(Q[e] + (Q[e + 1] - Q[e]) * min(1.0, max(0.0, f)))
            frac.append((s / total, S[e + 1]))
            if s >= total - 1e-12:
                break
        out[-1] = Q[-1].clone()
        return out, frac

    # ------------------------------------------------------------------ stepping
    def _grip_at(self, fdone):
        """The command of the piece the flow is in, by the share of its steps done (NativeMotion may have resampled the steps)."""
        fs = self._frac_seg
        k = fs[min(len(fs) - 1, max(0, int(math.ceil(fdone * len(fs))) - 1))][1]
        return self._grips[max(0, k)]

    def step(self, q, grip):
        ref, cmd, done = super().step(q, grip)
        n = max(1, len(self.traj))
        fdone = min(1.0, self.i / n)
        cmd = self._grip_at(fdone)
        if self.open_to is not None:
            to, f0 = float(self.open_to[0]), float(self.open_to[1])
            ramp = float(self.open_to[2]) if len(self.open_to) > 2 else OPEN_RAMP
            last = self.__dict__.get("_g_last")
            if fdone >= f0:
                base = cmd if last is None else last
                cmd = min(to, base + ramp) if to > base else max(to, base - ramp)
            self._g_last = cmd
        return ref, cmd, done
