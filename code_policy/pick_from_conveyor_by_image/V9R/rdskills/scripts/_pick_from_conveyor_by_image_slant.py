"""pick_from_conveyor_by_image: a low thing taken with the hand UPRIGHT, the hand coming in and lifting along a slanted line.

Why upright: a leaning hand's fingertips are slanted against the belt, so their middle sits higher (at 25 deg 4.6 mm higher than with
the hand upright) and a low thing is held by its top edge only. Recorded first top grasps of the previous versions (held or not): a flat
peeler held 9 of 10, 10 of 11 and 12 of 13 times by an upright hand against 9 of 35, 8 of 30 and 12 of 32 at a 25 deg lean (three
sets of episodes); all things under 3 cm on the lanes the upright hand reaches: 50 of 55 held (43 episodes won) against 100 of 128
(76 won).

Why slanted: the library's catch backs the hand off along its own axis and lifts it straight up. For an upright hand that puts the
hover pose and the lifted pose straight above the grasp, and from the belt's middle outwards the left arm does not reach those (robot
model: the grasp pose itself is in reach). Along a line leaning 30 deg towards the robot they are: 12 of 12 recorded low things on the
middle lane, 3 of 13 on the next lane out (0-3 and 0 with the straight way).

The line's horizontal part is square to the closing axis (the fingers pass either side of the thing all the way in) and has to point
at the robot's side, so only grasps closing roughly along the belt qualify. Uses the robot model and the thing's measured shape only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import numpy as np
import torch

from .. import belt_move as BM, calib, grasp as G
from ..kin import hand_rot

SLANT = math.radians(30.0)  # [src:calib] the line's lean from the vertical (robot model: from 30 deg on the upright catch is in reach on the middle lane)
LOW_H = 0.03  # [src:rl] m: things measured lower than this are tried this way first (recorded first catches, held or not, by measured height)
TOWARDS = 0.5  # [src:hand-set] the line's horizontal part points at the robot's side (-y) by at least this (cosine): closing axis within 60 deg of the belt
N_CANDS, N_TRY = 6, 4  # [src:hand-set] as the library's planner


@dataclass
class SlantCatch(BM.Catch):
    """A belt_move Catch whose way in (pre-hover, hover, descent) and lift run along the unit vector u instead of the hand's axis /
    straight up. Everything else (timing, riding with the belt, closing) is the library's."""

    u: np.ndarray | None = None

    def pose_at(self, t):
        u = self.u
        if t > self.t_close:
            p = self.grasp_at(min(t, self.t_close + BM.LIFT_X))
            return p + u * (self.lift * BM.smooth((t - self.t_close) / max(1, BM.N_LIFT)))
        p = self.grasp_at(t)
        if t <= self.t_hover:
            return p + u * (self.back + BM.PRE_UP * BM.smooth((self.t_hover - t) / max(1, self.n_pre)))
        if t <= self.t_hover + self.n_hover:
            return p + u * self.back
        if t <= self.t_g:
            return p + u * (self.back * (1.0 - BM.smooth((t - self.t_hover - self.n_hover) / max(1, self.n_desc))))
        return p


def low(est):
    return float(est.height) < LOW_H


def clear_of(cands, others):
    """Of top grasps, those whose closing hand would not come down on a neighbour (the script's own rule: the hand's cross beam reaches
    13 cm either way along its closing axis and 7 cm across it; others: the other riders' places)."""
    free = []
    for g in cands:
        u = np.array([math.cos(g.ang), math.sin(g.ang)])
        w = np.array([-u[1], u[0]])
        if not any(abs(float((np.asarray(o)[:2] - g.pos[:2]) @ u)) < 0.13 and abs(float((np.asarray(o)[:2] - g.pos[:2]) @ w)) < 0.07 for o in others):
            free.append(g)
    return free


def plan_slant(arms, arm, est, v, t_ref, t_now, q_now, meets, cands, min_t=None):
    """The first feasible upright catch along a slanted line, in the library planner's order (meeting places as given, the cheapest
    grasps first): every pose in reach, the free move to the pre-hover pose done in time, the path followed by the IK on one branch.
    cands: top grasps (grasp.candidates). -> SlantCatch or None."""
    v = np.asarray(v, dtype=np.float64)
    if abs(v[0]) < 1e-5:
        return None
    ctr = np.asarray(est.centre, dtype=np.float64)
    cands = sorted([g for g in cands if not g.side and g.kind not in ("rim", "lowlean")],
                   key=lambda g: BM.grasp_cost(g, v) + BM.CENTRE_W * max(0.0, float(np.linalg.norm(g.pos[:2] - ctr[:2])) - 0.01))[:N_CANDS]
    top = float(est.top)
    cs, sn = math.cos(SLANT), math.sin(SLANT)
    for x_meet in meets:
        combos, poses = [], []
        for rank, g in enumerate(cands):
            for flip in (0.0, math.pi):
                R = hand_rot(g.ang + flip, 0.0).numpy().astype(np.float64)
                c_ax = R[:, 1]
                uh = np.array([-c_ax[1], c_ax[0], 0.0])
                uh = uh / (np.linalg.norm(uh) + 1e-9)
                if uh[1] > 0:
                    uh = -uh
                if -uh[1] < TOWARDS:
                    continue  # the fingers would not pass either side of the thing on a way in from the robot's side
                u = np.array([0.0, 0.0, cs]) + sn * uh
                pos = np.asarray(g.pos, dtype=np.float64).copy()
                tip_z = pos[2] - calib.TIP
                need = calib.TABLE_Z + min(0.003, max(0.0015, g.zt))
                if tip_z < need:
                    pos[2] += need - tip_z
                t_g = t_ref + int(round((x_meet - pos[0]) / v[0]))
                back = max((top + BM.CLEAR - (pos[2] - calib.TIP)) / cs, 0.05)
                c0 = SlantCatch(arm, g, R, pos, v.copy(), t_ref, t_g, back, x_meet, G.open_cmd(min(0.5 * calib.OPEN_GAP, g.half + BM.OPEN_EXTRA)), 0.0, u=u)
                if c0.t_pre - BM.SLACK - 8 < t_now or (min_t is not None and c0.t_g < min_t):
                    continue
                for lift in BM.LIFTS:
                    c = copy.copy(c0)
                    c.info = {"rank": rank}
                    c.lift = lift
                    k0 = len(poses)
                    for tt in (c.t_pre, c.t_hover, c.t_g, c.t_close, c.t_end):
                        poses.append((c.pose_at(tt), torch.tensor(c.R, dtype=torch.float32)))
                    combos.append((c, k0))
        if not combos:
            continue
        sol = arms.solve_many(arm, poses, q_now[arm], seeds=10, iters=40)
        ok = []
        for c, k0 in combos:
            qs = [sol[k0 + j] for j in range(5)]
            if not all(o for _, o in qs):
                continue
            n = BM.move_steps(q_now[arm], qs[0][0])
            if t_now + n + BM.SLACK > c.t_pre:
                continue
            c.q_start, c.t_start = qs[0][0], c.t_pre
            c.info.update(move=n)
            ok.append(c)
        ok.sort(key=lambda c: c.info["rank"] * 0.5 + (BM.LIFTS[0] - c.lift) * 30.0)
        for c in ok[:N_TRY]:
            BM.build_path(arms, c)
            if c.ok:
                c.info.update({"arm": arm, "x_meet": x_meet, "t_g": c.t_g, "t_pre": c.t_pre, "ang_deg": round(math.degrees(c.g.ang), 1), "tilt_deg": 0.0,
                               "half": round(c.g.half, 4), "cw": round(c.g.cw, 4), "zt": round(c.g.zt, 4), "back": round(c.back, 3), "lift": c.lift, "side": False,
                               "kind": c.g.kind, "tcp_ref": np.round(c.tcp_ref, 4).tolist(), "slant_deg": round(math.degrees(SLANT), 1),
                               "u": np.round(c.u, 3).tolist()})
                return c
    return None
