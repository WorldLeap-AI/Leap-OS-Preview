"""hang_mugs: the way from the lifted cup to the pose in front of the peg, chosen so that the cup stays clear of the rack's pole.

V2R turned the cup with one straight joint-space move. Arms are given cups by the robot's left / right, pegs point left / right of
the POLE: when an arm had taken a cup from the far side of the pole, that move swept the cup through the pole and the cup was
knocked out of the pinch or turned in it. Everything used here is what the script has measured itself: the pole (axis, radius,
top), the cup's shape and how the hand holds it (rigid hold), the arm model.

  pole_clearance  smallest distance of the carried cup (sample points on its body and handle) to the pole along a joint path
  plan_route      the direct move if its clearance is at least MARGIN; else the first way round (a pose beside the pose in front of
                  the peg, toward the robot / further out, then a straight line into it) whose clearance is; else the clearest

Where the constants come from, and what to re-check on real hardware. Every INPUT of the rules below is the script's own
measurement (cameras, joints, gripper reading, arm model). The constants were set in the simulator with simulator truth as the
OUTCOME label only (did the cup hang; did it leave the hand or turn in it). The simulator's contact behaviour and this simulator's
measurement errors are therefore inside them:

  MARGIN (calibrated against simulator truth)  645 saved lifts on unseen layouts, each replayed twice per setting. Share of cups
      hung by the predicted clearance of the direct move: under 0 mm 14 % direct / 86 % round; 0-15 mm 55 / 100; 15-30 mm 75 / 93;
      30-45 mm 85 / 90; 45-60 mm 93 / 91; 60 mm or more 97 / 95. As a rule "round if under M": never 89.4 %, M = 0 93.7, 15 95.2,
      30 95.6, 45 95.7, 60 95.7, 75 95.9, always 94.7. 60 mm is the middle of the flat stretch (45 to 75), so an error of 15 mm
      either way in the measured pole or cup stays on it; going round where it is not needed costs about 20 control steps.
      What an error of the measured pole does (shifted by up to 12 mm, radius by up to 4 mm) is in the task's notes.
      On real hardware: log `hang: route` and whether the cup touched the pole; raise MARGIN if cups touch above it.
  VIAS (order checked against simulator truth; not sensitive)  random ways round (0.08-0.30 m toward the robot, 0-0.10 m out,
      0-0.06 m up) hung the cup as often as the first entry wherever their own predicted clearance was 60 mm or more (under
      45 mm: half); under 0.12 m toward the robot was worse, lifting did not help. The first entry gave 80 of V2R's 92 risky
      turns room. The hand's own clearance, the other pegs and the cups already hung told nothing once the cup was clear of the
      pole, so they are not in the test.
  keep_on (hang_mugs.py: a gripper reading under EMPTY_READ no longer ends the attempt; calibrated against simulator truth)
      15 of V2R's 27 "dropped" verdicts were wrong (thin walls that settle toward the finger whose joint is not the one read).
      A gripper with a different reading needs this looked at again.
  v_line, N_PATH, the 16 IK seeds: set once, not explored.

ctx.mem["rl4"] (never set outside development tools) overrides the constants for exploration and for the sensitivity check; it
also carries "pinch_in" / "hole_in" (hang_mugs.hang_one), the two placement corrections of _hang_mugs_move, for their dose curves."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from ..motion import JointMove, Line

MARGIN = 0.060  # m; calibrated against simulator truth (see above)
VIAS = ((0.0, 0.18, 0.0), (0.08, 0.0, 0.0), (0.0, 0.24, 0.0), (0.12, 0.24, 0.0), (0.0, 0.12, 0.05))  # (out along the peg, toward the robot, up) m from the pose in front of the peg; order checked against simulator truth
N_PATH = 25
DEFAULTS = {"route": "auto", "margin": MARGIN, "vias": VIAS, "v_line": 0.012, "keep_on": True}


def knobs(ctx):
    k = dict(DEFAULTS)
    k.update(ctx.mem.get("rl4") or {})
    return k


def cup_points(cs, n=12):
    """Sample points of the cup in its own frame (origin on the axis at the table, x toward the handle, z up)."""
    r = max(float(cs.r), float(getattr(cs, "r_hi", None) or 0.0), float(getattr(cs, "r_grip", None) or 0.0))
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts = [[r * math.cos(t), r * math.sin(t), z] for z in (0.0, 0.5 * cs.height, cs.height) for t in a]
    pts += [[cs.reach, 0.0, z] for z in (cs.h_lo, 0.5 * (cs.h_lo + cs.h_hi), cs.h_hi)]
    pts += [[0.0, 0.0, 0.0], [0.0, 0.0, cs.height]]
    return np.asarray(pts, dtype=np.float64)


def pole_clearance(arms, arm, Q, pts_tcp, rk):
    """Smallest distance (m) of the carried cup's points (TCP frame) to the pole (a post of radius rk.r_pole from the table to rk.top)
    over the joint samples Q (N, 6). -> (clearance, share of the path where it is smallest)"""
    Q = torch.as_tensor(Q, dtype=torch.float32)
    P, R, _ = arms.fk_batch(arm, Q)
    P, R = P.cpu().numpy().astype(np.float64), R.cpu().numpy().astype(np.float64)
    W = np.einsum("nij,kj->nki", R, pts_tcp) + P[:, None, :]
    dh = np.linalg.norm(W[..., :2] - np.asarray(rk.pole, dtype=np.float64)[:2], axis=-1) - float(rk.r_pole)
    over = np.maximum(W[..., 2] - float(rk.top), 0.0)
    d = np.where(over > 0, np.sqrt(np.maximum(dh, 0.0) ** 2 + over ** 2), dh).min(1)
    k = int(np.argmin(d))
    return float(d[k]), k / max(len(d) - 1, 1)


def _lin(q0, q1, n=N_PATH):
    q0, q1 = torch.as_tensor(q0, dtype=torch.float32), torch.as_tensor(q1, dtype=torch.float32)
    return q0[None] + (q1 - q0)[None] * torch.linspace(0.0, 1.0, n)[:, None]


@dataclass
class _Pole:  # the pole as the clearance test reads it (development only: a shifted copy of the measured one)
    pole: object
    r_pole: float
    top: float


@dataclass
class Route:
    kind: str  # "direct" | "via"
    q_via: object = None
    p_via: object = None
    info: dict = field(default_factory=dict)


def plan_route(arms, arm, q_now, T_pre, q_pre, rel, cs, rk, peg, K):
    """Which way to the pose in front of the peg (TCP pose T_pre, joints q_pre) from joints q_now with the cup held as `rel` (the hand
    in the cup frame). -> Route."""
    from . import _hang_mugs_move as HM

    if any(k in K for k in ("bias_x", "bias_y", "bias_r")):  # development only (sensitivity check): the measured pole shifted / fattened
        rk = _Pole(pole=np.asarray(rk.pole, dtype=np.float64)[:2] + np.array([float(K.get("bias_x", 0.0)), float(K.get("bias_y", 0.0))]),
                             r_pole=float(rk.r_pole) + float(K.get("bias_r", 0.0)), top=float(rk.top))
    rin = np.linalg.inv(np.asarray(rel, dtype=np.float64))
    pts = cup_points(cs) @ rin[:3, :3].T + rin[:3, 3]
    c0, s0 = pole_clearance(arms, arm, _lin(q_now, q_pre), pts, rk)
    info = {"direct_mm": round(1000 * c0, 1), "direct_at": round(s0, 2)}
    mode, margin = K.get("route", "auto"), float(K.get("margin", MARGIN))
    if mode == "direct" or (mode == "auto" and c0 >= margin):
        return Route("direct", info=info)
    d, _, toward = HM.peg_frame(peg)
    dh = np.array([d[0], d[1], 0.0])
    dh /= max(float(np.linalg.norm(dh)), 1e-9)
    R_pre = torch.tensor(T_pre[:3, :3], dtype=torch.float32)
    p_pre = np.asarray(T_pre[:3, 3], dtype=np.float64)
    best, tried = None, []
    vias = K.get("vias", VIAS)
    if any(k in K for k in ("via_L", "via_F", "via_U")):  # development only (exploration): one given way round
        vias = [(float(K.get("via_L", 0.0)), float(K.get("via_F", VIAS[0][1])), float(K.get("via_U", 0.0)))]
    for L, F, U in vias:
        p_via = p_pre + L * dh + F * toward + np.array([0.0, 0.0, U])
        q_via, ok = arms.solve(arm, torch.tensor(p_via, dtype=torch.float32), R_pre, q_pre, seeds=16, iters=60)
        if not ok:
            tried.append((L, F, U, None))
            continue
        c = min(pole_clearance(arms, arm, _lin(q_now, q_via), pts, rk)[0], pole_clearance(arms, arm, _lin(q_via, q_pre, 9), pts, rk)[0])
        tried.append((L, F, U, round(1000 * c, 1)))
        if best is None or c > best[0]:
            best = (c, q_via, p_via, (L, F, U))
        if c >= margin:
            break
    info["vias"] = tried
    if best is None or (mode == "auto" and best[0] <= c0):
        return Route("direct", info=info)
    info.update(via=best[3], via_mm=round(1000 * best[0], 1))
    return Route("via", best[1], best[2], info)


def motions(arms, arm, route, T_pre, q_pre, v_turn, acc_turn, K):
    """The motions of a route, in order: [(run name, motion)]. The direct one is V2R's."""
    if route.kind == "direct":
        return [("to_peg", JointMove(q_pre, 0.0, v=v_turn, acc=acc_turn, tol=0.01, cap=110, what="to_peg"))]
    R_pre = torch.tensor(T_pre[:3, :3], dtype=torch.float32)
    out = [("to_via", JointMove(route.q_via, 0.0, v=v_turn, acc=acc_turn, tol=0.01, cap=110, what="to_via"))]
    line = Line(arms, arm, route.q_via, route.p_via, np.asarray(T_pre[:3, 3], dtype=np.float64), R_pre, 0.0, v=float(K.get("v_line", 0.012)), lim=0.05, cap=40, eased=True, what="to_peg")
    if not line.ok:
        line = JointMove(q_pre, 0.0, v=0.04, acc=acc_turn, tol=0.01, cap=60, what="to_peg")
    out.append(("to_peg", line))
    return out
