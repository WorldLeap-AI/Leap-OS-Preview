"""(o_pack) Clearance from the box for scripts/pack_objects_into_box.py: how far the arm's body stays from the measured box (and what is
in it), on a grasp and on the way to it.

Why: in V9R's 200 held-out episodes the box was knocked (>= 10 mm or 5 deg) in 76, and in 53 its pose went out of line at some point.
Grasps whose hand model came within 6 mm of the box model were 374 of 1163
grasp attempts and knocked the box during the grasp in 15 % of them (the others 2-6 %); the move to the pre-grasp was the motion most
often running when the box went out of line. Three things the planner did not see: (1) it judged such grasps with the fingers fully
open (the hand opens only as wide as the grasp needs) and then charged them all the same, however deep they went into the box model;
(2) its arm model has one sphere at each joint and each link's middle, so a wall edge between them is not seen; (3) a move to a
pre-grasp that could not go straight went through the observation pose, and that second leg was not checked at all.

Here: the arm model with the links from the elbow sampled every few centimetres and the fingers as open as the grasp opens them; the
clearance of a pose set or of a joint path as the smallest distance from that model to the obstacle points (negative: into them); and
a move to a pre-grasp that takes, among a few routes (straight; through the pre-grasp raised; through the observation pose and the
raised pre-grasp; through the observation pose), the first whose every leg keeps the clearance, else the one that keeps the most."""

import numpy as np
import torch

from ..motion import Chain, JointMove

LINK_R = 0.04  # the arm model's own link radius (kin.Arms.body)
# [src:hand-set] samples between consecutive link points (joints from the elbow on, then the wrist's last link): 6 per link, ~2-4 cm
LINK_SAMPLES = 6
# [src:hand-set] samples of each leg of a joint-space move (path_clear uses 8)
LEG_SAMPLES = 16
# [src:hand-set] the pre-grasp raised this much for the route that comes down onto it from above
RAISE = (0.12, 0.08)


def dense_body(arms, arm, Q, half=None):
    """arms.body (B, K, 3) with LINK_SAMPLES more points on every link from the elbow on. -> (points (B, K', 3), radii (K',))."""
    Q = torch.as_tensor(Q, dtype=torch.float32, device=arms.device)
    if Q.dim() == 1:
        Q = Q[None]
    P, rad = arms.body(arm, Q, half)
    _, _, jp = arms.fk_batch(arm, Q)
    chain = torch.cat((jp[:, 2:, :], P[:, 9:10, :]), 1)  # joints 3..6 and the wrist's link point (as kin.Arms.body)
    fr = torch.linspace(0.0, 1.0, LINK_SAMPLES + 2, device=arms.device)[1:-1]
    a, b = chain[:, :-1, None, :], chain[:, 1:, None, :]
    extra = (a + (b - a) * fr[None, None, :, None]).reshape(Q.shape[0], -1, 3)
    return torch.cat((P, extra), 1), torch.cat((rad, torch.full((extra.shape[1],), LINK_R, device=arms.device)))


def clearance(arms, arm, Q, obstacles, half=None):
    """Smallest distance (m) from the dense arm model at the poses Q (B, 6) to the obstacle points (N, 3), radii subtracted."""
    if obstacles is None or not len(obstacles):
        return 9.0
    P, rad = dense_body(arms, arm, Q, half)
    O = torch.as_tensor(np.asarray(obstacles), dtype=torch.float32, device=arms.device)
    best = 9.0
    for k in range(0, P.shape[0], 64):
        d = torch.cdist(P[k:k + 64], O[None].expand(min(64, P.shape[0] - k), -1, -1)) - rad[None, :, None]
        best = min(best, float(d.min()))
    return best


def path_samples(q0, waypoints, n=LEG_SAMPLES):
    """Joint-space samples along q0 -> waypoints[0] -> ... (n per leg, the start excluded). -> (M, 6) tensor"""
    out, prev = [], torch.as_tensor(q0, dtype=torch.float32)
    for w in waypoints:
        w = torch.as_tensor(w, dtype=torch.float32)
        f = torch.linspace(0.0, 1.0, n + 1)[1:, None]
        out.append(prev + (w - prev) * f)
        prev = w
    return torch.cat(out, 0)


def checked_move(ctx, arm, goal, grip, via, obstacles, margin, v, tol, cap, what):
    """A joint move from where the arm is to `goal` (a pre-grasp) by the first route whose legs keep `margin` from the obstacles: straight;
    down onto the goal from above (its TCP raised by RAISE, same hand rotation); through `via` (the observation pose) and the raised
    goal; through `via`. None keeps it: the route with the most clearance. -> (motion, info)."""
    arms = ctx.arms
    q0 = ctx.q[arm]
    if obstacles is None or not len(obstacles):
        return JointMove(goal, grip, v=v, tol=tol, cap=cap, what=what), {"route": "straight", "clear": None}
    p, R = arms.fk(arm, goal)
    p = p.numpy().astype(np.float64)
    ups = []
    for dz in RAISE:
        q_up, ok = arms.solve(arm, tuple(p + np.array([0.0, 0.0, dz])), R, goal)
        if ok and float((q_up - torch.as_tensor(goal, dtype=torch.float32)).abs().max()) < 0.8:
            ups.append(q_up)
            break
    routes = [("straight", [goal])]
    routes += [("from above", [ups[0], goal])] if ups else []
    if via is not None:
        routes += [("via observation, from above", [via, ups[0], goal])] if ups else []
        routes += [("via observation", [via, goal])]
    best = None
    for name, ws in routes:
        c = clearance(arms, arm, path_samples(q0, ws), obstacles)
        if c >= margin:
            best = (c, name, ws)
            break
        if best is None or c > best[0]:
            best = (c, name, ws)
    c, name, ws = best
    moves = [JointMove(w, grip, v=v, tol=0.05, cap=cap, what=what + "_via") for w in ws[:-1]] + [JointMove(ws[-1], grip, v=v, tol=tol, cap=cap, what=what)]
    m = moves[0] if len(moves) == 1 else Chain(moves, what=what)
    return m, {"route": name, "clear": round(float(c), 4)}
