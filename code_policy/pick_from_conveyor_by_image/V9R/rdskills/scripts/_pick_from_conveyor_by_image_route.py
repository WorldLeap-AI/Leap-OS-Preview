"""pick_from_conveyor_by_image: the left hand's free move to the start pose of a catch, checked against the thing it is about to take.

The move runs straight in joint space from wherever the hand is (usually its look pose, the wrist camera over the belt) to the
catch's pre-hover pose. For a grasp from the side the hand turns from pointing down to pointing across the belt on that move, and
its fingertips swing out over the belt and down through the place where the thing rides at that moment. In the previous version's
held-out runs, of 32 side grasps of tall things 12 were lost with the thing knocked over on this move, 19-31 steps before the
catch itself began; the other 20 were held.

So the move is checked first, with the robot model (kin.Arms.body: sample points of the fingers, the cross beam, the palm, the wrist
camera and the forearm) against the thing's measured shape riding the belt (a column: its outline's half diagonal, its height). Where
a point of the hand would come inside the column, the hand goes through a waypoint instead - the start pose's own orientation,
straight above the start pose, high enough to pass over the thing - without stopping there, at a brisker pace so that it still
arrives in time. Where no such way is clear and in time, the plain move is made as before.

Uses the robot model and the thing's measured shape only.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib
from ..motion import JointMove, Path

V_ROUTE = (0.15, 0.18)  # [src:calib] rad a step through the waypoint (the plain move: 0.12; the first move to the look pose runs at 0.18)
PAD_XY, PAD_TOP = 0.0, 0.0  # [src:rl] m: the column is this much wider (each side) and higher than measured.
# Chosen by task outcome: dose runs on 52 development layouts whose first grasp had been a side grasp, whole episodes (rule written before the runs): (0, 0) -> 41, (1.5 cm, 3 cm) -> 38, (3 cm, 6 cm) -> 40 successes of 52.
OVER = (0.02, 0.06, 0.10)  # [src:hand-set] m: at the waypoint the hand's lowest point is this far above the padded column
LAG = 2  # [src:calib] steps the arm trails its joint references on a free move
ROUND = 5  # [src:hand-set] steps of the running mean that rounds the corner at the waypoint
SETTLE = 2  # [src:hand-set] steps kept free between the last reference and the start of the catch's own path
GAP = 0.03  # [src:hand-set] m: the hand stays at least this far from the other arm on the way


def column(est, t_ref):
    """The column a thing fills on the belt: (centre xy at step t_ref, t_ref, radius, top z)."""
    return (np.asarray(est.centre, dtype=np.float64)[:2].copy(), int(t_ref), 0.5 * math.hypot(float(est.size[0]), float(est.size[1])),
            float(est.table_z) + float(est.height))


def move_refs(q0, goal, v, acc=JointMove.ACC):
    """The joint references of motion.JointMove(q0 -> goal), one a step (trapezoid in the largest joint's distance)."""
    ref, goal = torch.as_tensor(q0, dtype=torch.float32).clone(), torch.as_tensor(goal, dtype=torch.float32)
    speed, out = 0.0, []
    while len(out) < 400:
        err = goal - ref
        d = float(err.abs().max())
        if d <= 1e-6:
            break
        speed = min(v, speed + acc, math.sqrt(2 * acc * d))
        ref = ref + err * min(1.0, speed / d)
        out.append(ref.clone())
    return out


def through_refs(q0, via, goal, v, acc=JointMove.ACC):
    """Joint references q0 -> via -> goal without a stop at the waypoint: one trapezoid over the summed largest-joint distances, the
    corner at the waypoint rounded by a running mean (so the path cuts the corner a little: check the result, not the waypoint)."""
    pts = [torch.as_tensor(q, dtype=torch.float32) for q in (q0, via, goal)]
    seg = [float((b - a).abs().max()) for a, b in zip(pts[:-1], pts[1:])]
    total = seg[0] + seg[1]
    s, speed, out = 0.0, 0.0, []
    while total - s > 1e-6 and len(out) < 400:
        speed = min(v, speed + acc, math.sqrt(2 * acc * (total - s)))
        s = min(total, s + speed)
        if s <= seg[0]:
            out.append(pts[0] + (pts[1] - pts[0]) * (s / max(seg[0], 1e-9)))
        else:
            out.append(pts[1] + (pts[2] - pts[1]) * min(1.0, (s - seg[0]) / max(seg[1], 1e-9)))
    if not out:
        return [pts[2].clone()]
    Q = torch.stack(out)
    h = ROUND // 2
    pad = torch.cat((pts[0][None].expand(h, -1), Q, Q[-1:].expand(h, -1)))
    Qs = torch.stack([pad[i : i + ROUND].mean(0) for i in range(len(out))])
    return [q for q in Qs] + [pts[2].clone()]


def first_hit(arms, arm, refs, t0, cols, v, lag=LAG):
    """The first reference at which a sample point of the hand would be inside a thing's (padded) column, or None. refs[k] is
    commanded at step t0 + k and reached about `lag` steps later; the things ride on with the belt meanwhile.
    -> None or (k, index of the point, how deep inside the column's wall in m)."""
    if not refs or not cols:
        return None
    P, rad = arms.body(arm, torch.stack([torch.as_tensor(q, dtype=torch.float32) for q in refs]))
    P, rad = P.cpu().numpy().astype(np.float64), rad.cpu().numpy().astype(np.float64)
    tt = t0 + lag + np.arange(len(refs), dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)[:2]
    best = None
    for xy, t_ref, r, top in cols:
        c = np.asarray(xy, dtype=np.float64)[None, :] + v[None, :] * (tt - t_ref)[:, None]
        d = np.linalg.norm(P[:, :, :2] - c[:, None, :], axis=-1) - rad[None, :] - r - PAD_XY
        inside = (d < 0.0) & (P[:, :, 2] - rad[None, :] < top + PAD_TOP)
        if inside.any():
            k = int(np.argmax(inside.any(1)))
            j = int(np.argmin(np.where(inside[k], d[k], 1.0)))
            if best is None or k < best[0]:
                best = (k, j, float(-d[k, j]))
    return best


def start_route(arms, arm, q0, c, cols, v, t_now, q_other=None):
    """The motion that takes the hand from joints q0 to the start pose of catch c without touching the things in cols (see
    column()), or None for the plain joint move. -> (motion or None, note)."""
    q0 = torch.as_tensor(q0, dtype=torch.float32)
    q_start = torch.as_tensor(c.q_start, dtype=torch.float32)
    from .. import belt_move as BM

    plain = move_refs(q0, q_start, BM.V_MOVE)
    hit = first_hit(arms, arm, plain, t_now, cols, v)
    if hit is None:
        return None, None
    note = {"hit": {"k": hit[0], "of": len(plain), "point": hit[1], "deep": round(hit[2], 3)}}
    if hit[0] == 0:
        return None, dict(note, way="the hand is beside the thing already")
    room = int(c.t_start) - int(t_now) - 1 - SETTLE  # references that can be played before the catch's own path begins
    p_start, R = np.asarray(c.pose_at(c.t_pre), dtype=np.float64), torch.as_tensor(c.R, dtype=torch.float32)
    Ps, rad = arms.body(arm, q_start)
    low = float((Ps[0, :14, 2] - rad[:14]).min())  # the hand's lowest point at the start pose
    # nothing on the way may be lower than the start pose itself is (a level hand's cross beam is within the body model's margin of
    # the belt there, by the catch's own plan), or than the model's usual margin over the table
    floor = min(calib.TABLE_Z + 0.01, float((Ps[0, :, 2] - rad).min()) - 0.003)
    top = max(col[3] for col in cols) + PAD_TOP
    why = []
    for over in OVER:
        dz = top + over - low
        if dz < 0.02:
            continue
        q_via, ok = arms.follow(arm, torch.tensor(p_start + np.array([0.0, 0.0, dz]), dtype=torch.float32), R, q_start)
        if not ok:
            q_via, ok = arms.solve(arm, torch.tensor(p_start + np.array([0.0, 0.0, dz]), dtype=torch.float32), R, q_start)
        if not ok:
            why.append(f"+{dz:.2f}: out of reach")
            continue
        for vv in V_ROUTE:
            refs = through_refs(q0, q_via, q_start, vv)
            if len(refs) + LAG > room:
                why.append(f"+{dz:.2f} at {vv}: {len(refs)} steps, room {room}")
                continue
            h2 = first_hit(arms, arm, refs, t_now, cols, v)
            if h2 is not None:
                why.append(f"+{dz:.2f} at {vv}: touches at {h2[0]}/{len(refs)}")
                break  # (a faster pace takes the same way)
            Q = torch.stack(refs)
            Pq, rq = arms.body(arm, Q)
            if float((Pq[..., 2] - rq).min()) < floor or not bool(arms.clear(arm, Q, table_margin=-1.0).all()):
                why.append(f"+{dz:.2f}: not clear of the table or the rig")
                break
            if q_other is not None:
                other = 1 - arm
                ql, qr = (Q, torch.as_tensor(q_other, dtype=torch.float32)[None].expand(len(refs), -1)) if arm == 0 else (torch.as_tensor(q_other, dtype=torch.float32)[None].expand(len(refs), -1), Q)
                g = arms.gap(ql, qr)
                if float(torch.as_tensor(g).min()) < GAP:
                    why.append(f"+{dz:.2f}: {float(torch.as_tensor(g).min()):.3f} m from arm {other}")
                    break
            note.update(way="over", rise=round(dz, 3), v=vv, steps=len(refs), room=room)
            return Path(refs, c.open_cmd, settle_tol=0.02, cap=max(1, room - len(refs)), what="to_start_over"), note
    return None, dict(note, way="no way round in time", tried=why[:6])
