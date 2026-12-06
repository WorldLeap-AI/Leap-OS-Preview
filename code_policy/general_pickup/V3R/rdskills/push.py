"""Pushing: move something across the table by pushing it with the fingers from one side (no grasp, no lift).

The pusher is the hand pointing straight down with the fingertips just above the table. Open, the two fingers are a fork: two contact
points on one side of the object; closed, one narrow pusher. Where to push comes from the convex hull of the object's outline
(planar.hull_edges):
  * translate: both fingers on a hull edge with the centroid between them, pushing along the edge's inward normal: the object goes
    straight without turning (two contacts, the resultant passes between them). A displacement is the sum of at most two such pushes.
  * turn: one (closed) pusher near the end of a hull edge, moving on an arc about the centroid: a torque.
Each stroke is planned in full (IK along the whole path) before it is run; after it the caller looks again (planar.register) and plans
the next one from what it sees. Nothing here knows the object: only its observed outline.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from . import calib, planar as PL
from .kin import hand_rot
from .motion import Path, densify

TZ = calib.TABLE_Z
FACE = 0.013  # from the TCP to the finger's pushing face, across the closing axis (10 mm of finger + 3 mm: flat-side pushes of 9-25 cm
# moved the object 1.6-3.7 mm further than asked with 10 mm, on both arms and both hand sides; held-out push_T, 14 strokes)
# A turn stroke (closed pusher on an arc about the centroid) turns the object by less than the arc and drags its centroid along
# (held-out push_T, 39 turn strokes of 5-75 deg): turned ~ 0.72 x arc - 1.5 deg; centroid shift ~ 0.117 mm per degree of arc along the
# pusher's first push direction and 0.077 mm per (signed) degree across it.
TURN_GAIN, TURN_DEAD = 0.72, math.radians(1.5)
TURN_SHIFT = (0.117e-3, 0.077e-3)  # metres per degree of arc: along the first push direction, across it (signed with the turn)


def turn_cmd(angle):
    """Pusher arc (rad, signed) that turns the object by `angle`."""
    return math.copysign((abs(angle) + TURN_DEAD) / TURN_GAIN, angle) if abs(angle) > 1e-4 else 0.0


def turn_shift(direction, arc):
    """Predicted centroid displacement (2,) of a turn stroke with the first push direction `direction` and pusher arc `arc` (rad)."""
    d = np.asarray(direction, dtype=np.float64)
    deg = math.degrees(arc)
    return TURN_SHIFT[0] * abs(deg) * d + TURN_SHIFT[1] * deg * np.array([-d[1], d[0]])
FINGER_W = 0.012  # finger width along the closing axis
TIP_CLEAR = 0.003  # fingertips above the table while pushing


@dataclass
class Stroke:
    kind: str  # 'translate' | 'turn'
    arm: int
    q_above: torch.Tensor  # joints above the start of the stroke
    traj: list  # joint waypoints from there: down, the push, up
    n_down: int
    n_push: int
    grip: float
    start: np.ndarray  # contact midpoint at the start (2,)
    direction: np.ndarray  # push direction at the start (2,)
    amount: float  # metres (translate) or radians (turn)
    yaw: float  # hand yaw A at the start
    cam_behind: bool  # the wrist camera is behind the fingers, looking along the push
    info: dict


def _yaw_for(direction, flip):
    """Hand yaw A (closing axis at heading A) whose link6 -z (the side the wrist camera looks towards) points along `direction`
    (flip: the opposite side leads)."""
    A = math.atan2(-direction[0], direction[1])
    return A + (math.pi if flip else 0.0)


def _follow(arms, arm, q0, poses, max_jump=0.5):
    """IK along [(pos, R)] from q0; -> list of q or None."""
    q, out = torch.as_tensor(q0, dtype=torch.float32), []
    for p, R in poses:
        qn, ok = arms.follow(arm, torch.tensor(p, dtype=torch.float32), R, q, iters=30)
        if not ok or float((qn - q).abs().max()) > max_jump:
            return None
        out.append(qn)
        q = qn
    return out


def plan_stroke(arms, q_now, kind, contact, direction, amount, gap, centre=None, arms_order=(0, 1), lead=0.02, hover=0.05, step=0.009,
                lim=0.07, obstacles=None, slow_len=0.015, slow_step=0.004, curve=0.0):
    """A full push stroke for the first arm (and hand side) that can run it.
    translate: the fingertips' pushing faces start `lead` behind `contact` (the midpoint of the contact line) and move the contact line
               `amount` metres along `direction`.
               With curve != 0 the object's centroid (`centre`) is carried along a circular arc of length `amount` whose heading
               turns by `curve` rad in all: the fork turns with it, steering the object (gentle arcs only: |curve| <= ~0.5).
    turn:      the pusher starts `lead` behind `contact` and then carries the contact point on an arc of `amount` rad (signed) about
               `centre`, its pushing direction turning with it.
    gap: fingertip opening (m) (the fork's width; 0 = closed). -> Stroke or None."""
    d0 = np.asarray(direction, dtype=np.float64)
    d0 = d0 / np.linalg.norm(d0)
    z = TZ + TIP_CLEAR + calib.TIP
    grip = 0.0 if gap < 0.004 else calib.open_cmd(0.5 * gap)
    best = None
    for arm in arms_order:
        for flip in (False, True):
            A0 = _yaw_for(d0, flip)
            pts = []  # (xy of the TCP, yaw)
            start = contact - d0 * (lead + FACE)
            if kind == "translate":
                total, sdist, dists = lead + amount, 0.0, [0.0]
                while sdist < total - 1e-6:  # the last stretch slowly: the object stops where the fingers stop
                    sdist = min(total, sdist + (slow_step if total - sdist <= slow_len else step))
                    dists.append(sdist)
                if abs(curve) < 1e-4 or centre is None:
                    for sd in dists:
                        pts.append((start + d0 * sd, A0))
                else:
                    a0 = math.atan2(d0[1], d0[0])
                    rel = np.asarray(contact, dtype=np.float64) - np.asarray(centre, dtype=np.float64)  # contact midpoint seen from the centroid
                    for sd in dists:
                        if sd <= lead:
                            pts.append((start + d0 * sd, A0))
                            continue
                        ell = sd - lead
                        th = curve * ell / amount
                        cen = np.asarray(centre, dtype=np.float64) + (amount / curve) * np.array([math.sin(a0 + th) - math.sin(a0), -math.cos(a0 + th) + math.cos(a0)])
                        cth, sth = math.cos(th), math.sin(th)
                        Rm = np.array([[cth, -sth], [sth, cth]])
                        pts.append((cen + Rm @ rel - (Rm @ d0) * FACE, A0 + th))
            else:
                n0 = max(1, int(math.ceil(lead / step)))
                for k in range(n0 + 1):
                    pts.append((start + d0 * lead * k / n0, A0))
                r = contact - centre
                n1 = max(2, int(math.ceil(abs(amount) * np.linalg.norm(r) / step)))
                for k in range(1, n1 + 1):
                    phi = amount * k / n1
                    c, s = math.cos(phi), math.sin(phi)
                    Rm = np.array([[c, -s], [s, c]])
                    pts.append((centre + Rm @ r - (Rm @ d0) * FACE, A0 + phi))
            poses_push = [(np.array([p[0], p[1], z]), hand_rot(a, 0.0)) for p, a in pts]
            p_above = np.array([pts[0][0][0], pts[0][0][1], z + hover])
            qa, ok = arms.solve(arm, torch.tensor(p_above, dtype=torch.float32), hand_rot(pts[0][1], 0.0), q_now[arm], seeds=24, iters=50)
            if not ok:
                continue
            down = [(p_above + (poses_push[0][0] - p_above) * k / 3, poses_push[0][1]) for k in range(1, 4)]
            qd = _follow(arms, arm, qa, down)
            if qd is None:
                continue
            qp = _follow(arms, arm, qd[-1], poses_push[1:])
            if qp is None:
                continue
            p_end = poses_push[-1][0]
            up = [(p_end + np.array([0.0, 0.0, hover]) * k / 2, poses_push[-1][1]) for k in range(1, 3)]
            qu = _follow(arms, arm, qp[-1], up)
            if qu is None:
                continue
            if obstacles is not None and len(obstacles) and not bool(arms.clear(arm, torch.stack(qp), table_margin=-0.02, obstacles=obstacles, obstacle_margin=0.0).all()):
                continue
            move = float((qa - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
            cost = move + (0.0 if not flip else 0.3)
            if best is None or cost < best[0]:
                traj = densify(qa, qd, lim)
                n_down = len(traj)
                push = densify(qd[-1], qp, lim)
                rise = densify(qp[-1], qu, lim)
                best = (cost, Stroke(kind, arm, qa, traj + push + rise, n_down, len(push), grip, np.asarray(contact, dtype=np.float64), d0, float(amount),
                                     A0, not flip, {"flip": flip, "steps": n_down + len(push) + len(rise)}))
        if best is not None:
            break
    return None if best is None else best[1]


def _fork(e: PL.HullEdge):
    """Where the fingers go on a hull edge: (contact midpoint, fingertip gap; 0 = closed)."""
    if e.solid > 0.6:  # a flat side: the fork centred where the centroid projects, as wide as the side allows
        m = e.a + (e.b - e.a) * e.s_c
        half = min(e.s_c, 1.0 - e.s_c) * e.length - 0.5 * FINGER_W - 0.002
    else:  # the edge spans a hollow: the fingers on its two end corners
        m = 0.5 * (e.a + e.b)
        half = 0.5 * e.length - 0.004
    half = min(half, 0.5 * calib.OPEN_GAP - 0.003)
    gap = 0.0 if half < 0.010 else 2.0 * half - FINGER_W  # the finger centres sit at +-(gap + width) / 2
    if gap <= 0.0:
        m = e.a + (e.b - e.a) * e.s_c
    return m, max(gap, 0.0)


def _turn(edges, c, angle, max_turn):
    """A turn stroke by `angle` (capped): a closed pusher near the end of the hull edge that gives the longest lever in that sense."""
    best = None
    for e in edges:
        for end, other in ((e.a, e.b), (e.b, e.a)):
            t = (other - end) / e.length
            p = end + t * min(0.008, 0.3 * e.length)
            torque = float(np.cross(p - c, e.n_in))
            if torque * angle <= 0:
                continue
            if best is None or abs(torque) > best[0]:
                best = (abs(torque), p, e)
    if best is None or best[0] < 0.008:
        return None
    _, p, e = best
    return {"kind": "turn", "contact": p, "direction": e.n_in, "amount": math.copysign(min(abs(angle), max_turn), angle), "gap": 0.0, "centre": c, "lever": best[0]}


def _arc(dist, phi):
    """Arc from here to a point `dist` away at bearing `phi` off the present heading, tangent to the heading: (length, total turn)."""
    return (dist * phi / math.sin(phi) if abs(phi) > 1e-3 else dist), 2.0 * phi


def choose(shape: PL.Raster, goal, pos_tol=0.0045, yaw_tol=math.radians(4.5), max_turn=math.radians(75.0), max_push=0.25, back=0.09,
           steer=math.radians(12.0), arrive_tol=math.radians(18.0), overshoot=0.002, reach=((-0.52, 0.52), (-0.34, 0.12))):
    """The next stroke towards `goal` (a planar.register result: the motion that would lay the shape on its target).
    -> dict(kind, contact, direction, amount, gap, centre, why[, curve]) or None when within tolerance (or nothing sensible is left).

    Only FLAT, WIDE sides are pushed on (both fingers on the side, the centroid between them): on held-out data such pushes went
    straight (yaw change ~0 deg, 1-5 mm sideways over 25 cm); pushes on hull edges that span a hollow turned the object 13-14 deg and a
    closed pusher on a 2 cm end face let it swing 37 deg. Small misalignments (<= `steer`) are steered out during the push itself
    (the fork follows an arc: `curve`), bigger ones need a turn stroke first. Turning in place drags the centroid (turn_shift), so:
      1. far away: turn so that a flat side's push points at a waypoint `back` metres behind the target on the target's own axis, push there;
      2. behind the target (a push from here arrives within `arrive_tol` of the target's heading): turn until the side's push points at
         the target, push the measured distance, aiming off by the drift the last turn will cause;
      3. at the target: the small turn that is left."""
    edges, c = PL.hull_edges(shape)
    if not edges:
        return None
    dth = PL.wrap(goal["theta"])
    cs, sn = math.cos(goal["theta"]), math.sin(goal["theta"])
    R = np.array([[cs, -sn], [sn, cs]])
    p_t = R @ (c - goal["c"]) + goal["c"] + goal["t"]  # where the centroid should end
    dist = float(np.linalg.norm(p_t - c))
    if dist < pos_tol and abs(dth) < yaw_tol:
        return None
    if dist < 0.012 and abs(dth) >= yaw_tol:
        t = _turn(edges, c, turn_cmd(dth), max_turn)
        if t is not None:
            return {**t, "why": "final turn"}
    stable = [e for e in edges if 0.15 < e.s_c < 0.85]
    flat = [e for e in stable if e.solid > 0.6] or stable
    if not flat:
        return None
    best = None
    for e in flat:
        m, gap = _fork(e)
        a_now = math.atan2(e.n_in[1], e.n_in[0])
        a_t = a_now + dth  # this side's push direction once the shape has the target's heading
        n_t = np.array([math.cos(a_t), math.sin(a_t)])
        pen = (2.0 if gap <= 0.0 else 0.0) + (0.0 if e.solid > 0.6 else 1.0)
        to_t = p_t - c
        phi_t = PL.wrap(math.atan2(to_t[1], to_t[0]) - a_now)  # turn that points this side's push at the target
        arrive = PL.wrap(dth - phi_t)  # heading error left after pushing straight at the target from here
        if dist < 0.012:  # a few mm off, heading fine: one short push if a side faces the right way
            if abs(phi_t) >= math.radians(20.0):
                continue
            plan = (abs(phi_t) + pen - 3.0, {"kind": "translate", "contact": m, "direction": e.n_in, "amount": max(dist * math.cos(phi_t) - overshoot, 0.002),
                                           "gap": gap, "centre": c, "why": "trim"})
        elif abs(arrive) <= arrive_tol or (dist < back + 0.05 and abs(arrive) <= 2.0 * arrive_tol):
            if abs(phi_t) <= steer:
                # aim off by what the last turn (heading left after this arc) will drag the centroid
                left = PL.wrap(dth - 2.0 * phi_t)
                aim = p_t
                if abs(left) >= yaw_tol:
                    ft = _turn(edges, c, turn_cmd(left), max_turn)
                    if ft is not None:
                        c2, s2 = math.cos(2.0 * phi_t), math.sin(2.0 * phi_t)
                        d_f = np.array([[c2, -s2], [s2, c2]]) @ np.asarray(ft["direction"])
                        aim = p_t - turn_shift(d_f, ft["amount"])
                to_a = aim - c
                d_a = float(np.linalg.norm(to_a))
                phi_a = PL.wrap(math.atan2(to_a[1], to_a[0]) - a_now)
                L, curve = _arc(d_a, phi_a)
                plan = (pen - 3.0, {"kind": "translate", "contact": m, "direction": e.n_in, "amount": min(max(L - overshoot, 0.002), max_push), "curve": curve, "gap": gap,
                                    "centre": c, "why": "final push", "left_deg": round(math.degrees(left), 1)})
            else:
                t = _turn(edges, c, turn_cmd(phi_t), max_turn)
                if t is None:
                    continue
                plan = (abs(phi_t) + pen - 2.0, {**t, "why": "aim at target", "arrive_deg": round(math.degrees(arrive), 1)})
        else:
            W = p_t - back * n_t
            to_w = W - c
            d_w = float(np.linalg.norm(to_w))
            phi_w = PL.wrap(math.atan2(to_w[1], to_w[0]) - a_now)
            inside = reach[0][0] < W[0] < reach[0][1] and reach[1][0] < W[1] < reach[1][1]
            if d_w < 0.03:  # at the waypoint with the wrong heading: turn towards the target
                t = _turn(edges, c, turn_cmd(phi_t), max_turn)
                if t is None:
                    continue
                plan = (abs(phi_t) + pen, {**t, "why": "turn at waypoint"})
            elif abs(phi_w) > steer:
                t = _turn(edges, c, turn_cmd(phi_w), max_turn)
                if t is None:
                    continue
                plan = (abs(phi_w) + abs(PL.wrap(a_t - (a_now + phi_w))) + pen + (0.0 if inside else 2.0), {**t, "why": "aim"})
            else:
                L, curve = _arc(d_w, phi_w)
                if L > max_push:
                    L, curve = max_push, curve * max_push / L
                plan = (abs(PL.wrap(a_t - (a_now + curve))) + pen + (0.0 if inside else 2.0),
                        {"kind": "translate", "contact": m, "direction": e.n_in, "amount": max(L, 0.01), "curve": curve, "gap": gap, "centre": c,
                         "why": "carry", "to_waypoint": round(d_w, 3)})
        if best is None or plan[0] < best[0]:
            best = plan
    return None if best is None else best[1]


def look_pose(arms, arm, q_near, centre, yaw, height=0.14, ahead=0.035):
    """Joints for a close oblique look at the table point `centre` with the hand pointing straight down: the wrist camera (5 cm to one
    side of the TCP, looking 30 deg off the vertical across the fingertips) then has `centre` near its optical axis. The hand heading
    `yaw` and its opposite are tried first (the smallest move after a stroke), then the two crosswise headings, then a higher pose.
    -> (q, yaw used) or None."""
    for h, yaws in ((height, (yaw, yaw + math.pi)), (height, (yaw + 0.5 * math.pi, yaw - 0.5 * math.pi)), (height + 0.04, (yaw, yaw + math.pi, yaw + 0.5 * math.pi, yaw - 0.5 * math.pi))):
        best = None
        for A in yaws:
            w = np.array([-math.sin(A), math.cos(A)])
            p = np.array([centre[0] - ahead * w[0], centre[1] - ahead * w[1], TZ + h])
            q, ok = arms.solve(arm, torch.tensor(p, dtype=torch.float32), hand_rot(A, 0.0), q_near, seeds=24, iters=50)
            if ok:
                move = float((q - torch.as_tensor(q_near, dtype=torch.float32)).abs().max())
                if best is None or move < best[0]:
                    best = (move, q, A)
        if best is not None:
            return best[1], best[2]
    return None
