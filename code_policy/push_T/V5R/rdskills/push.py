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
                lim=None, obstacles=None, slow_len=0.015, slow_step=0.004, curve=0.0, travel=None, short=0.035, dwell=4, tip_profile=None, tip_sites=None, tip_height=None, palm_clear=None):
    """A full push stroke for the first arm (and hand side) that can run it.
    translate: the fingertips' pushing faces start `lead` behind `contact` (the midpoint of the contact line) and move the contact line
               `amount` metres along `direction`.
               With curve != 0 the object's centroid (`centre`) is carried along a circular arc of length `amount` whose heading
               turns by `curve` rad in all: the fork turns with it, steering the object (gentle arcs only: under ~0.6 rad per metre;
               held-out push_T: arcs of 2-3.5 rad/m threw the block off the fork).
               With travel (a unit vector within ~10 deg of `direction`) the fork touches along `direction` (square to the side) and then
               moves along `travel` without turning: inside the friction cone the object goes with it, keeping its heading.
    turn:      the pusher starts `lead` behind `contact` and then carries the contact point on an arc of `amount` rad (signed) about
               `centre`, its pushing direction turning with it.
    gap: fingertip opening (m) (the fork's width; 0 = closed). -> Stroke or None."""
    d0 = np.asarray(direction, dtype=np.float64)
    d0 = d0 / np.linalg.norm(d0)
    if lim is None:  # joint step limit: a turn stroke is mostly the wrist turning with a light pusher (it may go faster)
        lim = 0.11 if kind == "turn" else 0.07
    z = TZ + (TIP_CLEAR if tip_height is None else tip_height) + calib.TIP
    original_contact=contact
    grip = 0.0 if gap < 0.004 else calib.open_cmd(0.5 * gap)
    best = None
    for arm in arms_order:
        for flip in (False, True):
            contact=original_contact if tip_sites is None else tip_sites[int(flip)]
            if contact is None:continue
            A0 = _yaw_for(d0, flip)
            face,side=FACE,0.
            if tip_profile is not None:
                beta,face,side,width,shield=tip_profile[int(flip)]
                if not np.isfinite(shield) or shield<(TIP_CLEAR if tip_sites is None else .0025):continue  # [src:calib] the leading outer surface must project ahead of the finger channel
                A0+=math.radians(beta)
            pts = []  # (xy of the TCP, yaw)
            start = contact - d0 * (lead + FACE)
            if kind == "translate":
                total, sdist, dists = lead + amount, 0.0, [0.0]
                while sdist < total - 1e-6:  # the last stretch slowly: the object stops where the fingers stop
                    near_edge=abs(sdist-lead)<FACE  # [src:calib] approach the exterior surface with short increments
                    advance=min(slow_step,.003) if near_edge and tip_profile is not None else (slow_step if total-sdist<=slow_len else step)
                    sdist=min(total,sdist+advance)
                    dists.append(sdist)
                if travel is not None:
                    tv = np.asarray(travel, dtype=np.float64)
                    tv = tv / np.linalg.norm(tv)
                    for sd in dists:
                        pts.append((start + d0 * min(sd, lead) + tv * max(sd - lead, 0.0), A0))
                elif abs(curve) < 1e-4 or centre is None:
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
                n0 = max(1, int(math.ceil(lead / (min(.003,step) if tip_profile is not None else step))))
                for k in range(n0 + 1):
                    pts.append((start + d0 * lead * k / n0, A0))
                r = contact - centre
                n1 = max(2, int(math.ceil(abs(amount) * np.linalg.norm(r) / step)))
                for k in range(1, n1 + 1):
                    phi = amount * k / n1
                    c, s = math.cos(phi), math.sin(phi)
                    Rm = np.array([[c, -s], [s, c]])
                    pts.append((centre + Rm @ r - (Rm @ d0) * FACE, A0 + phi))
            if tip_profile is not None:
                # [src:calib] Place the measured leading patch at the selected contact throughout a straight or circular path.
                corrected=[]
                for p,a in pts:
                    phi=a-A0
                    cs,sn=math.cos(phi),math.sin(phi)
                    normal=np.array([[cs,-sn],[sn,cs]])@d0
                    tangent=np.array([-normal[1],normal[0]])
                    corrected.append((p+(FACE-face)*normal-side*tangent,a))
                pts=corrected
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
            # a short stroke ends before the arm has caught up with its command (it runs 1-2 steps behind): the pusher then stops
            # 5-8 mm short and a push of that size does nothing (held-out push_T: four 6 mm nudges, none moved the block). The end
            # pose is held for a few steps before the hand rises.
            run_len = amount if kind == "translate" else abs(amount) * float(np.linalg.norm(np.asarray(contact) - np.asarray(centre)))
            if run_len < short:
                qp = qp + [qp[-1]] * dwell
            p_end = poses_push[-1][0]
            up = [(p_end + np.array([0.0, 0.0, hover]) * k / 2, poses_push[-1][1]) for k in range(1, 3)]
            qu = _follow(arms, arm, qp[-1], up)
            if qu is None:
                continue
            if palm_clear is not None and not palm_clear(arms, arm, torch.stack([qa, *qd, *qp, *qu])):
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
                                     A0, not flip, {"flip": flip, "steps": n_down + len(push) + len(rise), "pushing_face":face,"side_offset":side}))
        if best is not None:
            break
    return None if best is None else best[1]


def _fork(e: PL.HullEdge):
    """Where the fingers go on a hull edge: (contact midpoint, fingertip gap; 0 = closed)."""
    if e.solid > 0.6:
        # a flat side: the fork as wide as the side allows, centred on the side, moved towards the centroid's projection only as far as
        # needed to keep the centroid between the fingers (a wide fork holds the heading; a fork centred on the projection of an
        # off-centre centroid was narrow or closed and let the block swing: held-out push_T)
        E = 0.5 * e.length - 0.5 * FINGER_W - 0.002  # finger centres at most this far from the side's middle
        off = (e.s_c - 0.5) * e.length
        cap = 0.5 * calib.OPEN_GAP - 0.003
        if E >= abs(off) + 0.006:
            half = min(E, cap)
            shift = math.copysign(min(max(abs(off) - (half - 0.006), 0.0), E - half), off)
            m = 0.5 * (e.a + e.b) + (e.b - e.a) / e.length * shift
        else:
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


def _turn(edges, c, angle, max_turn, rank=0):
    """A turn stroke by `angle` (capped): a closed pusher near the end of the hull edge that gives the longest lever in that sense
    (rank 1: the next best place, on another edge - for when the first did nothing)."""
    opts = []
    for e in edges:
        for end, other in ((e.a, e.b), (e.b, e.a)):
            t = (other - end) / e.length
            p = end + t * min(0.008, 0.3 * e.length)
            torque = float((p[0]-c[0])*e.n_in[1]-(p[1]-c[1])*e.n_in[0])
            if torque * angle <= 0 or abs(torque) < 0.008:
                continue
            opts.append((abs(torque), p, e))
    opts.sort(key=lambda o: -o[0])
    picked = []
    for o in opts:  # one place per edge
        if all(o[2] is not q[2] for q in picked):
            picked.append(o)
    if len(picked) <= rank:
        return None
    best = picked[rank]
    _, p, e = best
    return {"kind": "turn", "contact": p, "direction": e.n_in, "amount": math.copysign(min(abs(angle), max_turn), angle), "gap": 0.0, "centre": c, "lever": best[0]}


def _nudge(shape: PL.Raster, c, to, pusher=0.024):
    """A short closed-pusher push that moves the centroid by the vector `to` whatever sides the shape has: the pusher (the closed
    fingers, `pusher` wide) comes from behind along `to` on the line through the centroid, moved sideways by a few mm so that what it
    touches first lies evenly about that line (then it pushes through the centre of friction and the shape hardly turns)."""
    d = float(np.linalg.norm(to))
    if d < 1e-4:
        return None
    u = np.asarray(to, dtype=np.float64) / d
    w = np.array([-u[1], u[0]])
    P = shape.points() - c
    s, l = P @ u, P @ w
    best = None
    for o in (0.0, 0.004, -0.004, 0.008, -0.008):
        band = np.abs(l - o) <= 0.5 * pusher
        if band.sum() < 5:
            continue
        s0 = float(s[band].min())
        first = band & (s < s0 + 0.002)
        arm_ = float(l[first].mean())  # lever of the first contact about the centroid line
        val = abs(arm_) + 0.2 * abs(o)
        if best is None or val < best[0]:
            best = (val, s0, o, arm_)
    if best is None or abs(best[3]) > 0.012:
        return None
    _, s0, o, arm_ = best
    return {"kind": "translate", "contact": c + u * s0 + w * o, "direction": u, "amount": d, "gap": 0.0, "centre": c, "why": "nudge", "lever_mm": round(1000 * arm_, 1)}


def _arc(dist, phi):
    """Arc from here to a point `dist` away at bearing `phi` off the present heading, tangent to the heading: (length, total turn)."""
    return (dist * phi / math.sin(phi) if abs(phi) > 1e-3 else dist), 2.0 * phi


def choose(shape: PL.Raster, goal, pos_tol=0.0045, yaw_tol=math.radians(4.5), max_turn=math.radians(110.0), max_push=0.25, back=0.09,
           steer=math.radians(10.0), arrive_tol=math.radians(18.0), overshoot=0.002, reach=((-0.52, 0.52), (-0.34, 0.12)),
           approaching=False, avoid=(), max_curv=0.6, nudge_max=0.05, turn_first=math.radians(8.0), near=0.05, nudge_min=0.0, nudge_cut=0.004):
    """The next stroke towards `goal` (a planar.register result: the motion that would lay the shape on its target).
    -> dict(kind, contact, direction, amount, gap, centre, why[, curve]) or None when within tolerance (or nothing sensible is left).

    Only FLAT, WIDE sides are pushed on (both fingers on the side, the centroid between them): on held-out data such pushes went
    straight (yaw change ~0 deg, 1-5 mm sideways over 25 cm); pushes on hull edges that span a hollow turned the object 13-14 deg and a
    closed pusher on a 2 cm end face let it swing 37 deg. Small misalignments (<= `steer`) are steered out during the push itself
    (the fork follows an arc: `curve`), bigger ones need a turn stroke first. Turning in place drags the centroid (turn_shift), so:
      1. far away: turn so that a flat side's push points at a waypoint `back` metres behind the target on the target's own axis, push there;
      2. behind the target: turn to the target's heading (more than `turn_first` off), then push straight at the target with the fork
         square to the side (it may travel up to `steer` off the side's normal), aiming off by the drift the last turn will cause;
      3. at the target: the small turn that is left; then, if a few mm are left, a short closed-pusher push through the centroid.
    approaching: the last stroke already belonged to step 2 (stay in it: turning drags the centroid, which would otherwise flip the
    decision back to step 1 when the target is near). avoid: 'why' labels of strokes that could not be planned (try something else)."""
    edges, c = PL.hull_edges(shape)
    if not edges:
        return None
    if approaching:
        arrive_tol = math.radians(60.0)
    dth = PL.wrap(goal["theta"])
    cs, sn = math.cos(goal["theta"]), math.sin(goal["theta"])
    R = np.array([[cs, -sn], [sn, cs]])
    p_t = R @ (c - goal["c"]) + goal["c"] + goal["t"]  # where the centroid should end
    dist = float(np.linalg.norm(p_t - c))
    if dist < pos_tol and abs(dth) < yaw_tol:
        return None
    if dist < near and abs(dth) >= yaw_tol and ("final turn", "turn") not in avoid:
        # at the target (within `near`): only the heading, then the last millimetres - never a big turn to point a side at a target
        # that is 1-3 cm away (held-out push_T: a 110 deg 'aim' turn 13 mm from the target)
        t = _turn(edges, c, turn_cmd(dth), max_turn)
        if t is not None:
            return {**t, "why": "final turn"}
    if dist < near and abs(dth) >= yaw_tol and ("final turn (other corner)", "turn") not in avoid:
        t = _turn(edges, c, turn_cmd(dth), max_turn, rank=1)
        if t is not None:
            return {**t, "why": "final turn (other corner)"}
    if nudge_min <= dist < nudge_max and abs(dth) < yaw_tol and ("nudge", "translate") not in avoid:
        # the heading is right, up to 5 cm off: a short push through the centroid. Short pushes stick and slip (held-out push_T:
        # commanded 5-6 mm -> 0 mm, 10-12 mm -> 14-18 mm, 37 mm -> 42 mm); the script adds what the last nudge fell short by to the
        # next one. (nudge_min > 0: nothing under that is tried and nudge_cut is taken off the rest; 13/16 without, 12/16 with 1 cm / 4 mm.)
        nd = _nudge(shape, c, p_t - c)
        if nd is not None:
            nd["amount"] = max(nudge_min, nd["amount"] - nudge_cut) if nudge_min > 0 else nd["amount"]
            return nd
    if dist < near and abs(dth) < yaw_tol:  # at the target with the right heading and no nudge possible: leave it
        return None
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
            # turning to the target's heading first is worth it when the target then still lies within what the fork can steer to
            square_up = abs(dth) > turn_first and abs(arrive) <= steer - math.radians(2.0)
            if abs(phi_t) <= steer and not square_up:
                # the fork stays square to the side and travels straight at the aim point (up to `steer` off the side's normal: inside
                # the friction cone the block goes with the fork and keeps its heading); the heading left is turned out at the end
                left = dth
                aim = p_t
                if abs(left) >= yaw_tol:
                    ft = _turn(edges, c, turn_cmd(left), max_turn)
                    if ft is not None:
                        aim = p_t - turn_shift(ft["direction"], ft["amount"])
                to_a = aim - c
                d_a = float(np.linalg.norm(to_a))
                plan = (pen - 3.0, {"kind": "translate", "contact": m, "direction": e.n_in, "amount": min(max(d_a - overshoot, 0.002), max_push), "travel": to_a / max(d_a, 1e-6),
                                    "gap": gap, "centre": c, "why": "final push", "left_deg": round(math.degrees(left), 1)})
            else:
                ang = dth if square_up else phi_t  # to the target's heading, or the side pointed at the target
                t = _turn(edges, c, turn_cmd(ang), max_turn)
                if t is None:
                    continue
                plan = (abs(ang) + pen - 2.0, {**t, "why": "aim at target", "arrive_deg": round(math.degrees(arrive), 1)})
        else:
            W = p_t - back * n_t
            to_w = W - c
            d_w = float(np.linalg.norm(to_w))
            phi_w = PL.wrap(math.atan2(to_w[1], to_w[0]) - a_now)
            inside = reach[0][0] < W[0] < reach[0][1] and reach[1][0] < W[1] < reach[1][1]
            if d_w < 0.03:  # at the waypoint with the wrong heading: turn to the target's heading (or towards the target)
                t = _turn(edges, c, turn_cmd(dth if abs(arrive) <= steer - math.radians(2.0) and abs(dth) > math.radians(3.0) else phi_t), max_turn)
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
                if abs(curve) <= max_curv * L:  # a gentle arc: the fork steers the block on the way
                    if L > max_push:
                        L, curve = max_push, curve * max_push / L
                    plan = (abs(PL.wrap(a_t - (a_now + curve))) + pen + (0.0 if inside else 2.0),
                            {"kind": "translate", "contact": m, "direction": e.n_in, "amount": max(L, 0.01), "curve": curve, "gap": gap, "centre": c,
                             "why": "carry", "to_waypoint": round(d_w, 3)})
                else:  # straight at the waypoint, the fork square to the side
                    plan = (abs(PL.wrap(a_t - a_now)) + pen + (0.0 if inside else 2.0),
                            {"kind": "translate", "contact": m, "direction": e.n_in, "amount": max(min(d_w, max_push), 0.01), "travel": to_w / max(d_w, 1e-6), "gap": gap,
                             "centre": c, "why": "carry", "to_waypoint": round(d_w, 3)})
        if (plan[1]["why"], plan[1]["kind"]) in avoid:
            continue
        if best is None or plan[0] < best[0]:
            best = plan
    return None if best is None else best[1]


# ---------------------------------------------------------------------------- a caged push: turn and carry in one stroke
# The official human demos of push_T push with the fingers around the T: the hand stays on it, turns it and carries it in one long
# contact (one hand per side of the table; 3-4 contacts per episode). The strokes above lift and look after every turn and every
# straight push (about 50 control steps each, 7-10 per episode). A caged stroke does a turn, a carry and a second turn in one contact.
def cage_site(shape: PL.Raster, gaps=(0.024, 0.026, 0.028, 0.030, 0.032, 0.034), side=0.004, min_neck=0.006, res=0.001, span=0.16):
    """Where the OPEN fingers can stand astride a narrow part of the shape (a neck) with material right ahead of both fingers
    (shoulders): there the shape is caged on three sides without being gripped (the fingers stay wider than the neck). Moving the
    hand towards the shoulders pushes the shape along, squared against both fingers; turning the hand turns it, the neck between the
    fingers. Only the observed outline is used.
    -> dict(p: TCP position (2,), u: closing axis, v: push direction (towards the shoulders), gap: fingertip opening, neck: the
    neck's width, lag: how far a turn of the hand leaves the shape behind (rad)) or None."""
    P = shape.points()
    if len(P) < 50:
        return None
    c = P.mean(0)
    n = int(round(span / res))
    h = n // 2
    hf = int(round((FACE + 0.002) / res))  # half a finger across the closing axis (+ margin), cells
    fw = int(round((FINGER_W + 0.002) / res))  # a finger along the closing axis (+ margin)
    sd, st = int(round(side / res)), int(round(0.005 / res))
    cs = np.arange(h - 60, h + 61, 1)
    S0, T0 = np.meshgrid(cs, cs, indexing="ij")
    best = None
    for psi in np.radians(np.arange(0.0, 180.0, 5.0)):
        u = np.array([math.cos(psi), math.sin(psi)])
        for sgn in (1.0, -1.0):
            v = sgn * np.array([-u[1], u[0]])
            si = np.round((P - c) @ u / res).astype(int) + h
            ti = np.round((P - c) @ v / res).astype(int) + h
            ok = (si >= 0) & (si < n) & (ti >= 0) & (ti < n)
            img = np.zeros((n, n), np.int64)
            img[si[ok], ti[ok]] = 1
            C = np.zeros((n + 1, n + 1), np.int64)
            C[1:, 1:] = img.cumsum(0).cumsum(1)

            def box(s_lo, s_hi, t_lo, t_hi):  # material in [s_lo, s_hi) x [t_lo, t_hi) around every candidate TCP
                a, b = np.clip(S0 + s_lo, 0, n), np.clip(S0 + s_hi, 0, n)
                d, e = np.clip(T0 + t_lo, 0, n), np.clip(T0 + t_hi, 0, n)
                return C[b, e] - C[a, e] - C[b, d] + C[a, d]

            for gi, g in enumerate(gaps):
                gh = int(round(0.5 * g / res))
                free = (box(gh - sd, gh + fw, -hf, hf) == 0) & (box(-gh - fw, -gh + sd, -hf, hf) == 0)
                neck_l, neck_r = box(-gh + sd, 0, -hf, hf), box(0, gh - sd, -hf, hf)
                neck = neck_l + neck_r
                sh_r, sh_l = box(gh, gh + fw, hf, hf + st), box(-gh - fw, -gh, hf, hf + st)
                good = free & (neck >= 0.9 * 2 * hf * (min_neck / res)) & (sh_r >= 0.4 * fw * st) & (sh_l >= 0.4 * fw * st)
                if not good.any():
                    continue
                score = (sh_r + sh_l) - 2.0 * np.abs(sh_r - sh_l) - 3.0 * np.abs(neck_l - neck_r) / (2 * hf) - 4.0 * gi
                score = np.where(good, score, -1e9)
                k = int(np.argmax(score))
                i, j = np.unravel_index(k, score.shape)
                if best is None or score[i, j] > best[0]:
                    width = float(neck[i, j]) / (2 * hf) * res
                    best = (float(score[i, j]), c + u * (S0[i, j] - h) * res + v * (T0[i, j] - h) * res, u, v, g, width)
                break  # the narrowest gap that fits at this heading
    if best is None:
        return None
    _, p, u, v, g, width = best
    lag, L = 0.0, 2.0 * FACE  # the neck (width) can yaw inside the channel between the fingers (g wide, L long) by `lag`
    for th in np.radians(np.arange(0.0, 45.0, 0.5)):
        if width / math.cos(th) + L * math.tan(th) > g:
            break
        lag = float(th)
    return {"p": p, "u": u, "v": v, "gap": float(g), "neck": width, "lag": lag}


def plan_cage(arms, q_now, site, centre, turn1, carry, turn2, arms_order=(0, 1), hover=0.05, step=0.012, step_deg=5.0, lim=0.11,
              slow_len=0.015, slow_step=0.004, dwell=3, carry2=0.0):
    """One stroke with the shape caged (cage_site): the open fingers come down astride the neck; the hand turns about `centre` by
    turn1 (rad), moves `carry` metres along its (turned) push direction, turns by turn2 about the centre's new place, moves carry2
    metres along its push direction again, and rises.
    The shape squares itself against both fingers while it is carried, so after a carry it has the hand's heading and stands where
    the fingers stopped; a turn leaves it up to site['lag'] behind the hand (held-out push_T, 12 strokes: 4-10 deg more than that).
    So a pose is reached exactly by ending with a short carry (carry2) along the final heading. Both arms and both hand sides are
    tried. -> Stroke or None."""
    p, u, v = (np.asarray(site[k], dtype=np.float64) for k in ("p", "u", "v"))
    c0 = np.asarray(centre, dtype=np.float64)
    z = TZ + TIP_CLEAR + calib.TIP
    grip = calib.open_cmd(0.5 * site["gap"])

    def rot(a):
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    best = None
    for arm in arms_order:
        for flip in (False, True):
            A0 = math.atan2(u[1], u[0]) + (math.pi if flip else 0.0)
            pts = [(p, A0)]
            n1 = int(math.ceil(abs(math.degrees(turn1)) / step_deg))
            for k in range(1, n1 + 1):
                a = turn1 * k / n1
                pts.append((c0 + rot(a) @ (p - c0), A0 + a))
            rel, v1 = rot(turn1) @ (p - c0), rot(turn1) @ v
            sdist = 0.0
            while sdist < carry - 1e-6:  # the last stretch slowly: the shape stops where the fingers stop
                sdist = min(carry, sdist + (slow_step if carry - sdist <= slow_len else step))
                pts.append((c0 + v1 * sdist + rel, A0 + turn1))
            c1 = c0 + v1 * carry
            n2 = int(math.ceil(abs(math.degrees(turn2)) / step_deg))
            for k in range(1, n2 + 1):
                a = turn2 * k / n2
                pts.append((c1 + rot(a) @ rel, A0 + turn1 + a))
            rel2, v2 = rot(turn2) @ rel, rot(turn2) @ v1
            sdist = 0.0
            while sdist < carry2 - 1e-6:
                sdist = min(carry2, sdist + (slow_step if carry2 - sdist <= slow_len else step))
                pts.append((c1 + v2 * sdist + rel2, A0 + turn1 + turn2))
            poses = [(np.array([q[0], q[1], z]), hand_rot(a, 0.0)) for q, a in pts]
            p_above = np.array([p[0], p[1], z + hover])
            qa, ok = arms.solve(arm, torch.tensor(p_above, dtype=torch.float32), hand_rot(A0, 0.0), q_now[arm], seeds=24, iters=50)
            if not ok:
                continue
            qd = _follow(arms, arm, qa, [(p_above + (poses[0][0] - p_above) * k / 3, poses[0][1]) for k in range(1, 4)])
            if qd is None:
                continue
            qp = _follow(arms, arm, qd[-1], poses[1:]) if len(poses) > 1 else []
            if qp is None:
                continue
            qp = list(qp) + [qp[-1] if qp else qd[-1]] * dwell
            p_end = poses[-1][0]
            qu = _follow(arms, arm, qp[-1], [(p_end + np.array([0.0, 0.0, hover]) * k / 2, poses[-1][1]) for k in range(1, 3)])
            if qu is None:
                continue
            move = float((qa - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max())
            cost = move + (0.3 if flip else 0.0)
            if best is None or cost < best[0]:
                traj = densify(qa, qd, lim)
                n_down = len(traj)
                push = densify(qd[-1], qp, lim)
                rise = densify(qp[-1], qu, lim)
                best = (cost, Stroke("cage", arm, qa, traj + push + rise, n_down, len(push), grip, p, v, float(carry), A0 + turn1 + turn2, not flip,
                                     {"flip": flip, "steps": n_down + len(push) + len(rise), "turn1": round(math.degrees(turn1), 1),
                                      "turn2": round(math.degrees(turn2), 1)}))
        if best is not None:
            break
    return None if best is None else best[1]


# ---------------------------------------------------------------------------- a tilted fingertip pusher (from acct2-align_blocks)
# Merged 2026-11-10 after held-out validation (align_blocks s101 20/20, s104 52/52; both hands tilted 30 deg). A hand pointing straight
# down reaches only to about y = 0 at pushing height; tilted 30 deg forwards it reaches y = +0.1.
def push_rot(n, u, phi=0.0, flip=False):
    """Hand rotation for pushing along the horizontal unit vector n with the fingertips: approach (link6 x) straight down tilted by phi
    towards n, closing axis (link6 y) along u (or -u) so that the open fingertips sit side by side along the pushed edge."""
    n3 = np.array([n[0], n[1], 0.0])
    u3 = np.array([u[0], u[1], 0.0]) * (-1.0 if flip else 1.0)
    x6 = np.array([0.0, 0.0, -math.cos(phi)]) + math.sin(phi) * n3
    z6 = np.cross(x6, u3)
    return torch.tensor(np.stack((x6, u3, z6), 1), dtype=torch.float32)


def finger_profile(phi, face=FACE, tip=calib.TIP, pad=calib.PAD_H, k=12):
    """The fingers' side profile in the vertical plane of the push (robot model: fingertip TIP below the TCP along the approach, pushing
    faces FACE either side of the TCP across the closing axis, contact zone PAD_H): sample points (along n, up) relative to the TCP."""
    a = np.array([math.sin(phi), -math.cos(phi)])  # approach in (n, z)
    w = np.array([math.cos(phi), math.sin(phi)])  # across the closing axis, towards n
    pts = []
    for s in np.linspace(tip - pad, tip, k):
        for t in np.linspace(-face, face, k):
            pts.append(a * s + w * t)
    return np.array(pts)


def contact_geometry(phi, tip_z, touch_h):
    """For a hand tilted phi with its lowest finger point tip_z above the table: (TCP height above the table, how far the TCP is behind
    the pushed edge when it touches, how far ahead of the TCP the fingers reach at any height). The pushed tool's back face is assumed to
    be touched within touch_h above the table at its bottom edge; a lower touch_h means a later touch, i.e. the tool is pushed a bit
    further than planned (never less): the safe side. The hands come down behind the tool by the fingers' full reach (any profile)."""
    P = finger_profile(phi)
    z_tcp = tip_z - float(P[:, 1].min())
    h = z_tcp + P[:, 1]
    C = float(P[h <= touch_h, 0].max()) if (h <= touch_h).any() else float(P[:, 0].max())
    return z_tcp, C, float(P[:, 0].max())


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
