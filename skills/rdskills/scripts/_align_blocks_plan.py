"""Planning a two-hand sweep with a straight-edged tool lying on the table (helper of scripts/align_blocks.py).

Why a straight edge aligns square blocks: pushed by a straight edge, a square part turns until one of its faces lies flush on the edge;
after the sweep every block's centre is half a block in front of the edge (collinear) and every block has an axis along the edge (aligned).
How far a block must be pushed after the edge first touches it depends on how close it is to corner-on: psi = 45 deg - |angle between a
face and the edge| (0 = corner-on). So the tool is first turned (a little) to the direction that keeps every block far from corner-on
(choose_yaw), then pushed straight along its normal until every block has been pushed far enough past first touch (push_needed).

The hands do not grasp the tool: each pushes its back face with the open fingertips (closing axis along the tool, hand tilted forward
for reach), so only the tool's front face touches the blocks; both hands move in lock step (every phase's two joint paths have the same
number of samples, densified together). Only the tool's observed bottom edges and the blocks' observed boxes are used.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib
from .. import push as PU
from ._align_blocks_see import frame_of, wrap_quarter

TZ = calib.TABLE_Z


# ------------------------------------------------------------------------------------------------------------- flush-push geometry
def corner_margin(yaw_rel):
    """psi (rad): how far a square at yaw_rel to a pushing edge is from corner-on (0 = corner-on, pi/4 = flush)."""
    return math.pi / 4 - abs(wrap_quarter(yaw_rel))


def half_extent(side, yaw_rel):
    """Half extent of a square of this side along a direction at yaw_rel to one of its faces' normals."""
    a = wrap_quarter(yaw_rel)
    return 0.5 * side * (abs(math.cos(a)) + abs(math.sin(a)))


def push_needed(psi, rate, margin, cap):
    """Push (m) a square needs after first touch to lie flush on a straight edge, from psi (rad). The touching corner's sideways offset
    from the centre grows like d psi / ds = rate sin(psi) (pushing a corner off-centre turns the part towards flush, faster the further it
    is from corner-on), so s = (ln tan(pi/8) - ln tan(psi/2)) / rate, plus a margin. `rate` (per metre) is a calibration of this
    push contact, measured on held-out development runs like any controller gain (tasks_dev/align_blocks/STATUS.md)."""
    psi = min(max(psi, math.radians(0.5)), math.pi / 4)
    return min(cap, (math.log(math.tan(math.pi / 8)) - math.log(math.tan(psi / 2))) / rate + margin)


def edge_gap(points, th):
    """Smallest distance between parts' centres along an edge at heading th."""
    us = sorted(p[0] * math.cos(th) + p[1] * math.sin(th) for p in points)
    return min([b - a for a, b in zip(us, us[1:])] or [1.0])


def choose_yaw(edge_yaw, part_yaws, lo, hi, points=None, min_gap=0.0, enough=math.radians(25), cost_per_rad=0.1, step=math.radians(0.5),
               psi_ok=math.radians(15)):
    """Edge heading in [lo, hi] that keeps every square part far from corner-on (largest smallest psi, capped at `enough`), preferring
    small turns; directions that keep the parts at least min_gap apart along the edge are preferred only among those where every part
    is at least psi_ok from corner-on (spacing never at the price of a part near corner-on)."""
    cands = [edge_yaw + k * step for k in range(int(math.floor((lo - edge_yaw) / step)), int(math.ceil((hi - edge_yaw) / step)) + 1)]
    cands = [th for th in cands if lo - 1e-9 <= th <= hi + 1e-9]
    if not cands:
        return min(max(edge_yaw, lo), hi)
    if points is not None and min_gap > 0:
        apart = [th for th in cands if edge_gap(points, th) >= min_gap and min([corner_margin(a - th) for a in part_yaws] or [enough]) >= psi_ok]
        if apart:
            cands = apart
    best = (-9.0, cands[0])
    for th in cands:
        psi = min([corner_margin(a - th) for a in part_yaws] or [enough])
        score = min(psi, enough) - cost_per_rad * abs(th - edge_yaw)
        if score > best[0] + 1e-9:
            best = (score, th)
    return best[1]


# ------------------------------------------------------------------------------------------------------------- the pushing hand
def push_rot(n, u, phi=0.0, flip=False):
    """Hand rotation for pushing along the horizontal unit vector n with the fingertips: approach (link6 x) straight down tilted by phi
    towards n, closing axis (link6 y) along u (or -u) so that the open fingertips sit side by side along the pushed edge."""
    n3 = np.array([n[0], n[1], 0.0])
    u3 = np.array([u[0], u[1], 0.0]) * (-1.0 if flip else 1.0)
    x6 = np.array([0.0, 0.0, -math.cos(phi)]) + math.sin(phi) * n3
    z6 = np.cross(x6, u3)
    return torch.tensor(np.stack((x6, u3, z6), 1), dtype=torch.float32)


def finger_profile(phi, face=PU.FACE, tip=calib.TIP, pad=calib.PAD_H, k=12):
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


# ------------------------------------------------------------------------------------------------------------- lock-step paths
def follow_poses(arms, arm, q0, poses, iters=30):
    q, out, ok = torch.as_tensor(q0, dtype=torch.float32), [], True
    for p, R in poses:
        qn, good = arms.follow(arm, torch.as_tensor(p, dtype=torch.float32), R, q, iters=iters)
        ok &= good and float((qn - q).abs().max()) < 0.35
        out.append(qn)
        q = qn
    return out, ok


def lockstep(q0s, trajs, jmax):
    """Two arms' joint paths (same number of samples) densified together: each segment gets as many steps as the arm that needs most."""
    out = ([], [])
    prev = [torch.as_tensor(q0s[0], dtype=torch.float32), torch.as_tensor(q0s[1], dtype=torch.float32)]
    for qa, qb in zip(*trajs):
        n = max(1, int(math.ceil(max(float((qa - prev[0]).abs().max()), float((qb - prev[1]).abs().max())) / jmax)))
        for k in range(1, n + 1):
            out[0].append(prev[0] + (qa - prev[0]) * (k / n))
            out[1].append(prev[1] + (qb - prev[1]) * (k / n))
        prev = [qa, qb]
    return out


def stops(length, v, v_end=None, end_len=0.0):
    s, out = 0.0, []
    v_end = v_end or v
    while s < length - 1e-9:
        s += v_end if length - s <= end_len else v
        out.append(min(s, length))
    return out or [length]


class Sweep:
    """The plan of one sweep: the tool's back-edge reference point and heading before / after the turn / after the push, and both arms'
    joint paths per phase. Built on the CPU pool (a few hundred IK follows)."""

    PHI = math.radians(30.0)  # forward tilt of the pushing hands: straight down reaches only y ~ 0 at the push height
    GAP = 0.06  # fingertip gap (side by side along the tool)
    TIP_Z = 0.003  # lowest finger point above the table while pushing
    TOUCH_H = 0.006  # the tool's back face is touched within this height (see contact_geometry)
    Z_PRE = 0.07  # TCP above the table at the push start (fingertips ~2 cm over a low tool)
    Z_UP = 0.08
    U_HAND = 0.12  # pushers at +-this along the tool from the reference point
    CLEAR = 0.018  # gap behind the tool's back edge at the push start
    DOWN_CLEAR = 0.008  # the fingers' foremost point (any height) this far behind the back edge while coming down
    TURN_GAP = 0.005  # the turned tool stops this far behind the nearest block
    MAX_TURN = math.radians(15.0)
    MAX_YAW = math.radians(22.0)  # |tool heading| after the turn (reach)
    PUSH_MIN = 0.03
    RATE = 25.0
    MARGIN = 0.012
    CAP = 0.11
    BACK = 0.008
    V_DOWN, V_TURN, V_PUSH, V_PUSH_END, PUSH_END_LEN, V_UP = 0.010, 0.006, 0.007, 0.003, 0.02, 0.02
    JMAX = 0.04

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k.upper(), v)

    # geometry ---------------------------------------------------------------------------------------------------------
    def touches(self, b, yaw, blocks, width):
        """Along the normal of a tool with heading yaw whose back edge passes through b: per block, how far the tool must move until its
        front edge touches the block."""
        u, n = frame_of(yaw)
        if n[1] < 0:
            n = -n
        return [float((blk.c - b) @ n) - half_extent(blk.side, blk.yaw - yaw) - width for blk in blocks]

    def plan(self, edge, blocks, turn=True, push_min=None):
        """Headings and reference points: dict(yaw0, yaw1, b0, b1, b2, need, ...)."""
        yaw0 = edge.yaw
        b0 = edge.centre
        cyaws = [b.yaw for b in blocks]
        pts = [tuple(b.c) for b in blocks]
        side = float(np.median([b.side for b in blocks])) if blocks else 0.035
        lo, hi = max(yaw0 - self.MAX_TURN, -self.MAX_YAW), min(yaw0 + self.MAX_TURN, self.MAX_YAW)
        yaw1 = choose_yaw(yaw0, cyaws, lo, hi, pts, 1.2 * side) if turn and self.MAX_TURN > 0 and lo <= hi else yaw0
        u0, n0 = frame_of(yaw0)
        u1, n1 = frame_of(yaw1)
        near = min(self.touches(b0, yaw1, blocks, edge.width) or [0.10])
        w_fwd = 0.0
        for s in (-1.0, 1.0):
            w_fwd = max(w_fwd, -float((s * self.U_HAND * (u1 - u0)) @ n1))
        w1 = max(min(near - self.TURN_GAP, w_fwd + 0.02), w_fwd) if abs(yaw1 - yaw0) > 1e-6 else 0.0
        b1 = b0 + w1 * n1
        pm = self.PUSH_MIN if push_min is None else push_min
        need = [max(pm, push_needed(corner_margin(b.yaw - yaw1), self.RATE, self.MARGIN, self.CAP)) for b in blocks]
        tch = self.touches(b1, yaw1, blocks, edge.width)
        v_end = max([t + k for t, k in zip(tch, need)] or [0.10])
        v_end = max(v_end, 0.02)
        b2 = b1 + v_end * n1
        return {"yaw0": yaw0, "yaw1": yaw1, "b0": b0, "b1": b1, "b2": b2, "w1": w1, "v_end": v_end, "near": near, "need": need, "touch": tch,
                "psi0": [math.degrees(corner_margin(a - yaw0)) for a in cyaws], "psi1": [math.degrees(corner_margin(a - yaw1)) for a in cyaws],
                "gap": edge_gap(pts, yaw1)}

    def hand_pose(self, arm, b, yaw, back, z, flip):
        u, n = frame_of(yaw)
        s = -1.0 if arm == 0 else 1.0
        p = b + s * self.U_HAND * u - back * n
        return np.array([p[0], p[1], TZ + z]), push_rot(n, u, self.PHI, flip)

    # motions ----------------------------------------------------------------------------------------------------------
    def build(self, arms, q_now, edge, blocks, turn=True, push_min=None, v_end_max=None):
        """-> dict(plan..., q_pre: [q0, q1], phases: [(name, traj_left, traj_right)], ok, flips) or None if no IK at the start."""
        P = self.plan(edge, blocks, turn, push_min)
        if v_end_max is not None and P["v_end"] > v_end_max:
            P["v_end"] = v_end_max
            P["b2"] = P["b1"] + v_end_max * frame_of(P["yaw1"])[1]
        z_push, C, C_any = contact_geometry(self.PHI, self.TIP_Z, self.TOUCH_H)
        D = max(C + self.CLEAR, C_any + self.DOWN_CLEAR)  # behind the tool's back edge while coming down
        P["z_push"], P["C"], P["D"] = z_push, C, D
        b0, b1, b2, yaw0, yaw1 = P["b0"], P["b1"], P["b2"], P["yaw0"], P["yaw1"]
        flips, qpre = {}, {}
        for arm in (0, 1):
            best = None
            for flip in (False, True):
                p, R = self.hand_pose(arm, b0, yaw0, D, self.Z_PRE, flip)
                q, ok = arms.solve(arm, torch.tensor(p, dtype=torch.float32), R, q_now[arm], seeds=32, iters=60)
                cost = float((q - torch.as_tensor(q_now[arm], dtype=torch.float32)).abs().max()) + (0 if ok else 100.0)
                if best is None or cost < best[0]:
                    best = (cost, flip, q, ok)
            flips[arm], qpre[arm] = best[1], best[2]
            if not best[3]:
                P["ok"] = False
                P["fail"] = f"no IK above the push start (arm {arm})"
                return P
        phases, oks = [], {}
        cur = [qpre[0], qpre[1]]

        def phase(name, pose_fn, length, v, v_end=None, end_len=0.0):
            fr = [s / max(length, 1e-9) for s in stops(length, v, v_end, end_len)]
            trajs, ok = [], True
            for arm in (0, 1):
                tr, good = follow_poses(arms, arm, cur[arm], [pose_fn(arm, f) for f in fr])
                trajs.append(tr)
                ok &= good
            lt = lockstep(cur, trajs, self.JMAX)
            phases.append((name, lt[0], lt[1]))
            oks[name] = ok
            cur[0], cur[1] = lt[0][-1], lt[1][-1]

        Zp = z_push
        phase("descend", lambda a, f: self.hand_pose(a, b0, yaw0, D, self.Z_PRE + (Zp - self.Z_PRE) * f, flips[a]), self.Z_PRE - Zp,
              self.V_DOWN, 0.005, 0.01)
        if abs(yaw1 - yaw0) > 1e-6 or float(np.linalg.norm(b1 - b0)) > 1e-4:
            span = max(float(np.linalg.norm(self.hand_pose(a, b1, yaw1, C, Zp, flips[a])[0] - self.hand_pose(a, b0, yaw0, D, Zp, flips[a])[0])) for a in (0, 1))
            phase("turn", lambda a, f: self.hand_pose(a, b0 + (b1 - b0) * f, yaw0 + (yaw1 - yaw0) * f, C + (D - C) * (1.0 - f), Zp, flips[a]), span, self.V_TURN)
            gap_closed = True
        else:
            gap_closed = False
        L = float(np.linalg.norm(b2 - b1))
        if gap_closed:
            phase("push", lambda a, f: self.hand_pose(a, b1 + (b2 - b1) * f, yaw1, C, Zp, flips[a]), L, self.V_PUSH, self.V_PUSH_END, self.PUSH_END_LEN)
        else:  # no turn: the gap behind the tool closes at the start of the push
            n1 = frame_of(yaw1)[1]
            Lc = L + (D - C)
            phase("push", lambda a, f: self.hand_pose(a, b1 + (Lc * f - (D - C)) * n1, yaw1, C, Zp, flips[a]), Lc, self.V_PUSH, self.V_PUSH_END, self.PUSH_END_LEN)
        phase("retreat", lambda a, f: self.hand_pose(a, b2, yaw1, C + self.BACK * min(1.0, 3 * f), Zp + (self.Z_UP - Zp) * max(0.0, (f - 0.33) / 0.67), flips[a]),
              (self.Z_UP - Zp) * 1.5, self.V_UP)
        P.update(q_pre=[qpre[0], qpre[1]], phases=phases, ok=all(oks.values()), oks=oks, flips=flips,
                 n={name: len(t0) for name, t0, _ in phases})
        return P


# ------------------------------------------------------------------------------------------------------------- unstack
def plan_unstack(edge, blocks, yaw1, gap_lim, move_to, min_gap, reach_u=0.20):
    """Two blocks close along the tool AND one in front of the other at the chosen heading end up one behind the other when swept:
    first push one of them sideways (along the tool) to `move_to` from its partner, the rear one (nearer the tool) preferred, on a free
    place of the row that no other block blocks. -> dict(i, contact, direction, amount, new_c) or None."""
    u1, n1 = frame_of(yaw1)
    b0 = edge.centre
    loc = [(i, float((b.c - b0) @ u1), float((b.c - b0) @ n1)) for i, b in enumerate(blocks)]
    order = sorted(loc, key=lambda t: t[1])
    pairs = [(a, b) for a, b in zip(order, order[1:]) if b[1] - a[1] < gap_lim and abs(b[2] - a[2]) > 0.55 * gap_lim]
    if not pairs:
        return None
    a, b = min(pairs, key=lambda p: p[1][1] - p[0][1])
    best = None
    for mover, other in sorted(((a, b), (b, a)), key=lambda p: p[0][2]):
        away = 1.0 if mover[1] >= other[1] else -1.0
        for side in (away, -away):
            ut = other[1] + side * move_to
            d = 1.0 if ut > mover[1] else -1.0
            if abs(ut) > reach_u:
                continue
            rest = [t for t in loc if t[0] != mover[0]]
            if edge_gap([(t[1], 0.0) for t in rest] + [(ut, 0.0)], 0.0) < min_gap:
                continue
            ahead = [t for t in rest if abs(t[2] - mover[2]) < 1.4 * move_to * 0.6 and (t[1] - mover[1]) * d > 0 and (t[1] - ut) * d < 1.3 * gap_lim]
            if ahead:
                continue
            cost = abs(ut - mover[1]) + (0.0 if mover[2] <= other[2] else 0.03)
            if best is None or cost < best[0]:
                best = (cost, mover, ut, d)
    if best is None:
        return {"none": True, "pair": (a[0], b[0])}
    _, mover, ut, d = best
    i = mover[0]
    blk = blocks[i]
    dvec = d * u1
    h = half_extent(blk.side, blk.yaw - yaw1)
    contact = blk.c - dvec * h  # the middle of the face (or corner) the fingers push
    amount = abs(ut - mover[1])
    new_c = b0 + ut * u1 + mover[2] * n1
    return {"i": i, "contact": contact, "direction": dvec, "amount": amount, "new_c": new_c, "u0": mover[1], "ut": ut, "v": mover[2]}
