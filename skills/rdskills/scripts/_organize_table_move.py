"""Moves for the tidy-up script (organize_table.py): where to put a thing on a target, the reach check for that place, letting go and
backing off, the top surface of a raised target, and the push of a thing into a flat target's outline. Robot model, calibration and
perceived shapes only."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from .. import calib, planar as PL, push as PU
from ..motion import Grip, Line

TZ = calib.TABLE_Z


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------------------------------------------- what to put where


def forward_turn(est, max_h=0.07, min_aspect=1.25):
    """The turn about the vertical (at most a quarter turn either way) that lays a low, elongated thing with its long side along the
    table's forward axis, pointing away from the robot: how the official human demonstration puts the mouse on its pad. None for
    tall or round things (they are not turned: a turn in the fingers is a risk and buys nothing).
    (V2R squared the thing to the nearest table axis and did not turn outlines under 1.6 : 1, whose rectangle angle the estimate
    marks as weak. Mice are 1.4-1.8 : 1 and their long side was still measured within 5 deg - held-out, 80 wrist looks - so most were
    put down as askew as they lay, and one lying 40 deg off was squared to the wrong axis.)"""
    if est.height > max_h or est.aspect < min_aspect:
        return None
    d = 0.5 * math.pi - float(est.yaw)
    return (d + 0.5 * math.pi) % math.pi - 0.5 * math.pi


def base_ref(est, band=0.025, cam_xy=None):
    """The thing's foot: the centre of the lowest `band` of its perceived shape (what it stands on; for a figure with arms out this is
    not the centre of its outline). A visual hull from cameras on one side is good on that side and too long away from them, so the
    centre is taken as the near edge plus half the width across the view (a figure's display base is round: common sense about the
    category), not the middle of the slice. cam_xy: where the cameras look from (default: the robot's side, -y). Falls back to the
    outline's centre."""
    B = est.slice(-0.01, band)
    if len(B) < 8:
        return np.array(est.centre, dtype=np.float64)
    c0 = np.median(B[:, :2], 0)
    cam = np.array([0.0, -0.45]) if cam_xy is None else np.asarray(cam_xy, dtype=np.float64)
    d = c0 - cam
    d = d / max(1e-9, float(np.linalg.norm(d)))  # viewing direction in the table plane
    s_ = np.array([-d[1], d[0]])
    pd, ps = B[:, :2] @ d, B[:, :2] @ s_
    lo_s, hi_s = np.percentile(ps, 3), np.percentile(ps, 97)
    near = np.percentile(pd, 3)
    r = 0.5 * float(hi_s - lo_s)
    return 0.5 * (lo_s + hi_s) * s_ + (near + r) * d


def footprint_rel(est, ref, dyaw=0.0, z_lo=0.0, z_hi=1.0):
    """The thing's columns (xy) relative to `ref`, turned by dyaw: its outline wherever it is put down."""
    P = est.slice(z_lo, z_hi)
    if len(P) < 8:
        P = est.points
    xy = P[:, :2] - np.asarray(ref, dtype=np.float64)
    return xy @ rz(dyaw)[:2, :2].T


def clear_spot(obj_xy, spot, obst_xy, max_shift=0.02, margin=0.008, step=0.004):
    """A spot near `spot` where the thing's outline (obj_xy, relative) keeps `margin` from the obstacle points (xy): the nearest such
    shift within max_shift; else the shift that keeps the most room. -> (spot, info)."""
    spot = np.asarray(spot, dtype=np.float64)
    if obst_xy is None or len(obst_xy) == 0 or len(obj_xy) == 0:
        return spot, {"shift_mm": 0.0}
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(obst_xy)[:, :2])
    O = obj_xy[:: max(1, len(obj_xy) // 400)]
    best = None
    n = int(max_shift / step)
    offs = sorted(((i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1) if math.hypot(i, j) * step <= max_shift + 1e-9),
                  key=lambda o: math.hypot(*o))
    for dx, dy in offs:
        d, _ = tree.query(O + spot + np.array([dx, dy]))
        room = float(d.min())
        if room >= margin:
            return spot + np.array([dx, dy]), {"shift_mm": round(1000 * math.hypot(dx, dy), 1), "room_mm": round(1000 * room, 1)}
        if best is None or room > best[0]:
            best = (room, dx, dy)
    room, dx, dy = best
    return spot + np.array([dx, dy]), {"shift_mm": round(1000 * math.hypot(dx, dy), 1), "room_mm": round(1000 * room, 1), "blocked": True}


def top_face(cam, mask, depth, top_h=None, band=0.05, front_y=None):
    """The top surface of a raised thing (a cabinet) from the head image: the mask's pixels whose monocular 3D height (depth map
    rescaled to the calibrated table) is near the thing's top, projected exactly onto the plane of the top. (A head mask projected
    as a whole would also carry the front face forward by its height x cot(elevation), 13 cm for a 23 cm cabinet; a hull from the
    robot-side cameras keeps that wedge too.) -> (points (N, 2) on the top, top height above the table) or (None, None)."""
    if depth is None:
        return None, None
    vs, us = np.nonzero(mask)
    if len(us) < 50:
        return None, None
    P = cam.backproject(np.asarray(depth)[vs, us], us + 0.5, vs + 0.5)
    h = P[:, 2] - TZ
    ok = np.isfinite(h)
    if ok.sum() < 50:
        return None, None
    top = float(np.percentile(h[ok], 92))
    sel = ok & (h > top - band)  # the pixels whose monocular height is near the top (the monocular scale may be off: only the order is used)
    if sel.sum() < 30:
        return None, None
    z = top if top_h is None else float(top_h)  # projected onto the measured top (a wrist look) when there is one
    Q = cam.to_plane(us[sel] + 0.5, vs[sel] + 0.5, TZ + z)
    Q = Q[np.isfinite(Q).all(1)][:, :2]
    if front_y is not None:  # the band also takes the top of the front face, which projects in front of the top: cut at the front line
        Q = Q[Q[:, 1] >= front_y]
    return Q, z


def spots_on_top(top_xy, obj_half, margin=0.05, near=None, step=0.03):
    """Where to put a thing on a raised top surface (points from top_face): candidate spots, best first. The surface's extent (2-98 %
    of its points): across, the side nearest `near` (the arm's shoulder: easiest to reach) inset by the thing's half size + margin;
    in depth, the middle (the far edge is sure, the near edge is not: the head image also sees the top of the front face, which
    pushes it 5-10 cm towards the robot, so the middle sits a few cm in front of the true middle). Then the same stepped `step`
    towards the robot, away from it, and further in. (V2R: an eroded-region rule put the spot on the front edge when the measured
    surface came out patchy, and clocks fell off the front.) -> ([spot xy], info)."""
    if top_xy is None or len(top_xy) < 30:
        return [], {"why": "no top"}
    lo = np.percentile(top_xy, 2, axis=0)
    hi = np.percentile(top_xy, 98, axis=0)
    info = {"top_lo": np.round(lo, 3).tolist(), "top_hi": np.round(hi, 3).tolist()}
    inset = obj_half + margin
    if hi[0] - lo[0] < 2 * inset or hi[1] - lo[1] < 2 * inset:
        info["tight"] = True
        return [0.5 * (lo + hi)], info
    near_x = 0.5 * (lo[0] + hi[0]) if near is None else float(near[0])
    sx = 1.0 if abs(near_x - hi[0]) < abs(near_x - lo[0]) else -1.0  # which side faces the arm
    x0 = hi[0] - inset if sx > 0 else lo[0] + inset
    y0 = 0.5 * (lo[1] + hi[1])
    out = [np.array([x0, y0]), np.array([x0, y0 - step]), np.array([x0, y0 + step]), np.array([x0 - sx * step, y0])]
    info["side"] = "right" if sx > 0 else "left"
    return out, info


def low_grasps(est, frac=0.5, side_bonus=0.04, zt_max=None, across=None):
    """Grasp candidates for a tall, heavy thing (a standing figure): the search's own candidates, plus each top grasp moved down so
    that the fingertips sit at `frac` of the height (where the finger columns are clear and the material between them fits the
    opening), ranked first; side grasps (a level hand at mid-height) cost less than usual. Held high, a top-heavy thing turns in the
    fingers; the head of a figure is small.
    across: the heading of the thing's long side when it is to be put down by its heading: the closing directions are then searched
    from that heading (not from the world x axis) and top grasps that do not close square across the long side cost more (flat
    finger pads turn a thing they close on askew: held-out V2R, mice closed on 15-22 deg askew)."""
    from dataclasses import replace

    from .. import grasp as G
    from ..grasp_search import CLEAR, FINGER_HALF, FINGER_LEN, OPEN_GAP, TIP

    cands = G.candidates(est, n=12, axis_yaw=across)
    if across is not None:
        for g in cands:
            if not g.side:
                off = abs(math.remainder(g.ang - (across + 0.5 * math.pi), math.pi))
                g.cost += 0.3 * max(0.0, off - math.radians(4.0))
    lim = frac * float(est.height) if zt_max is None else min(frac * float(est.height), zt_max)
    P = est.points
    out = []
    for g in cands:
        if g.side:
            out.append(replace(g, cost=g.cost - side_bonus))
            continue
        if g.zt <= lim + 0.004 or lim < (0.02 if zt_max is None else 0.006):
            continue
        u = np.array([math.cos(g.ang), math.sin(g.ang)])
        w = np.array([-u[1], u[0]])
        d = P[:, :2] - g.pos[:2]
        pu, pw, h = d @ u, d @ w, P[:, 2] - est.table_z
        col = (np.abs(pw) < FINGER_HALF) & (h >= lim) & (h <= lim + FINGER_LEN)
        if col.sum() < 10:
            continue
        need = float(np.abs(pu[col]).max()) + CLEAR
        if need > OPEN_GAP / 2:
            continue
        out.append(replace(g, pos=np.array([g.pos[0], g.pos[1], est.table_z + lim + TIP]), zt=lim, half=max(g.half, need), cost=g.cost - 0.03,
                           info=dict(g.info, lowered=round(g.zt - lim, 3))))
    out += [g for g in cands if not g.side]
    out.sort(key=lambda g: g.cost)
    return out


def place_reach(est, ref, spot, carry_bottom, release_bottom, dyaw=0.0, lift=0.05, n_mid=3, via=None):
    """reach(pos, R) for grasp.plan_pick: the hand poses along the whole carry of a thing grasped with the TCP at pos (rotation R), as
    skills.transport runs it: straight up to the carry height, across to over `spot` (turning by dyaw on the way, n_mid poses in
    between), down to the release height. Checking only the two ends let grasps through whose carry line leaves the arm's reach in
    the middle; transport then falls back to a joint move whose path swings the thing about (held-out V1R: 4 of 4 alarm clocks that
    ended on their side on the cabinet had such a fallback)."""
    ref = np.asarray(ref, dtype=np.float64)
    spot = np.asarray(spot, dtype=np.float64)

    def reach(pos, R):
        pos = np.asarray(pos, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64)
        dz = float(pos[2]) - est.table_z
        z_carry = max(float(pos[2]) + lift, carry_bottom + dz)
        off1 = rz(dyaw)[:2, :2] @ (pos[:2] - ref)
        end = np.array([spot[0] + off1[0], spot[1] + off1[1]])
        out = [(np.array([pos[0], pos[1], z_carry]), R)]
        pts = [pos[:2]]
        if via is not None:  # the TCP passes over via + the grasp offset (turned part of the way)
            fv = via_fraction(ref, via, spot)
            offv = rz(fv * dyaw)[:2, :2] @ (pos[:2] - ref)
            pts.append(np.asarray(via, dtype=np.float64) + offv)
        pts.append(end)
        lens = [float(np.linalg.norm(b - a_)) for a_, b in zip(pts[:-1], pts[1:])]
        tot = max(1e-9, sum(lens))
        for k in range(1, n_mid + 2 + (1 if via is not None else 0)):
            d = tot * k / (n_mid + 2 + (1 if via is not None else 0))
            acc = 0.0
            for (a_, b), L in zip(zip(pts[:-1], pts[1:]), lens):
                if d <= acc + L + 1e-9:
                    xy = a_ + (d - acc) / max(L, 1e-9) * (b - a_)
                    break
                acc += L
            out.append((np.array([xy[0], xy[1], z_carry]), rz(d / tot * dyaw) @ R))
        R1 = rz(dyaw) @ R
        out.append((np.array([end[0], end[1], z_carry]), R1))
        out.append((np.array([end[0], end[1], release_bottom + dz]), R1))
        return out

    return reach


def overhang_grasps(est, from_xy, z_lo=0.035, z_frac=0.9, step=0.005, max_n=16, min_overhang=0.003):
    """Level side grasps for a standing figure, the way the official human demonstration holds one: the hand level, coming in from the
    robot's side (headings within 50 deg of the line from `from_xy` - the arm's shoulder - to the thing), the fingers closing on a
    narrow part (legs, waist, neck) right below a part that is wider along the closing axis (hips, chest, head): that part then rests
    on the fingers and the thing cannot slide down out of them. (Held-out V1R: figures held by friction alone on a thin part slipped
    out during the carry in about half of the tries.) Widths come from the perceived hull. -> [Grasp], best first (cost: more
    overhang, lower, nearer the middle of the thing)."""
    from .. import grasp as G
    from ..grasp_search import BEAM_HALF_U, BEAM_HALF_V, CLEAR, FINGER_LEN, OPEN_GAP, TIP, open_half

    P = est.local()
    if len(P) < 30:
        return []
    H = float(est.height)
    cx, cy = est.centre
    base = math.atan2(cy - from_xy[1], cx - from_xy[0])
    pz = P[:, 2]
    rows = []
    for dpsi in range(-70, 71, 10):
        psi = base + math.radians(dpsi)
        a = np.array([math.cos(psi), math.sin(psi)])
        u = np.array([-math.sin(psi), math.cos(psi)])
        pa, pu = P[:, :2] @ a, P[:, :2] @ u
        for zc in np.arange(z_lo, z_frac * H, step):
            band = np.abs(pz - zc) < 0.008
            if band.sum() < 15:
                continue
            amid = float(np.median(pa[band]))
            zone = band & (np.abs(pa - amid) < 0.02)
            if zone.sum() < 8:
                continue
            lo, hi = float(pu[zone].min()), float(pu[zone].max())
            w = hi - lo
            if w < 0.02 or w > OPEN_GAP - 2 * CLEAR:
                continue
            cu = 0.5 * (lo + hi)
            tip = amid + 0.011
            path = (np.abs(pz - zc) < 0.013) & (pa < tip)
            half, clear = open_half(pu[path] - cu, 0.5 * w)
            if half is None:
                continue
            beam = (np.abs(pz - zc) < BEAM_HALF_V) & (pa < tip - FINGER_LEN) & (np.abs(pu - cu) < BEAM_HALF_U)
            if beam.any():
                continue
            up = (pz > zc + 0.012) & (pz < zc + 0.035) & (np.abs(pa - amid) < 0.02)
            if up.sum() < 5:
                continue
            ov = min(float(pu[up].max()) - hi, lo - float(pu[up].min()))
            if ov < min_overhang:
                continue
            # how far above the fingers the wider part starts (the thing drops that far before it rests on them): as little as may be
            gap = 0.035
            for zz in np.arange(zc + 0.01, zc + 0.035, 0.0025):
                lay = (np.abs(pz - zz) < 0.003) & (np.abs(pa - amid) < 0.02)
                if lay.sum() >= 3 and min(float(pu[lay].max()) - hi, lo - float(pu[lay].min())) >= min_overhang:
                    gap = float(zz - zc)
                    break
            cost = (-3.0 * min(ov, 0.02) + 2.0 * gap + 0.2 * (zc - z_lo) + 0.3 * abs(math.radians(dpsi)) + 1.0 * abs(cu)
                    + 3.0 * max(0.0, CLEAR - clear))
            c = (tip - TIP) * a + cu * u
            rows.append((cost, c, psi, zc, half, w, ov, gap))
    rows.sort(key=lambda r: r[0])
    out = []
    for cost, c, psi, zc, half, w, ov, gp in rows:
        if any(abs(math.remainder(psi - g.ang, 2 * math.pi)) < math.radians(15) and abs(zc - g.zt) < 0.012 for g in out):
            continue
        g = G.Grasp(np.array([cx + c[0], cy + c[1], est.table_z + zc]), float(psi), float(half), float(w), float(cost) - 0.5, float(zc), True, "side")
        g.info["overhang"] = round(ov, 4)
        g.info["gap"] = round(gp, 4)
        out.append(g)
        if len(out) >= max_n:
            break
    return out


def via_fraction(start, via, end):
    a_, b, c = (np.asarray(x, dtype=np.float64) for x in (start, via, end))
    l1, l2 = float(np.linalg.norm(b - a_)), float(np.linalg.norm(c - b))
    return l1 / max(1e-9, l1 + l2)


def choose_via(obj_rel, start, end, obst_xy, margin=0.012, step=0.01, end_free=0.08, front=0.15):
    """The carried thing's way across the table: straight, through one corner (first across then forward, or first forward then
    across), or to `front` m in front of the target and straight in. Each is scored by how much of it brings the thing's outline
    (obj_rel: points relative to its reference) within `margin` of standing things (obst_xy), not counting the last `end_free` m
    (where the target is: that part is the same for every way); the least blocked wins, then the one with most room. (The coarse
    shapes of tall things reach a little in front of them, so near furniture every way looks blocked by a few mm: V2R round 2 then
    took the way with the most room, 'forward first', into the cabinet's corner; 'across first' put 5 of 5 figures down.)
    -> (via xy or None, info)."""
    start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    if obst_xy is None or len(obst_xy) == 0 or len(obj_rel) == 0:
        return None, {"via": "straight", "room_mm": None}
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(obst_xy)[:, :2])
    O = obj_rel[:: max(1, len(obj_rel) // 150)]
    ways = [("straight", None), ("across_first", np.array([end[0], start[1]])), ("forward_first", np.array([start[0], end[1]])),
            ("front_in", np.array([end[0], end[1] - front]))]
    best = None
    for name, via in ways:
        pts = [start] + ([via] if via is not None else []) + [end]
        room, blocked = 1.0, 0.0
        for a_, b in zip(pts[:-1], pts[1:]):
            L = float(np.linalg.norm(b - a_))
            n = max(2, int(L / step) + 1)
            for f in np.linspace(0.0, 1.0, n):
                p = a_ + f * (b - a_)
                if float(np.linalg.norm(end - p)) < end_free:
                    continue
                d, _ = tree.query(O + p)
                r = float(d.min())
                room = min(room, r)
                if r < margin:
                    blocked += L / (n - 1)
        key = (round(blocked, 3), -room)
        if best is None or key < best[0]:
            best = (key, via, name, room, blocked)
    _, via, name, room, blocked = best
    return via, {"via": name, "room_mm": round(1000 * room, 1), "blocked_cm": round(100 * blocked, 1)}


def carry(ctx, held, target_xy, carry_bottom, release_bottom, ref_xy=None, dyaw=0.0, touch_floor=None, via=None, v=0.013, v_down=0.009, lim=0.07,
          close=0.0):
    """skills.transport up to the moment of letting go (it keeps holding), with an optional waypoint `via` (the thing's reference over
    it at the carry height): straight up, across through via (turning by dyaw on the way), down to release_bottom, then slowly down
    until the thing meets what it is put on (touch_floor). Watches the gripper reading for a slip like transport does. -> IK ok."""
    from .. import skills as S
    from ..motion import JointMove

    a, R, arms = held.arm, held.plan.R, ctx.arms
    thin = held.plan.g.cw <= 0.012
    had = float(ctx.grip[a]) >= (S.EMPTY_READ if thin else S.SLIP_READ)

    ref_read = float(ctx.grip[a])

    def slipped():
        r = float(ctx.grip[a])
        if had and r < (S.EMPTY_READ if thin else 0.5 * S.SLIP_READ):
            return "slipped"
        if had and r > ref_read + 0.2:  # the fingers are being pried apart: the thing has caught on something and is pulled out
            return "snagged"
        return None

    Rn = np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)

    def rot(f):
        return torch.tensor(rz(f * dyaw) @ Rn, dtype=torch.float32)

    ref = np.asarray(held.est.centre if ref_xy is None else ref_xy, dtype=np.float64)
    p0, _ = arms.fk(a, ctx.q[a])
    p0 = p0.numpy().astype(np.float64)
    over = S.tcp_for(held, target_xy, carry_bottom, ref_xy, dyaw)
    zc = max(p0[2], over[2])
    up = np.array([p0[0], p0[1], zc])
    over[2] = zc
    legs = [("carry_up", p0, up, R, None)]
    if via is not None:
        fv = via_fraction(ref, via, target_xy)
        pv = S.tcp_for(held, via, carry_bottom, ref_xy, fv * dyaw)
        pv[2] = zc
        legs += [("carry", up, pv, R, rot(fv)), ("carry", pv, over, rot(fv), rot(1.0))]
    else:
        legs.append(("carry", up, over, R, rot(1.0)))
    rel = S.tcp_for(held, target_xy, release_bottom, ref_xy, dyaw)
    legs.append(("lower", over, rel, rot(1.0), None))
    ok = True
    for name, pa, pb, Ra, Rb in legs:
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        m = Line(arms, a, ctx.q[a], pa, pb, Ra, close, v=v_down if name == "lower" else v, R1=Rb, lim=lim, eased=name == "carry", cap=0, what=name)
        if not m.ok:
            qf, okf = arms.solve(a, tuple(pb), Rb if Rb is not None else Ra, ctx.q[a], seeds=24, iters=60)
            ok &= bool(okf)
            m = JointMove(qf, close, v=lim, tol=0.02, cap=120, what=name + "_joint")
        why = yield from ctx.run({a: m}, name, until=slipped)
        if why:
            ctx.note("carry:", why, "during", name, round(float(ctx.grip[a]), 3))
            held.lost = True
            if why == "snagged":  # set it down where it is rather than drag it: straight down onto the table, then let go
                p, _ = arms.fk(a, ctx.q[a])
                p = p.numpy().astype(np.float64)
                drop = max(0.0, float(p[2]) - (held.plan.pos[2] + 0.005))
                if drop > 0.005:
                    yield from S.lower_until_contact(ctx, a, Ra if Rb is None else Rb, float(p[2]) - drop, close)
            yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
            return False
    if touch_floor is not None:
        floor_tcp = S.tcp_for(held, target_xy, touch_floor, ref_xy, dyaw)[2]
        why, z = yield from S.lower_until_contact(ctx, a, rot(1.0), floor_tcp, close)
        held.touch = (why, z - (held.plan.pos[2] - held.est.table_z))
    return ok


def release_back(ctx, arm, back=0.07, up=0.04, opening=1.0, settle=3):
    """Open the hand where it is, back off along the fingers keeping its height (a level hand under a wider part of the thing must not
    lift it: V1R rose and backed off at once and tipped such things over), then rise. A hand pointing down only rises."""
    yield from ctx.run({arm: Grip(None, opening, min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(settle)
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    a = R[:, 0].numpy().astype(np.float64)
    d = -a * back
    d[2] = max(d[2], 0.0)
    if np.linalg.norm(d[:2]) > 0.01:
        m = Line(ctx.arms, arm, ctx.q[arm], p, p + d, R, opening, v=0.012, cap=24, what="back_off")
        if m.ok:
            yield from ctx.run({arm: m}, "back_off")
            p, _ = ctx.arms.fk(arm, ctx.q[arm])
            p = p.numpy().astype(np.float64)
    m = Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, up]), R, opening, v=0.012, cap=20, what="rise")
    if m.ok:
        yield from ctx.run({arm: m}, "rise")


# ---------------------------------------------------------------------------------------------------------------- push into an outline


def body_footprint(cam, mask, height, span=0.6, res=0.002):
    """Footprint (Raster) of an upright body of the given height from the head mask (planar.footprint), and its rectangle:
    centre, unit long axis u, unit short axis v (v pointing away from the robot), half sizes (hu, hv). -> (raster, rect) or (None, None)."""
    P = cam.mask_points_on_plane(mask, TZ + 0.5 * height)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 10:
        return None, None
    c = np.median(P[:, :2], 0)
    r = PL.footprint([(cam, mask, None)], max(0.0, height), c, span=span, res=res)
    pts = r.points()
    if len(pts) < 20:
        return None, None
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    a = math.radians(ang)
    e1, e2 = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    if w >= h:
        u, v, hu, hv = e1, e2, 0.5 * w, 0.5 * h
    else:
        u, v, hu, hv = e2, e1, 0.5 * h, 0.5 * w
    if v[1] < 0:
        v = -v
    if u[0] < 0:
        u = -u
    return r, {"c": np.array([cx, cy]), "u": u, "v": v, "hu": hu, "hv": hv}


def cover_target(rect, target_xy, keepout_xy=(), margin=0.012, gap=0.012):
    """Where the pushed thing's centre must go so that its rectangle covers the target outline (points) with `margin`, staying `gap`
    clear of other flat things (keep-out points) beside it: per axis (u, v) an interval; the push goes to the nearest point of the
    u interval (only as far sideways as needed) and the middle of the v interval (pushes run a few mm long or short).
    -> (goal centre xy, info)."""
    c, u, v, hu, hv = rect["c"], rect["u"], rect["v"], rect["hu"], rect["hv"]
    T = np.asarray(target_xy, dtype=np.float64)
    tu, tv = T @ u, T @ v
    lo_u, hi_u = tu.max() + margin - hu, tu.min() - margin + hu
    lo_v, hi_v = tv.max() + margin - hv, tv.min() - margin + hv
    info = {"need_u": [round(lo_u, 3), round(hi_u, 3)], "need_v": [round(lo_v, 3), round(hi_v, 3)]}
    cu, cv = float(c @ u), float(c @ v)
    gv = 0.5 * (lo_v + hi_v) if lo_v <= hi_v else 0.5 * (tv.min() + tv.max())
    for K in keepout_xy:  # flat things the pushed one must not run onto (only those level with its goal along v)
        K = np.asarray(K, dtype=np.float64)
        if len(K) < 3:
            continue
        ku, kv = K @ u, K @ v
        if kv.max() < gv - hv - gap or kv.min() > gv + hv + gap:
            continue
        if ku.min() > cu:  # on the +u side: the thing's +u end stays left of it
            hi_u = min(hi_u, ku.min() - gap - hu)
        elif ku.max() < cu:
            lo_u = max(lo_u, ku.max() + gap + hu)
    info["need_u_kept"] = [round(lo_u, 3), round(hi_u, 3)]
    gu = min(max(cu, lo_u), hi_u) if lo_u <= hi_u else 0.5 * (lo_u + hi_u)
    goal = gu * u + gv * v
    info.update(du=round(gu - cu, 4), dv=round(gv - cv, 4))
    return goal, info


def plan_push(arms, q_now, rect, direction, amount, arms_order=(1, 0), obstacles=None, travel_side=0.0, lead=0.05, max_travel_deg=10.0, side_dir=None):
    """A fork push (both open fingertips side by side on the flat side facing the push) that moves the thing `amount` along `direction`
    (+v or +-u of its rectangle), the fork centred where the centroid projects on that side. travel_side: a sideways amount wanted at
    the same time (along the side): the fork then travels at an angle (at most max_travel_deg, the friction cone keeps the thing on
    the fork). -> (Stroke or None, info)."""
    c, u, v, hu, hv = rect["c"], rect["u"], rect["v"], rect["hu"], rect["hv"]
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    half = hv if abs(float(d @ v)) > 0.7 else hu
    contact = c - d * half
    side = np.array([-d[1], d[0]]) if side_dir is None else np.asarray(side_dir, dtype=np.float64)  # travel_side counts along this
    travel = None
    info = {"contact": np.round(contact, 3).tolist(), "dir": np.round(d, 3).tolist(), "amount": round(float(amount), 4)}
    contact_t = contact
    if abs(travel_side) > 0.003 and amount > 0.03:
        ang = max(-math.radians(max_travel_deg), min(math.radians(max_travel_deg), math.atan2(travel_side, amount)))
        travel = d * math.cos(ang) + side * math.sin(ang)
        info["travel_deg"] = round(math.degrees(ang), 1)
        # the push must act through the thing's middle or it turns it: the fork stands where the line along `travel` through the
        # centroid crosses the pushed side, not where the centroid projects on it (held-out: a 26 deg line from the projected
        # point turned a keyboard by 24 deg)
        other = hu if half == hv else hv
        shift = max(-(other - 0.06), min(other - 0.06, half * math.tan(ang)))
        contact_t = contact - side * shift
        info["contact_travel"] = np.round(contact_t, 3).tolist()
    gap = calib.OPEN_GAP - 0.006
    for tv in ((travel, None) if travel is not None else (None,)):
        run = float(amount) / max(0.5, float(tv @ d)) if tv is not None else float(amount)  # the fork's path along travel: its push part is `amount`
        st = PU.plan_stroke(arms, q_now, "translate", contact_t if tv is not None else contact, d, run, gap, centre=c, arms_order=arms_order, lead=lead,
                            obstacles=obstacles, travel=tv)
        if st is not None:
            info["arm"] = st.arm
            info["travel_used"] = tv is not None
            return st, info
    return None, info


def plan_corner_push(arms, q_now, rect, amount_u, max_v, arms_order=(0, 1), obstacles=None, lead=0.05, off=0.012):
    """A push on a near corner of the thing: the two open fingertips stand astride the corner - one against the short side, one
    against the near long side - and the hand moves along the line from that corner to the thing's middle. The corner is held
    between the fingertips, so the thing goes with the hand along that line whatever the friction, and a push through its middle
    does not turn it: sideways by amount_u (signed, along the rectangle's long axis u) and forward by the share that comes with
    it (amount_u x short half / long half; skipped if that is more than max_v, the way still to go forward).
    For when the push on the short side cannot be planned because something stands beside that side: the hand comes in from the
    robot's corner of the table instead. (V2R then had only the forward push drifting sideways at 10 deg, 1.5-3.4 cm; fresh
    held-out layouts, every pushed keyboard that did not cover its frame was short sideways.) -> (Stroke or None, info)."""
    c, u, v, hu, hv = rect["c"], rect["u"], rect["v"], rect["hu"], rect["hv"]
    sg = 1.0 if amount_u > 0 else -1.0
    amount_u = abs(float(amount_u))
    fwd = amount_u * hv / max(hu, 1e-6)
    info = {"amount_u": round(sg * amount_u, 4), "forward": round(fwd, 4)}
    if amount_u < 0.01 or fwd > max_v + 0.01:
        info["why"] = "too little to go sideways" if amount_u < 0.01 else "would overshoot forward"
        return None, info
    corner = c - sg * hu * u - hv * v
    to_mid = (sg * hu * u + hv * v) / math.hypot(hu, hv)  # the line of the push: from the corner to the middle
    bis = (sg * u + v) / math.sqrt(2.0)  # the fork looks along the corner's bisector
    gap = calib.OPEN_GAP - 0.006
    # the fork's middle when both fingertips touch: each fingertip's centre `off` outside its side
    mid = corner + (0.5 * gap / math.sqrt(2.0) - off) * (sg * u + v)
    contact = mid + bis * PU.FACE
    run = amount_u * math.hypot(hu, hv) / max(hu, 1e-6)
    info.update(corner=np.round(corner, 3).tolist(), dir=np.round(to_mid, 3).tolist(), run=round(run, 4))
    st = PU.plan_stroke(arms, q_now, "translate", contact, bis, run, gap, centre=c, arms_order=arms_order, lead=lead, obstacles=obstacles, travel=to_mid)
    if st is not None:
        info["arm"] = st.arm
    return st, info
