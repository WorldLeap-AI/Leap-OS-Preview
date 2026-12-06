"""Motions for 'Hang the headphones on the headphone stand, close the laptop, then place it into the vertical laptop stand.'

Pure planning helpers (no agent state; safe for the CPU pool) and small generators that run them. Frames: env x right, y away from the
robot, z up; hand rotation columns = (approach, closing axis, approach x closing); TCP = link6 + 0.145 along the approach.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .. import calib
from ..motion import Path, densify, slerp_R

TZ = calib.TABLE_Z
TIP = calib.TIP


def T_(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32))


def npf(x):
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x, dtype=np.float64)


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rodrigues(axis, ang):
    k = np.asarray(axis, np.float64)
    n = np.linalg.norm(k)
    if n < 1e-9:
        return np.eye(3)
    k = k / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def rot_to(a, b):
    """Smallest rotation taking unit vector a to unit vector b."""
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    b = np.asarray(b, np.float64) / np.linalg.norm(b)
    c = float(np.clip(a @ b, -1, 1))
    ax = np.cross(a, b)
    if np.linalg.norm(ax) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        return rodrigues(np.cross(a, p), math.pi)
    return rodrigues(ax, math.acos(c))


def hand_R(approach, closing):
    x = np.asarray(approach, np.float64)
    x = x / np.linalg.norm(x)
    y = np.asarray(closing, np.float64)
    y = y - x * float(x @ y)
    y = y / np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def ang_between(R0, R1):
    return math.acos(max(-1.0, min(1.0, (np.trace(R0.T @ R1) - 1) / 2)))


def cart_traj(arms, arm, q0, poses, ds=0.01, da=0.06, lim=0.08, max_jump=0.35):
    """IK along straight segments between poses [(p, R)] (positions linear, rotations slerped), from q0. -> (traj [q], ok, bad_at)."""
    q = T_(q0)
    traj, ok, bad = [], True, None
    k = 0
    for (p0, R0), (p1, R1) in zip(poses[:-1], poses[1:]):
        p0, p1 = np.asarray(p0, np.float64), np.asarray(p1, np.float64)
        L, A = float(np.linalg.norm(p1 - p0)), ang_between(R0, R1)
        n = max(1, int(math.ceil(max(L / ds, A / da))))
        for i in range(1, n + 1):
            f = i / n
            p = p0 + (p1 - p0) * f
            R = slerp_R(R0, R1, f) if A > 1e-6 else R1
            qn, good = arms.follow(arm, T_(p), T_(R), q, iters=30)
            if not good:
                qn, good = arms.follow(arm, T_(p), T_(R), qn, iters=60)
            if (not good or float((qn - q).abs().max()) > max_jump) and bad is None:
                bad = k
            ok &= bool(good) and float((qn - q).abs().max()) <= max_jump
            q = qn
            traj.append(q)
            k += 1
    if not traj:
        traj = [T_(q0)]
    try:
        traj = densify(T_(q0), traj, lim)
    except ValueError:
        return [T_(q0)], False, 0
    return traj, ok, bad


def path_motion(traj, grip, what, settle_tol=0.015, cap=30):
    return Path(traj, grip, settle_tol=settle_tol, cap=cap, what=what)


def fk(arms, arm, q):
    p, R = arms.fk(arm, T_(q))
    return npf(p), npf(R)


# ---------------------------------------------------------------------------------------------------- headphones


def hang_rotation(shape, cradle_axis):
    """The rotation that takes the lying headphones to hanging: the smallest turn that points the cups->band axis up, then a turn about
    the vertical that lines the cup axis up with the cradle (the smaller of the two ways: never spun round)."""
    u3 = np.asarray(shape["u3"], np.float64)
    Rm = rot_to(u3, np.array([0.0, 0.0, 1.0]))
    v3 = Rm @ np.r_[shape["v"], 0.0]
    psi_v = math.atan2(v3[1], v3[0])
    psi_c = math.atan2(cradle_axis[1], cradle_axis[0])
    d = (psi_c - psi_v + math.pi / 2) % math.pi - math.pi / 2
    return rotz(d) @ Rm


# [src:hand-set] the room the fingers keep from the measured lid plane in the push plans (a safety margin; the lid's thickness is not
# measured: the side look's hull makes a lid 1-5 cm thick). With it 155 of 155 lids measured in held-out records had a push.
LID_CLEAR_MARGIN = 0.006
# The band's inner apex slides in this far above the cradle's top as measured. [src:rl] Chosen by outcome (headphones counted on the
# stand after the hang): 4.5 cm against the earlier 3 cm on 73 development layouts in two sets (hung 48 against 36; more in both sets).
ABOVE = 0.045
FWD = -0.015  # [src:rl] where the band is set down, from the cradle's middle towards the front (m), development episodes of rounds 3 and 5


def hang_targets(shape, cradle, front, R_delta, above=None, before=0.10, rest=0.015, fwd=None):
    """Where the band's inner apex goes: slide start (in front, above the cradle top), slide end (above the top), rest (just above it)."""
    top = np.asarray(cradle["top"], np.float64)
    f = np.r_[front, 0.0]
    above = ABOVE if above is None else above
    fwd = FWD if fwd is None else fwd  # a little past the middle: the headphones settle forwards on the arch when let go
    rest_p = top + np.array([0.0, 0.0, rest]) + f * fwd
    end_p = rest_p + np.array([0.0, 0.0, above - rest])
    start_p = end_p + f * before
    return start_p, end_p, rest_p


def hand_after(R_delta, A, A2, p_g, R_g):
    """Hand pose after the rigid motion that turns the headphones by R_delta and puts the point A at A2."""
    return R_delta @ (np.asarray(p_g) - A) + A2, R_delta @ np.asarray(R_g)


BACK_OUT = (0.09, 0.07, 0.055)  # [src:hand-set] the hand backs out this far (m) along its approach after letting go, the first the arm can follow: past the cup's radius plus the fingertip (0.09 = V8R)


def plan_hang(arms, arm, q_from, shape, cradle, front, R_delta, p_g, R_g, lift=0.12):
    """Joint trajectories for: lifted -> turned in front of the cradle -> slid over it -> lowered onto it -> let go -> back out.
    -> dict or None if the arm cannot follow."""
    A = np.asarray(shape["apex_in"], np.float64)
    s_p, e_p, r_p = hang_targets(shape, cradle, front, R_delta)
    lift_p = np.asarray(p_g) + np.array([0.0, 0.0, lift])
    P_s, R_s = hand_after(R_delta, A, s_p, p_g, R_g)
    P_e, R_e = hand_after(R_delta, A, e_p, p_g, R_g)
    P_r, R_r = hand_after(R_delta, A, r_p, p_g, R_g)
    # the turn: up a little more on the way (the band swings up through the air)
    mid_p = 0.5 * (lift_p + P_s) + np.array([0.0, 0.0, 0.05])
    mid_R = slerp_R(np.asarray(R_g), R_s, 0.5)
    # quick: a two-finger hold lets the headphones creep in the hand, the more the longer they are held
    turn, ok1, _ = cart_traj(arms, arm, q_from, [(lift_p, R_g), (mid_p, mid_R), (P_s, R_s)], ds=0.02, da=0.09)
    if not ok1:
        return None
    slide, ok2, _ = cart_traj(arms, arm, turn[-1], [(P_s, R_s), (P_e, R_e)], ds=0.01)
    if not ok2:
        return None
    lower, ok3, _ = cart_traj(arms, arm, slide[-1], [(P_e, R_e), (P_r, R_r)], ds=0.003)
    if not ok3:
        return None
    app = R_r[:, 0]
    # push100 (p_laptop): the way back out may be shorter where the full one is out of reach. Without any, the open hand left by going
    # straight up with the ear cup still between its fingers and lifted the headphones off the cradle (seed 301 records: the
    # headphones were off the stand at the end in 6 of 6 such hangs).
    back, ok4 = None, False
    for d_out in BACK_OUT:
        out_p = P_r - app * d_out + np.array([0.0, 0.0, -0.005])
        back, ok4, _ = cart_traj(arms, arm, lower[-1], [(P_r, R_r), (out_p, R_r)], ds=0.008)
        if ok4:
            break
    return {"turn": turn, "slide": slide, "lower": lower, "back": back if ok4 else None, "P_s": P_s, "P_e": P_e, "P_r": P_r, "R_s": R_s,
            "R_e": R_e, "R_r": R_r, "s_p": s_p, "r_p": r_p, "A_top": R_delta @ (np.asarray(shape["apex_out"]) - A) + s_p,
            "v_hung": R_delta @ np.r_[shape["v"], 0.0], "pts": (R_delta @ (shape_pts(shape) - A).T).T + s_p}


def shape_pts(shape):
    return np.asarray(shape.get("pts", np.zeros((0, 3))), np.float64)


# ---------------------------------------------------------------------------------------------------- lid


def lid_dir(lid, th):
    """Unit direction hinge -> lid at opening angle th (0 = shut, lying on the deck towards the front), and the back face's normal."""
    ey = np.r_[lid["ey"], 0.0]
    z = np.array([0.0, 0.0, 1.0])
    return -ey * math.cos(th) + z * math.sin(th), ey * math.sin(th) + z * math.cos(th)


def plan_lid(arms, arm, q_now, lid, half=0.025, back=0.016):
    """The closing sweep: fingertips (half open across the lid's width) behind the open lid near its top, then round the hinge to nearly
    shut. The hand points down, leaning `tilt` towards the robot (its body then stays behind the lid). -> dict or None."""
    ex = np.r_[lid["ex"], 0.0]
    ey = np.r_[lid["ey"], 0.0]
    hinge = np.asarray(lid["hinge"], np.float64)
    L = float(lid["L"])
    th_open = float(lid["angle"])
    z = np.array([0.0, 0.0, 1.0])
    best = None
    for tilt_deg in (25.0, 15.0, 35.0, 5.0):
        tl = math.radians(tilt_deg)
        a = -z * math.cos(tl) - ey * math.sin(tl)
        for rho_off in (0.022, 0.03, 0.016, 0.04):
            rho = L - rho_off
            if rho < 0.05:
                continue
            for flip in (1.0, -1.0):
                R = hand_R(a, ex * flip)
                ths = [th_open + math.radians(12)] + [math.radians(t) for t in (100, 85, 70, 55, 40, 28, 18, 10, 5)]
                ths = [ths[0]] + [t for t in ths[1:] if t < th_open + math.radians(5)]

                def tip(th, extra=0.0):
                    d, n = lid_dir(lid, th)
                    return hinge + rho * d + (back + extra) * n

                tcps = [tip(t) - a * TIP for t in ths]
                start = tcps[0]
                above = start + z * 0.07
                # the hand's body behind the open lid at the start: points from the fingertip back along the hand, 0..14 cm
                d0, n0 = lid_dir(lid, th_open)
                okb = True
                tip0 = tcps[0] + a * TIP
                for u in np.linspace(0.0, 0.14, 15):
                    pnt = tip0 - a * u - hinge
                    al, c = float(pnt @ d0), float(pnt @ n0)
                    if -0.01 < al < L + 0.005 and abs(float(pnt @ ex)) < lid["half_w"] + 0.02 and c < 0.008:
                        okb = False
                        break
                if not okb:
                    continue
                sol = arms.solve(arm, T_(above), T_(R), T_(q_now), seeds=24, iters=50)
                if not sol[1]:
                    continue
                q_above = sol[0]
                down, ok1, _ = cart_traj(arms, arm, q_above, [(above, R), (start, R)], ds=0.008)
                if not ok1:
                    continue
                sweep, ok2, bad = cart_traj(arms, arm, down[-1], [(p, R) for p in tcps], ds=0.006)
                if not ok2:
                    continue
                cost = float((q_above - T_(q_now)).abs().max()) + 0.3 * abs(tilt_deg - 25.0) / 25.0 + 2.0 * abs(rho_off - 0.022)
                if best is None or cost < best[0]:
                    best = (cost, {"q_above": q_above, "down": down, "sweep": sweep, "R": R, "above": above, "end": tcps[-1], "tilt": tilt_deg,
                                   "rho": rho, "flip": flip})
            if best is not None:
                break
        if best is not None:
            break
    return None if best is None else best[1]


def lid_clear(lid, tip, a, r_f=0.0065, t=None, length=0.11):
    """Smallest distance (m) between the finger (from the tip back along the hand, radius r_f) and the open lid (thickness t)."""
    t = LID_CLEAR_MARGIN if t is None else t
    hinge = np.asarray(lid["hinge"], np.float64)
    ex = np.r_[lid["ex"], 0.0]
    d, n = lid_dir(lid, float(lid["angle"]))
    best = 1.0
    for s in np.linspace(0.0, length, 23):
        p = tip - a * s - hinge
        al, be, x = float(p @ d), float(p @ n), float(p @ ex)
        if abs(x) > lid["half_w"] + r_f + 0.01:
            continue
        if al > lid["L"] + r_f:
            dist = math.hypot(al - lid["L"], max(0.0, abs(be) - 0.5 * t))
        elif al < 0:
            continue
        else:
            dist = abs(be) - 0.5 * t
        best = min(best, dist - r_f)
    return best


def plan_lid_hook(arms, arm, q_now, lid):
    """Shut the lid from behind its top edge with a hand that reaches over it: the hand points away from the robot and down (the only
    way the arm reaches behind a laptop's open lid); the fingers, closed, drop vertically just behind the top edge, then follow the
    lid round its hinge until it is nearly shut. -> dict or None."""
    ex = np.r_[lid["ex"], 0.0]
    ey = np.r_[lid["ey"], 0.0]
    z = np.array([0.0, 0.0, 1.0])
    hinge = np.asarray(lid["hinge"], np.float64)
    L, th0 = float(lid["L"]), float(lid["angle"])
    best = None
    for el_deg in (-40.0, -45.0, -35.0, -50.0):
        el = math.radians(el_deg)
        for phi_deg in (0.0, 15.0, -15.0, 30.0):
            ph = math.radians(phi_deg)
            uh = ey * math.cos(ph) + ex * math.sin(ph)
            a = uh * math.cos(el) + z * math.sin(el)
            for h_in, off in ((0.010, 0.014), (0.008, 0.015), (0.012, 0.016), (0.006, 0.015)):
                rho = L - h_in
                d0, n0 = lid_dir(lid, th0)
                tip0 = hinge + rho * d0 + off * n0
                if lid_clear(lid, tip0, a) < 0.002:
                    continue
                for clos in (ex, np.cross(a, ex)):
                    R = hand_R(a, clos)
                    tcp0 = tip0 - a * TIP
                    above = tcp0 + z * 0.045
                    sol = arms.solve(arm, T_(above), T_(R), T_(q_now), seeds=24, iters=50)
                    if not sol[1]:
                        continue
                    down, ok1, _ = cart_traj(arms, arm, sol[0], [(above, R), (tcp0, R)], ds=0.006)
                    if not ok1:
                        continue
                    ths = np.linspace(th0, math.radians(7.0), 14)
                    pts = []
                    for th in ths:
                        d, n = lid_dir(lid, float(th))
                        pts.append((hinge + rho * d + off * n - a * TIP, R))
                    sweep, ok2, _ = cart_traj(arms, arm, down[-1], pts, ds=0.006)
                    if not ok2:
                        continue
                    cost = abs(el_deg + 40.0) / 40.0 + abs(phi_deg) / 60.0 + 3.0 * abs(h_in - 0.010)
                    if best is None or cost < best[0]:
                        best = (cost, {"q_above": sol[0], "down": down, "sweep": sweep, "R": R, "above": above, "end": pts[-1][0], "tilt": el_deg,
                                       "rho": rho, "flip": phi_deg, "h_in": h_in})
                    break
            if best is not None:
                break
        if best is not None:
            break
    return None if best is None else best[1]


LID_DBG = {}


def plan_lid_side(arms, arm, q_now, lid, off=0.028, roll=False, clos_mode="h", off_push=0.017, th_end_deg=3.0, dh=0.0, dx=0.0, speed=0.0, side_mode=0, wide=False, var=None):
    """Shut the lid with the fingers laid along the hinge direction behind it: the hand points across the laptop (from its right side, a
    little towards the robot), the closed fingers lie parallel to the lid just behind its back face, stacked along the lid (the pair
    is 2.4 cm thick along the closing axis, a finger ~2 cm across: `off` is the hand's axis from the lid's mid-plane), the hand's beam
    beyond the lid's side edge. The fingers drop in from above, then follow the lid round its hinge, the hand turning with it about
    the hinge direction, until the lid is nearly shut. -> dict or None."""
    ex = np.r_[lid["ex"], 0.0]
    ey = np.r_[lid["ey"], 0.0]
    z = np.array([0.0, 0.0, 1.0])
    hinge = np.asarray(lid["hinge"], np.float64)
    L, th0, hw = float(lid["L"]), float(lid["angle"]), float(lid["half_w"])
    side = 1.0 if arm == 1 else -1.0  # the right hand comes from the laptop's right side
    best = None
    dbg = LID_DBG
    dbg.clear()

    def bump(k):
        dbg[k] = dbg.get(k, 0) + 1

    # side_mode (learned variant): 0 = the fingers drop in from above (the plain plan); 1 = they come in from the laptop's side at
    # the pushing height, behind the lid (no pose high above the lid is needed, which the arm often cannot reach, and nothing passes
    # the lid's top edge); 2 = from above when that can be planned, else from the side
    for from_side in ((False,) if side_mode == 0 else (True,) if side_mode == 1 else (False, True)):
        best = _plan_lid_side(arms, arm, q_now, lid, off, roll, clos_mode, off_push, th_end_deg, dh, dx, speed, from_side, bump, wide, var)
        if best is not None:
            best[1]["from_side"] = from_side
            break
    return None if best is None else best[1]


def _plan_lid_side(arms, arm, q_now, lid, off, roll, clos_mode, off_push, th_end_deg, dh, dx, speed, from_side, bump, wide=False, var=None):
    ex = np.r_[lid["ex"], 0.0]
    ey = np.r_[lid["ey"], 0.0]
    z = np.array([0.0, 0.0, 1.0])
    hinge = np.asarray(lid["hinge"], np.float64)
    L, th0, hw = float(lid["L"]), float(lid["angle"]), float(lid["half_w"])
    side = 1.0 if arm == 1 else -1.0
    best = None
    # wide (learned variant): also hands that point more towards the robot (a laptop standing far to the right leaves no room for
    # a hand across it) and that lean down more
    # "phi_list" / "el_list" in var (fifth round): other directions of the hand. phi < 0 = the hand points away from the robot as
    # it lies across the lid's back, its wrist on the robot's side of the fingertip: the only poses the right arm reaches when the
    # laptop stands to its right (planning alone on 155 measured lids: phi 0..24 finds a push for 124, phi -20 for all 155)
    var = var or {}
    for phi_deg in var.get("phi_list") or ((8.0, 0.0, 16.0, 24.0, 35.0, 48.0, 60.0) if wide else (8.0, 0.0, 16.0, 24.0)):  # [src:rl] hand directions tried for the lid push (deg), rounds 2-5: planning alone on lids measured in development and held-out records
        for el_deg in var.get("el_list") or ((0.0, -10.0, 10.0, -20.0, -30.0, 20.0) if wide else (0.0, -10.0, 10.0, -20.0)):
            ph, el = math.radians(phi_deg), math.radians(el_deg)
            uh = -side * ex * math.cos(ph) - ey * math.sin(ph)
            a = uh * math.cos(el) + z * math.sin(el)
            d0, n0 = lid_dir(lid, th0)
            # var (learned variants of the search, None = the plain one): "rise" = how far above the contact height the hand comes
            # in before it drops behind the lid; "h_list" / "x_list" = more places on the lid to push at
            var = var or {}
            for h_in in [h + dh for h in var.get("h_list", (0.035, 0.025, 0.045, 0.06))]:  # dh, dx, speed: corrections (0 = the plain plan)
                for x_in in [x + dx for x in var.get("x_list", (0.04, 0.055, 0.03))]:
                    rho = L - h_in
                    tip0 = hinge + ex * side * (hw - x_in) + rho * d0 + off * n0
                    if lid_clear(lid, tip0, a, r_f=0.0125, length=0.09) < 0.002:
                        bump("clear")
                        continue
                    beam = tip0 - a * calib.FINGER_LEN
                    if side * float((beam - hinge) @ ex) < hw + 0.02:
                        bump("beam")
                        continue
                    R0 = hand_R(a, d0) if clos_mode == "lid" else hand_R(a, np.cross(z, a))
                    tcp0 = tip0 - a * TIP
                    above = tcp0 + ex * side * 0.11 + z * 0.01 if from_side else tcp0 + z * (h_in + float(var.get("rise", 0.045)))
                    sol = arms.solve(arm, T_(above), T_(R0), T_(q_now), seeds=24, iters=50)
                    if not sol[1]:
                        bump("above")
                        continue
                    down, ok1, _ = cart_traj(arms, arm, sol[0], [(above, R0), (tcp0, R0)], ds=0.006)
                    if not ok1:
                        bump("down")
                        continue
                    pts = []
                    ths = np.linspace(th0, math.radians(th_end_deg), 18)
                    for k, th in enumerate(ths):
                        d, n = lid_dir(lid, float(th))
                        Rt = rodrigues(ex, -(th0 - float(th))) @ R0 if roll else R0  # turned with the lid about the hinge direction
                        # dropped in with room to spare, then against the lid's back. (A hand pointing away from the robot, phi < 0,
                        # crosses the lid's plane just beyond its side edge: its finger then lies on the lid's side edge, a few cm
                        # from the tip, and the lid runs up to 1 cm ahead of this path until it is nearly shut. With the tip held
                        # further back to make room for that - tried in replays - the finger passes the edge without touching.)
                        o = off + (off_push - off) * min(1.0, k / 2.0)
                        tip = hinge + ex * side * (hw - x_in) + rho * d + o * n
                        pts.append((tip - Rt[:, 0] * TIP, Rt))
                    # slowly while the lid is still up (a light laptop slides on its stand before a stiff hinge turns), faster once it is past
                    # upright and falls towards shut
                    k_up = max(2, int(np.searchsorted(-ths, -math.radians(85.0))))
                    vf = math.exp(speed)
                    sw1, ok2a, bad = cart_traj(arms, arm, down[-1], pts[: k_up + 1], ds=0.002 * vf, da=0.02 * vf)
                    sw2, ok2b, bad2 = cart_traj(arms, arm, sw1[-1], pts[k_up:], ds=0.004 * vf, da=0.04 * vf)
                    sweep, ok2 = sw1 + sw2, ok2a and ok2b
                    if not ok2:
                        bump(f"sweep{bad}")
                        continue
                    cost = abs(phi_deg - 8.0) / 30.0 + abs(el_deg) / 30.0 + 2.0 * abs(h_in - 0.035 - dh) + 2.0 * abs(x_in - 0.04 - dx)
                    if best is None or cost < best[0]:
                        best = (cost, {"q_above": sol[0], "down": down, "sweep": sweep, "R": R0, "above": above, "end": pts[-1][0], "tilt": el_deg,
                                       "rho": rho, "flip": phi_deg, "h_in": h_in, "x_in": x_in})
                    break
                if best is not None:
                    break
            if best is not None:
                break
        if best is not None:
            break
    return best


def fast(ctx):
    """The learned time savers are on."""
    return float((ctx.mem.get("act") or {}).get("fast", 0.0)) > 0.5


def cap_of(ctx, default=30):
    """Steps a path may wait at its end for the arm to arrive (motion.Path's cap). A motion that ends against something (the steadying
    pinch, the pinches of the laptop, the press on the lid) never arrives and used the whole 30: the learned value is a few steps."""
    c = float((ctx.mem.get("act") or {}).get("path_cap", 0.0))
    return int(c) if c > 0 else default


def settle(ctx, arm, tol=0.004, n=15):
    """Hold still until the hand has caught up with its command to within tol (at most n steps). A guarded motion started while the
    arm still trails the move before it (1-2 cm after a fast joint move) is stopped as "blocked" on its first step, far from anything.
    Only when this episode's corrections ask for it ("settle"): -> steps waited."""
    a = ctx.mem.get("act") or {}
    if float(a.get("settle", 0.0)) < 0.5:
        return 0
    if float(a.get("fast", 0.0)) > 0.5:  # with the wider limits and the unjudged first steps a short wait is enough
        tol, n = 0.008, 5
    k = 0
    for k in range(n):
        p, _ = fk(ctx.arms, arm, ctx.q[arm])
        pc, _ = fk(ctx.arms, arm, ctx.tq[arm])
        if float(np.linalg.norm(pc - p)) < tol:
            break
        yield
    return k


def lag_guard(ctx, arm, tol=0.008, warm_up=True):  # [src:rl] default lag that counts as 'stopped' (m), round 2 development
    """For ctx.run(until=): true once the hand is more than `tol` m behind where it is commanded (it has run into something). A
    position-driven arm pushing on, into a fixed thing, squeezes the contact until the physics blows up; stopping keeps it gentle."""

    # warm (learned variant, with "settle"): the first steps of a guarded path are not judged. A path starts at its planned first
    # pose, the arm stands where the move before it ended (1.5 cm off is common): the very first command is then a jump that reads
    # as "blocked" with nothing near the hand.
    # warm_up=False: judged from the first step, as the plain script does (the headphones' guarded paths: the warm-up was learned
    # on the laptop's paths only, and the headphones' lowering path is shorter than the warm-up itself)
    warm = [6 if (warm_up and float((ctx.mem.get("act") or {}).get("settle", 0.0)) > 0.5) else 0]  # [src:rl] default lag that counts as 'stopped' (m), round 2 development

    def until():
        p, _ = fk(ctx.arms, arm, ctx.q[arm])
        pc, _ = fk(ctx.arms, arm, ctx.tq[arm])
        lag = float(np.linalg.norm(pc - p))
        ctx.mem["lag_max"] = max(float(ctx.mem.get("lag_max", 0.0)), lag)  # development record: the largest lag seen in this motion
        if warm[0] > 0:
            warm[0] -= 1
            return None
        return f"blocked {1000 * lag:.0f} mm" if lag > tol else None

    return until
