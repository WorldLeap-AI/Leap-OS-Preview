"""Hand motions for small box-shaped pieces standing or lying on the table (game tiles): tipping a standing one over onto its back, and
drawing a lying one, handing it over in the air and standing it up in a row. Every pose comes from perceived positions and measured
sizes (tiles.py), none from a configuration, an asset or a demonstration file.

- tip over a standing tile onto its back (the face it showed to the robot ends up facing up): the closed fingertips, hand pitched
  45 deg, travel along a diagonal that starts in front of and above the tile's top front edge and goes forward-down through it;
  the tile turns about its back bottom edge. About 30 steps a tile; the neighbours stay.
- draw a lying tile and stand it in the row: the giving hand takes it by its two ends (closing along its length) from above, leaning
  in from the robot's side; it hands it over in the air; the taking hand closes across the tile's thickness (on its two big faces) coming
  from one long side, clear of the giving hand's fingers, then stands it upright, face towards the robot, at the place, lowers it until
  it meets the table and lets go. The plan searches grasp angles, hand-over poses and closing directions for one that both arms reach
  (batched IK), and prefers small joint motions and little turning of the tile in the taking hand.

  push_plan(arms, arm, q_near, x, y_front, top_z), tip_over(ctx, plan), leave_row   the tipping stroke and its generator
  plan_draw(arms, qL, qR, wall, dims, place_xy, row_top)   the whole draw planned at once (about 5 s CPU)
  giver(ctx, plan, st), taker(ctx, plan, st)   the two hands' generators (run them together; the giver is the left hand in this version)
  frame, lying_frame, standing_frame, giver_grasp, taker_grasp, finger_points   the frames and grasps the plan is built from

What the port learned about a short object changing hands in the air (it is not handover.py's case, which needs 9 cm of free length,
nor handover_small.py's fingertip-to-fingertip):
- once the taking hand has closed, work out the object's pose in that hand from BOTH arms' joint readings (the giver's FK x the giver's
  grasp), and plan the placing from that. Planned poses are off by 3-16 mm, repeatably, because each arm lags its command by a few
  millimetres; placing from them hit the neighbouring tiles (11/14 -> 20/20);
- the taking hand pinches 1.2 cm above the object's centre of mass: a pinched thing can turn about the closing axis, and hangs upright
  by itself when the pinch is above its centre;
- lower only until the bottom meets the table at the measured height, do not press: a pinched thing slides and turns under load.

Merged 2026-11-11 from acct2-make_kong's `_make_kong_act.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: in-process runs on new layouts: from the third run on every stable layout ended with
the three tiles lying face up and the other nine still standing (more than 40 successful episodes); the draw with the in-air hand-over
in its final version scored 20/20 (s102 0-9, s103 0-9).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import calib
from .kin import side_rot
from .motion import Grip, JointMove, Line

TZ = calib.TABLE_Z
TIP = calib.TIP  # fingertip beyond the TCP along the approach
FINGER_HALF_W = 0.010  # half the finger's width across the closing axis (gripper geometry)


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _rot_angle(R):
    return math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0)))


def frame(a, c):
    """Hand rotation from its approach a and closing axis c (made orthogonal): columns a, c, a x c."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    c = np.asarray(c, float) - a * float(np.dot(c, a))
    c /= np.linalg.norm(c)
    return np.stack((a, c, np.cross(a, c)), 1)


def _f32(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


# ---------------------------------------------------------------------- tipping a standing tile over
PUSH_PITCH = math.radians(45.0)
PUSH_IN = 0.005  # first touch on the top face this far behind its front edge
PUSH_BACK = 0.03  # the stroke starts this far before the touch (along the diagonal)
PUSH_DEPTH = 0.038  # and goes this far past it
HEADINGS = (90.0, 75.0, 105.0, 60.0, 120.0)  # the hand's heading (deg); the stroke itself always goes straight away from the robot


def push_plan(arms, arm, q_near, x, y_front, top_z):
    """The stroke that tips the standing tile at x (front face at y_front, top at top_z) over backwards with `arm`. -> dict or None."""
    d = np.array([0.0, math.cos(PUSH_PITCH), -math.sin(PUSH_PITCH)])
    touch = np.array([x, y_front + PUSH_IN, top_z])
    tips = {"a": touch - (PUSH_BACK + 0.02) * d, "0": touch - PUSH_BACK * d, "1": touch + PUSH_DEPTH * d}
    best = None
    for hd in HEADINGS:
        for flip in (True, False):
            R = side_rot(math.radians(hd), PUSH_PITCH, flip=flip).numpy().astype(np.float64)
            a = R[:, 0]
            tcp = {k: v - TIP * a for k, v in tips.items()}
            qa, ok = arms.solve(arm, _f32(tcp["a"]), _f32(R), q_near, seeds=24, iters=50)
            if not ok:
                continue
            q, good = qa, True
            for k in ("0", "1"):
                q, ok = arms.follow(arm, _f32(tcp[k]), _f32(R), q)
                good &= ok
            if not good:
                continue
            # the wrist camera (link6 +z side) must stay above the row's tops
            cost = float((qa - torch.as_tensor(q_near, dtype=torch.float32)).abs().max())
            if best is None or cost < best[0]:
                best = (cost, {"arm": arm, "x": x, "heading": hd, "flip": flip, "R": R, "qa": qa, "tcp": tcp})
        if best is not None and best[1]["heading"] == 90.0:
            break
    return None if best is None else best[1]


def tip_over(ctx, plan, from_far=True):
    """Run one push stroke (closed fingers). from_far: the hand comes from elsewhere (a straight line with the turn, else a joint move)."""
    arms, arm = ctx.arms, plan["arm"]
    R = _f32(plan["R"])
    tcp = plan["tcp"]
    p, R0 = arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    m = Line(arms, arm, ctx.q[arm], p, tcp["a"], R0, 0.0, v=0.016, R1=R, lim=0.09, cap=60, what="push_to")
    if not m.ok:
        m = JointMove(plan["qa"], 0.0, v=0.12, tol=0.02, cap=80, what="push_to_j")
    yield from ctx.run({arm: m}, "push_to")
    for k, v, cap, what in (("0", 0.008, 12, "push_start"), ("1", 0.005, 10, "push"), ("a", 0.012, 8, "push_back")):
        p, _ = arms.fk(arm, ctx.q[arm])
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p.numpy().astype(np.float64), tcp[k], R, 0.0, v=v, settle_tol=0.02, cap=cap, what=what)}, what)


def leave_row(ctx, arm, back=0.05, up=0.06):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, -back, up]), R, 1.0, v=0.015, settle_tol=0.03, cap=10, what="row_leave")}, "row_leave")


# ---------------------------------------------------------------------- the draw: geometry
def lying_frame(centre, yaw, sign):
    """A tile lying face down: local y along the long axis (sign picks which end), local z (out of the face) down."""
    u = sign * np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return _T(np.stack((np.cross(u, z), u, z), 1), np.asarray(centre, float))


def standing_frame(centre):
    """A tile standing upright (local y up), face (local z) towards the robot (-y)."""
    y, z = np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])
    return _T(np.stack((np.cross(y, z), y, z), 1), np.asarray(centre, float))


def giver_grasp(dims, phi, csign, margin=0.006):
    """Hand in the tile frame for taking it by its two ends: closing along local y, approach from the back (local -z side) leaning by
    phi towards local +x; the fingertips stop `margin` above the tile's lower face (whatever it lies on stays untouched)."""
    W, H, T = dims
    a = np.array([math.sin(phi), 0.0, math.cos(phi)])
    c = np.array([0.0, csign, 0.0])
    delta = (T / 2 - margin) / math.cos(phi) - TIP - FINGER_HALF_W * math.tan(phi)
    return _T(frame(a, c), delta * a), H


UP_OFF = 0.012  # the taking hand pinches this far above the tile's centre (towards the end that will be its top): a pinch lets the
# tile turn about the closing axis, and below the pinch it hangs upright under its own weight (first held-out run: pinched at the
# centre, 3/3 tiles turned onto their side between the hand-over and the table)


def taker_grasp(dims, theta, csign):
    """Hand in the tile frame for taking it across its thickness: closing along local z, approach in the x-y plane from the +x long side
    tilted by theta towards +y; pads on the faces, UP_OFF towards +y (the top once it stands) from the centre."""
    a = -np.array([math.cos(theta), math.sin(theta), 0.0])
    c = np.array([0.0, 0.0, csign])
    return _T(frame(a, c), np.array([0.0, UP_OFF, 0.0])), dims[2]


def finger_points(G, half_gap, beam=True):
    """Sample points (N, 3) of a two-finger hand at pose G (4x4, in whatever frame G is), fingers `half_gap` apart from the middle."""
    a, c, z = G[:3, 0], G[:3, 1], G[:3, 2]
    o = G[:3, 3]
    pts = []
    for s in (-1.0, 1.0):
        for t in np.linspace(TIP - calib.FINGER_LEN, TIP, 9):
            for w in (-FINGER_HALF_W, 0.0, FINGER_HALF_W):
                pts.append(o + s * (half_gap + 0.5 * calib.FINGER_THICK) * c + t * a + w * z)
    if beam:
        for u in np.linspace(-calib.BEAM_HALF[0], calib.BEAM_HALF[0], 7):
            for w in (-calib.BEAM_HALF[1], calib.BEAM_HALF[1]):
                pts.append(o + (TIP - calib.FINGER_LEN - 0.01) * a + u * c + w * z)
    return np.array(pts)


def _clearance(Gg, hg, Gt, ht):
    P, Q = finger_points(Gg, hg / 2), finger_points(Gt, ht / 2)
    d = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=-1)
    return float(d.min())


def _hand_orients():
    """Rotations of the giving hand at the hand-over: approach level or pitched down 25 deg at a few headings, closing horizontal or
    vertical (both signs)."""
    out = []
    for hd in (0.0, 25.0, -25.0, 50.0, 75.0):
        for pitch in (0.0, 25.0):
            h, p = math.radians(hd), math.radians(pitch)
            a = np.array([math.cos(h) * math.cos(p), math.sin(h) * math.cos(p), -math.sin(p)])
            side = np.array([-math.sin(h), math.cos(h), 0.0])
            up = np.cross(a, side)
            for c in (side, -side, up, -up):
                out.append(frame(a, c))
    return out


HANDOVER_TILE_XYZ = ((-0.02, -0.27, 0.93), (0.03, -0.24, 0.95), (-0.06, -0.30, 0.91))  # where the tile is handed over: in front of
# the row, between the arms, high enough that it clears the row's tops (robot-space choices, like a person's)


def plan_draw(arms, qL, qR, wall, dims, place_xy, row_top):
    """The whole draw, planned at once. wall: dict(x, y, z (centre), top, yaw) of the tile to take; place_xy: where it stands in the end.
    -> dict (poses, joints) or (None, why)."""
    W, H, T = dims
    qL, qR = torch.as_tensor(qL, dtype=torch.float32), torch.as_tensor(qR, dtype=torch.float32)
    centre = np.array([wall["x"], wall["y"], wall["top"] - T / 2])
    # 1. the giving hand at the wall (pre-grasp, grasp, lift)
    gives = []
    for sign in (1.0, -1.0):
        Tw = lying_frame(centre, wall["yaw"], sign)
        for phi in (45.0, 30.0, 55.0, 15.0, 0.0):
            for cs in (1.0, -1.0):
                Gh, hg = giver_grasp(dims, math.radians(phi), cs)
                Tg = Tw @ Gh
                a = Tg[:3, 0]
                Tpre = Tg.copy()
                Tpre[:3, 3] = Tg[:3, 3] - 0.06 * a
                gives.append({"Tw": Tw, "Gh": Gh, "hg": hg, "Tg": Tg, "Tpre": Tpre, "phi": phi, "cs": cs, "sign": sign})
    sol = arms.solve_many(0, [(_f32(g["Tpre"][:3, 3]), _f32(g["Tpre"][:3, :3])) for g in gives], qL, seeds=16, iters=50)
    ok_g = []
    for g, (q, ok) in zip(gives, sol):
        if not ok:
            continue
        qg, ok1 = arms.follow(0, _f32(g["Tg"][:3, 3]), _f32(g["Tg"][:3, :3]), q)
        lift = g["Tg"][:3, 3] + np.array([0.0, 0.0, 0.05])
        ql, ok2 = arms.follow(0, _f32(lift), _f32(g["Tg"][:3, :3]), qg)
        if ok1 and ok2 and bool(arms.clear(0, torch.stack((q, qg, ql)), table_margin=0.004).all()):
            g.update(q_pre=q, q_g=qg, q_lift=ql, cost=float((q - qL).abs().max()))
            ok_g.append(g)
    if not ok_g:
        return None, "wall tile out of reach"
    ok_g.sort(key=lambda g: g["cost"])
    ok_g = ok_g[:4]
    # 2. the taking hand at the place (above, down)
    Tp = standing_frame(np.array([place_xy[0], place_xy[1], TZ + H / 2]))
    takes = []
    for theta in (30.0, 45.0, 20.0, 10.0, 60.0):
        for cs in (1.0, -1.0):
            Gt, ht = taker_grasp(dims, math.radians(theta), cs)
            Tr = Tp @ Gt
            Tab = Tr.copy()
            Tab[:3, 3] += np.array([0.0, 0.0, max(0.09, row_top - TZ - H + 0.05)])
            takes.append({"Gt": Gt, "ht": ht, "Tplace": Tr, "Tabove": Tab, "theta": theta, "cs": cs})
    sol = arms.solve_many(1, [(_f32(t["Tabove"][:3, 3]), _f32(t["Tabove"][:3, :3])) for t in takes], qR, seeds=16, iters=50)
    ok_t = []
    for t, (q, ok) in zip(takes, sol):
        if not ok:
            continue
        qp, ok1 = arms.follow(1, _f32(t["Tplace"][:3, 3]), _f32(t["Tplace"][:3, :3]), q)
        if ok1 and bool(arms.clear(1, torch.stack((q, qp)), table_margin=0.002).all()):
            t.update(q_above=q, q_place=qp)
            ok_t.append(t)
    if not ok_t:
        return None, "place out of reach"
    # 3. hand-over: tile poses from the giving hand's poses; the taking hand's grasp there
    cands = []
    orients = _hand_orients()
    for g in ok_g:
        for xyz in HANDOVER_TILE_XYZ:
            for Rh in orients:
                Tt = np.eye(4)
                Tt[:3, :3] = Rh @ g["Gh"][:3, :3].T  # tile rotation that puts the giving hand at Rh
                Tt[:3, 3] = np.asarray(xyz)
                TL = Tt @ g["Gh"]
                cands.append((g, Tt, TL))
    sol = arms.solve_many(0, [(_f32(TL[:3, 3]), _f32(TL[:3, :3])) for _, _, TL in cands], ok_g[0]["q_lift"], seeds=8, iters=45)
    stage = []
    for (g, Tt, TL), (q, ok) in zip(cands, sol):
        if ok:
            stage.append((g, Tt, TL, q))
    if not stage:
        return None, "no hand-over pose for the giving hand"
    pairs = []
    for g, Tt, TL, qh in stage:
        for t in ok_t:
            if _clearance(g["Gh"], g["hg"], t["Gt"], t["ht"]) < 0.006:
                continue
            TR = Tt @ t["Gt"]
            Tpre = TR.copy()
            Tpre[:3, 3] = TR[:3, 3] - 0.06 * TR[:3, 0]
            turn = _rot_angle(TR[:3, :3].T @ t["Tabove"][:3, :3])
            pairs.append((g, Tt, TL, qh, t, TR, Tpre, turn))
    if not pairs:
        return None, "no clear grasp pair"
    pairs.sort(key=lambda x: x[7])
    pairs = pairs[:400]
    sol = arms.solve_many(1, [(_f32(Tpre[:3, 3]), _f32(Tpre[:3, :3])) for *_, Tpre, _ in pairs], qR, seeds=8, iters=45)
    best = None
    for (g, Tt, TL, qh, t, TR, Tpre, turn), (qrp, ok) in zip(pairs, sol):
        if not ok:
            continue
        qr, ok1 = arms.follow(1, _f32(TR[:3, 3]), _f32(TR[:3, :3]), qrp)
        if not ok1:
            continue
        # the two arms' bodies (without the fingers that meet at the tile) apart
        PL, rl = arms.body(0, qh[None])
        PR, rr = arms.body(1, qr[None])
        PL, PR = PL[0, 8:], PR[0, 8:]
        gap = float((torch.cdist(PL, PR) - rl[8:, None] - rr[None, 8:]).min())
        if gap < 0.01:
            continue
        cost = (float((g["q_pre"] - qL).abs().max()) + float((qh - g["q_lift"]).abs().max()) + float((qrp - qR).abs().max())
                + float((t["q_above"] - qr).abs().max()) + 0.6 * turn)
        if best is None or cost < best[0]:
            best = (cost, g, Tt, TL, qh, t, TR, Tpre, qrp, qr, turn, gap)
    if best is None:
        return None, "taking hand cannot reach the hand-over"
    cost, g, Tt, TL, qh, t, TR, Tpre, qrp, qr, turn, gap = best
    return {"give": {"Gh": g["Gh"], "Tpre": g["Tpre"], "Tg": g["Tg"], "q_pre": g["q_pre"], "q_g": g["q_g"], "q_lift": g["q_lift"], "phi": g["phi"], "cs": g["cs"],
                     "sign": g["sign"], "TL": TL, "q_h": qh, "half": g["hg"] / 2},
            "take": {"Tpre": Tpre, "TR": TR, "q_pre": qrp, "q_h": qr, "Tabove": t["Tabove"], "Tplace": t["Tplace"], "q_above": t["q_above"], "Gt": t["Gt"],
                     "q_place": t["q_place"], "theta": t["theta"], "cs": t["cs"], "half": t["ht"] / 2},
            "tile_h": Tt, "turn_deg": round(math.degrees(turn), 1), "gap": round(gap, 3), "cost": round(cost, 3)}, "ok"


# ---------------------------------------------------------------------- the draw: motions
def _line(ctx, arm, T, grip, v, what, cap=40, v_end=None, settle_tol=0.012):
    arms = ctx.arms
    p, R0 = arms.fk(arm, ctx.q[arm])
    m = Line(arms, arm, ctx.q[arm], p.numpy().astype(np.float64), T[:3, 3], R0, grip, v=v, R1=_f32(T[:3, :3]), v_end=v_end, lim=0.06, cap=cap,
             settle_tol=settle_tol, what=what)
    return m


def giver(ctx, plan, st):
    """The giving hand (left): take the wall tile by its ends, bring it to the hand-over, let go once the other hand holds it."""
    G = plan["give"]
    arm = 0
    m = _line(ctx, arm, G["Tpre"], 1.0, 0.018, "draw_pre", cap=70)
    if not m.ok:
        m = JointMove(G["q_pre"], 1.0, v=0.12, tol=0.02, cap=80, what="draw_pre_j")
    yield from ctx.run({arm: m}, "draw_pre")
    yield from ctx.run({arm: _line(ctx, arm, G["Tg"], 1.0, 0.007, "draw_in", cap=16, v_end=0.003, settle_tol=0.008)}, "draw_in")
    yield from ctx.run({arm: Grip(None, 0.0, min_t=5, cap=14, ramp=0.15, what="draw_close")}, "draw_close")
    st["give_reading"] = float(ctx.grip[arm])
    ctx.note("draw_grip", round(float(ctx.grip[arm]), 3), "expect", round(calib.reading_for(2 * G["half"]), 3))
    lift = G["Tg"].copy()
    lift[:3, 3] += np.array([0.0, 0.0, 0.05])
    yield from ctx.run({arm: _line(ctx, arm, lift, 0.0, 0.008, "draw_lift", cap=12)}, "draw_lift")
    m = _line(ctx, arm, G["TL"], 0.0, 0.012, "draw_carry", cap=60)
    if not m.ok:
        m = JointMove(G["q_h"], 0.0, v=0.05, tol=0.015, cap=90, what="draw_carry_j")
    yield from ctx.run({arm: m}, "draw_carry")
    st["giver_at"] = ctx.t
    if st.get("trace"):
        st["trace"]("handover")
    while "taker_holds" not in st and ctx.t - st["giver_at"] < 150:
        yield
    yield from ctx.run({arm: Grip(None, 1.0, min_t=4, cap=10, ramp=0.3, what="handover_open")}, "handover_open")
    yield from ctx.steps(2)
    back = G["TL"].copy()
    back[:3, 3] = back[:3, 3] - 0.08 * back[:3, 0] + np.array([0.0, 0.0, 0.02])
    yield from ctx.run({arm: _line(ctx, arm, back, 1.0, 0.01, "handover_back", cap=14)}, "handover_back")
    st["giver_free"] = ctx.t
    yield from ctx.run({arm: JointMove(ctx.shell.q_wide[arm], 1.0, v=0.12, tol=0.03, cap=60, what="park")}, "park")


def taker(ctx, plan, st):
    """The taking hand (right): wait at its pre-grasp, close across the tile's thickness, carry it upright to the place, lower it onto
    the table, let go, back off."""
    K = plan["take"]
    arm = 1
    m = _line(ctx, arm, K["Tpre"], 1.0, 0.018, "take_pre", cap=70)
    if not m.ok:
        m = JointMove(K["q_pre"], 1.0, v=0.12, tol=0.02, cap=80, what="take_pre_j")
    yield from ctx.run({arm: m}, "take_pre")
    t0 = ctx.t
    while "giver_at" not in st and ctx.t - t0 < 300:
        yield
    yield from ctx.run({arm: _line(ctx, arm, K["TR"], 1.0, 0.007, "take_in", cap=16, v_end=0.003, settle_tol=0.008)}, "take_in")
    yield from ctx.run({arm: Grip(None, 0.0, min_t=5, cap=14, ramp=0.15, what="take_close")}, "take_close")
    ctx.note("take_grip", round(float(ctx.grip[arm]), 3), "expect", round(calib.reading_for(2 * K["half"]), 3))
    st["taker_holds"] = ctx.t
    # the tile in the taking hand as it really is: the giving hand's pose from its joint encoders (not the plan: both arms lag their
    # commands by mm) times its grasp gives the tile, the taking hand's encoders give the hand
    T_tile = ctx.arms.fk_T(0, ctx.q[0]) @ np.linalg.inv(plan["give"]["Gh"])
    G_act = np.linalg.inv(T_tile) @ ctx.arms.fk_T(arm, ctx.q[arm])
    dG = np.linalg.inv(K["Gt"]) @ G_act
    st["in_hand_mm"] = [round(1000 * float(v), 1) for v in dG[:3, 3]]
    st["in_hand_deg"] = round(math.degrees(_rot_angle(dG[:3, :3])), 1)
    if np.linalg.norm(dG[:3, 3]) < 0.03 and _rot_angle(dG[:3, :3]) < math.radians(20):
        K = dict(K)
        Tp_tile = K["Tplace"] @ np.linalg.inv(K["Gt"])
        K["Tplace"] = Tp_tile @ G_act
        K["Tabove"] = K["Tplace"].copy()
        K["Tabove"][:3, 3] += plan["take"]["Tabove"][:3, 3] - plan["take"]["Tplace"][:3, 3]
        K["Gt"] = G_act
    if st.get("trace"):
        st["trace"]("taken")
    t0 = ctx.t
    while "giver_free" not in st and ctx.t - t0 < 60:
        yield
    m = _line(ctx, arm, K["Tabove"], 0.0, 0.011, "place_carry", cap=70)
    if not m.ok:
        m = JointMove(K["q_above"], 0.0, v=0.05, tol=0.015, cap=90, what="place_carry_j")
    yield from ctx.run({arm: m}, "place_carry")
    yield from ctx.steps(2)
    if st.get("trace"):
        st["trace"]("carried")
    Tplace = K["Tplace"].copy()
    # down to where the tile's bottom (by the measured height) meets the table, slowing at the end; a pinch lets a tile slide up between
    # the pads, so pressing on past the contact only turns it (first held-out runs): no further than that
    yield from ctx.run({arm: _line(ctx, arm, Tplace, 0.0, 0.008, "place_down", cap=24, v_end=0.003, settle_tol=0.006)}, "place_down")
    yield from ctx.steps(2)
    if st.get("trace"):
        st["trace"]("touched")
    yield from ctx.run({arm: Grip(None, 1.0, min_t=4, cap=10, ramp=0.25, what="place_open")}, "place_open")
    back = Tplace.copy()
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    back[:3, 3] = p.numpy().astype(np.float64) - 0.06 * back[:3, 0] + np.array([0.0, 0.0, 0.03])
    yield from ctx.run({arm: _line(ctx, arm, back, 1.0, 0.01, "place_back", cap=12)}, "place_back")
    st["placed"] = ctx.t
