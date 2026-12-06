"""Pick a flat piece and put it down upright on a spot (helper of the solve_equation script).

Grasps come from the piece's outline with the library's flat_grips.flat_grasps (fingers meeting two edges squarely, pinched low, 3 mm
above the table: a thin, slippery piece squeezed on a slanted or round edge, or high up on its rounded side, squirts out or slips; the
V1R antipodal grasps at half the piece's height dropped 19 of 120 official episodes). The moves are flat.plan_move with those
candidates. pick / place / the hand-off between the hands are adapted from the arrange_largest_number port (same toy pieces): carry
while turning, straight down, let go, rise; a drop on the way is noticed; a piece one hand cannot take all the way is put down
between the hands and the other hand takes it on.
"""

from __future__ import annotations

import math

import numpy as np

from .. import calib, flat
from .. import flat_grips as FG
from .. import grasp as G
from .. import planar as PL
from .. import skills as S
from ..motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move

GRIP_Z = 0.003  # fingertips this far above the table: flat pieces are pinched low on their sides
TILTS = (0.0, 15.0, -15.0, 30.0, -30.0)  # hand leans tried (same lean at both ends); a hand-off comes before steeper leans
STEEP = (45.0, -45.0)  # last resort when no hand-off spot works either (held-out: grasps at 45 deg slipped)


def tcp(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64), R


def go(ctx, moves, name, v=0.2, cap=60):
    """Joint moves for one or both arms {arm: q} at once (through the observation pose if the straight path is not clear)."""
    ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], q, float(ctx.tg[a]), via=ctx.shell.q_wide[a], v=v, tol=0.012, cap=cap, what=name)
          for a, q in moves.items()}
    yield from ctx.run(ms, name)
    yield from ctx.steps(1)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def place_T(raster, up_deg, dest_xy, row_ang):
    """The planar motion that turns the piece upright to the row (its up to the row's 'up', heading row_ang from +y) about the centre of
    its upright box and puts that centre on dest_xy (planar.register convention)."""
    th = wrap(row_ang - math.radians(up_deg))
    c = FG.box_centre(raster, up_deg)
    d = np.asarray(dest_xy, dtype=np.float64)
    return {"theta": th, "t": d - c, "c": c, "centre": d, "iou": 1.0}


def cands_for(raster, h, up_deg, others):
    """Grasps from the outline (fingers squarely on two edges, pinched low); along the piece's up axis when nothing is square."""
    est = flat.estimate_from(raster, h)
    cands = FG.flat_grasps(raster, up_deg, others, grip_z=GRIP_Z)
    if not cands:
        cands = FG.grasps_along(est, math.radians(90.0 + up_deg))
        for g in cands:
            g.pos = g.pos.copy()
            g.pos[2] = calib.TABLE_Z + GRIP_Z + G.TIP
            g.zt = GRIP_Z
    return est, cands


def plan(arms, q_arm, arm, raster, h, up_deg, dest_xy, row_ang, release_gap, others, tilts=TILTS):
    """flat.plan_move with the outline's square grasps. -> (options, T)."""
    est, cands = cands_for(raster, h, up_deg, others)
    T = place_T(raster, up_deg, dest_xy, row_ang)
    opts = flat.plan_move(arms, q_arm, arm, est, math.radians(90.0 + up_deg), T, release_gap=release_gap, lift=0.05, carry_dz=0.05, pre_d=0.07, n=8,
                          tilts_deg=tilts, cands=cands)
    return opts, T


def _line_or_joint(ctx, arm, p1, R1, grip, v, lim, what, R0=None, eased=False, v_end=None, end_len=0.015, cap=200):
    """A Cartesian line from the hand's pose now (turning to R1); if the IK cannot follow it, a joint move to a solution there."""
    arms = ctx.arms
    p0, Rn = tcp(ctx, arm)
    m = Line(arms, arm, ctx.q[arm], p0, p1, Rn if R0 is None else R0, grip, v=v, R1=R1, lim=lim, eased=eased, v_end=v_end, end_len=end_len, cap=cap, what=what)
    if not m.ok:
        q, ok = arms.solve(arm, p1, R1, ctx.q[arm], seeds=24, iters=60)
        ctx.note("line failed", what, "joint move" if ok else "no IK")
        m = JointMove(q, grip, v=0.1, tol=0.015, cap=90, what=what + "_joint")
    yield from ctx.run({arm: m}, what)


def clear_other(ctx, arm, o):
    """Move the other hand out of the way when it is near any pose of this move (to its start pose or the observation pose)."""
    other = 1 - arm
    poses = [o["q_pre"], o["q"], o["q_up"], o["q_above"], o["q_place"]]
    if min(flat.gap_to_many(ctx.arms, arm, p, [ctx.q[other]]) for p in poses + [ctx.q[arm]]) >= 0.06:
        return
    best = max((ctx.q_start[other], ctx.shell.q_wide[other]), key=lambda qo: min(flat.gap_to_many(ctx.arms, arm, p, [qo]) for p in poses))
    yield from go(ctx, {other: best}, "make_room")


def pick(ctx, arm, o):
    """Pre-grasp, straight down, close fully, lift. -> gripper reading, or None (missed / slipped: the hand is open and back up)."""
    arms = ctx.arms
    oc = G.open_cmd(o["g"].half)
    yield from ctx.run({arm: safe_joint_move(arms, arm, ctx.q[arm], o["q_pre"], oc, via=ctx.shell.q_wide[arm], v=0.2, tol=0.02, cap=70, what="to_pre")}, "to_pre")
    yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], o["pre"], o["pos"], o["R"], oc, o["q"], v=0.014, lim=0.08, v_end=0.006, end_len=0.02,
                                          settle_tol=0.01, cap=40, what="down")}, "down")
    ctx.note("grasp", arm, {"cw": round(o["g"].cw, 4), "half": round(o["g"].half, 4), "kind": o["g"].kind, "contact": o["g"].info.get("contact_mm"),
                            "ang": round(math.degrees(o["g"].ang), 1), "tilt": round(math.degrees(o["tilt"]), 1)})
    yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.3, what="close")}, "close")
    yield from ctx.run({arm: Hold(None, 0.0, n=2, what="squeeze")}, "squeeze")
    why = "missed" if float(ctx.grip[arm]) < S.SLIP_READ else None
    if why is None:
        why = yield from ctx.run({arm: line_or_move(arms, arm, ctx.q[arm], o["pos"], o["up"], o["R"], 0.0, o["q_up"], v=0.016, lim=0.06, cap=60, what="lift")},
                                 "lift", until=lambda: "slipped" if float(ctx.grip[arm]) < S.SLIP_READ else None)
    if why:
        ctx.note("pick", arm, why, round(float(ctx.grip[arm]), 3))
        p, R = tcp(ctx, arm)
        yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.06]), R, 1.0, 0.014, cap=14, what="up")}, "up")
        return None
    ctx.note("pick", arm, "holding", round(float(ctx.grip[arm]), 3))
    return float(ctx.grip[arm])


def place(ctx, arm, o):
    """Carry over the place while turning (o['turn'], the way the IK can follow), straight down, let go, rise, open. -> False if the
    piece fell out on the way."""
    p0, _ = tcp(ctx, arm)
    turn = o.get("turn", 0.0)
    m, ok = flat.turn_lines(ctx.arms, arm, ctx.q[arm], p0, o["pabove"], o["R"], turn, v=0.024, lim=0.15)
    if not ok:
        other = turn - math.copysign(2 * math.pi, turn or 1.0)
        m, ok = flat.turn_lines(ctx.arms, arm, ctx.q[arm], p0, o["pabove"], o["R"], other, v=0.024, lim=0.15)
    if ok:
        why = yield from ctx.run({arm: m}, "carry", until=lambda: "dropped" if float(ctx.grip[arm]) < S.SLIP_READ else None)
        if why:
            ctx.note("place", arm, "dropped while carrying")
            yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=6, ramp=0.5, what="open")}, "open")
            return False
    else:
        yield from _line_or_joint(ctx, arm, o["pabove"], o["Rp"], 0.0, v=0.02, lim=0.10, what="carry", eased=True)
    yield from _line_or_joint(ctx, arm, o["ppos"], o["Rp"], 0.0, v=0.014, lim=0.06, what="lower", R0=o["Rp"], v_end=0.005, end_len=0.015, cap=60)
    yield from ctx.run({arm: Hold(None, 0.0, n=2, what="settle")}, "settle")
    rel = G.open_cmd(0.5 * o["g"].cw + 0.012)  # just enough to let go: a full opening could touch the neighbouring pieces
    yield from ctx.run({arm: Grip(None, rel, min_t=2, cap=10, ramp=0.3, what="let_go")}, "let_go")
    yield from ctx.steps(1)
    p, R = tcp(ctx, arm)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, p + np.array([0.0, 0.0, 0.06]), R, rel, 0.018, cap=12, what="rise")}, "rise")
    yield from ctx.run({arm: Grip(None, 1.0, min_t=1, cap=5, ramp=0.5, what="open")}, "open")
    return True


def do(ctx, arm, o):
    """Clear the other hand if needed, pick, carry and put down. -> 'placed', 'missed' or 'dropped'."""
    yield from clear_other(ctx, arm, o)
    r = yield from pick(ctx, arm, o)
    if r is None:
        return "missed"
    ok = yield from place(ctx, arm, o)
    return "placed" if ok else "dropped"


def moved(raster, T):
    """The outline after the planar motion T (where the piece lies after a hand-off)."""
    return PL.move_raster(raster, T)


def free_spots(taken_xy):
    return FG.free_spots(taken_xy)
