"""Folding a flat-lying long-sleeved top with two hands, as people do it (and as the published human demonstrations of this kind of task
do): the left hand lays the left cuff on the right chest, the right hand the right cuff on the left chest, then both hands take the
hem near its corners and fold the lower half over the upper half; then both hands let go and rise slowly. The way back to where they
started is each hand's straight joint line (go_start); the script's own check of the result looks from a stop on that way where the
head camera sees the folded cloth past both arms (look_stop), and the hands finish the way after it (skills.work_until_done, home_both).
The same moves redo a sleeve or the hem from points measured on the folded cloth (resleeve, refold_hem).

Everything comes from the garment estimate (_fold_clothes_see.Garment: its frame, cuffs, body box) and the joint readings. The numbers
below are the controller's own (speeds, heights, how far past the fold line to carry the hem so that it lies there after springing
back); they are not taken from any garment asset. Adapted from an earlier controller for the same motions.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .. import calib
from .. import skills as S
from ..cameras import robot_mask
from ..kin import hand_rot
from ..motion import Grip, JointMove, Line, Path, densify

TZ = calib.TABLE_Z


def _f(name, default):
    return float(os.environ.get(name, default))


V_MOVE = _f("RDSK_FOLD_V_MOVE", 0.14)  # rad per step for free joint moves
V_DOWN = _f("RDSK_FOLD_V_DOWN", 0.012)  # m per step, vertical
V_END = _f("RDSK_FOLD_V_END", 0.005)  # the last 1.5 cm down to the cloth
V_CARRY = _f("RDSK_FOLD_V_CARRY", 0.012)
GRASP_Z = TZ + calib.TIP + _f("RDSK_FOLD_TIP_GAP", 0.0015)  # TCP height for a pinch: fingertips 1.5 mm over the table
PRE_H = _f("RDSK_FOLD_PRE_H", 0.07)  # above a pinch point before going down
LIFT_H = _f("RDSK_FOLD_LIFT_H", 0.07)  # carry height of a cuff
RELEASE_H = _f("RDSK_FOLD_RELEASE_H", 0.025)  # a cuff is let go this high over the cloth (lower: the fingers drag it when they leave)
SETTLE = int(_f("RDSK_FOLD_SETTLE", 3))  # steps holding still with the fingers open before leaving the cloth
V_LEAVE = _f("RDSK_FOLD_V_LEAVE", 0.005)  # m per step for the first LEAVE_SLOW of the way up (cloth clings to the fingers)
LEAVE_SLOW = _f("RDSK_FOLD_LEAVE_SLOW", 0.03)
SLEEVE_LEAVE_H = _f("RDSK_FOLD_SLEEVE_LEAVE_H", 0.16)  # after a cuff: up this high before moving across (low, the forearm drags cloth)
CUFF_IN = _f("RDSK_FOLD_CUFF_IN", 0.02)  # pinch this far up the sleeve from its end
CUFF_DX = _f("RDSK_FOLD_CUFF_DX", 0.02)  # cuff target: this much nearer the centre line than the opposite chest ...
CUFF_DY = _f("RDSK_FOLD_CUFF_DY", 0.03)  # ... and this much lower (the hem fold later pushes cuffs towards the collar)
HEM_IN = _f("RDSK_FOLD_HEM_IN", 0.025)  # hem pinch: this far up from the hem edge (closer catches only the edge, farther one layer)
HEM_SIDE_IN = _f("RDSK_FOLD_HEM_SIDE_IN", 0.04)  # and this far in from the body's side
HEM_PAST = _f("RDSK_FOLD_HEM_PAST", 0.02)  # carry the pinched point this far past the top edge (the fold springs back a few cm)
ARC_RELEASE = _f("RDSK_FOLD_ARC_RELEASE", 0.95)  # share of the half circle done before letting go
ARC_STEP = _f("RDSK_FOLD_ARC_STEP", 0.012)
SLIDE_OUT = _f("RDSK_FOLD_SLIDE_OUT", 0.035)  # after letting the hem go the open fingers leave forward (past the edge), then up
SLIDE_UP = _f("RDSK_FOLD_SLIDE_UP", 0.015)
LEAVE_H = _f("RDSK_FOLD_LEAVE_H", 0.08)
TRANSIT_H = _f("RDSK_FOLD_TRANSIT_H", 0.16)  # the right hand crosses from the left chest to the hem this high
CLOSE_STEPS = int(_f("RDSK_FOLD_CLOSE_STEPS", 6))
OPEN_STEPS = int(_f("RDSK_FOLD_OPEN_STEPS", 4))


# ------------------------------------------------------------------------------------------------ small helpers


def _np(p):
    return np.asarray(p.cpu().numpy() if hasattr(p, "cpu") else p, dtype=np.float64)


LEANS = tuple(math.radians(t) for t in (0, 10, 20, 30, 40, 50, 60))  # how far the hand may lean away from its arm's base


def lean(arm, p, R0, t):
    """R0 with the approach (pointing down) tilted by t towards the direction away from the arm's base (a person reaching far over a
    table turns the wrist over the same way)."""
    if t == 0.0:
        return R0
    d = np.asarray(p[:2], dtype=np.float64) - np.asarray(calib.ARM_BASE_POS[arm][:2])
    d /= max(np.linalg.norm(d), 1e-9)
    k = np.array([d[1], -d[0], 0.0])  # rotating -z about k by +t moves it towards d
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Rk = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    return torch.tensor(Rk @ _np(R0), dtype=torch.float32)


def solve_down(ctx, arm, p, a, q_near, leans=LEANS):
    """IK for the hand down at p with the fingers closing along heading a (either way round: the one nearer q_near), leaning away
    from the base only as far as needed to reach. -> (q, R, ok)."""
    for t in leans:
        best = None
        for aa in (a, a + math.pi):
            R = lean(arm, p, hand_rot(aa), t)
            q, ok = ctx.arms.solve(arm, torch.tensor(p, dtype=torch.float32), R, q_near, seeds=32, iters=60)
            cost = float((q - q_near).abs().max()) + (0.0 if ok else 100.0)
            if best is None or cost < best[3]:
                best = (q, R, ok, cost)
        if best[2]:
            return best[0], best[1], True
    return best[0], best[1], False


def line_pts(p0, p1, v, v_end=None, end_len=0.0):
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    n = float(np.linalg.norm(p1 - p0))
    s, out = 0.0, []
    v_end = v_end or v
    while s < n - 1e-9:
        s += v_end if n - s <= end_len else v
        out.append(p0 + (p1 - p0) * min(1.0, s / max(n, 1e-9)))
    return out or [p1]


def follow(ctx, arm, q0, pts, R0, t0=0.0, max_dt=math.radians(4)):
    """IK along Cartesian points, each from the previous solution. The hand keeps R0 leaned by t (away from the base); t only grows,
    by at most max_dt per point, and only when the point cannot be reached with less. -> (joint traj, final R, final t, ok)."""
    q, ok, traj, t = torch.as_tensor(q0, dtype=torch.float32), True, [], t0
    R = lean(arm, pts[0], R0, t) if pts else R0
    for p in pts:
        pt = torch.tensor(p, dtype=torch.float32)
        got = None
        for t_try in [t] + [tt for tt in LEANS if tt > t]:
            R_try = lean(arm, p, R0, t_try)
            q_try, good = ctx.arms.follow(arm, pt, R_try, q)
            if good:
                got = (q_try, R_try, t_try)
                break
        if got is None:
            ok = False
            got = (ctx.arms.follow(arm, pt, R, q)[0], R, t)
        q_new, R_new, t_new = got
        if t_new > t + max_dt:  # lean in gradually: put in-between points so the wrist turns at most max_dt per step
            n = int(math.ceil((t_new - t) / max_dt))
            for k in range(1, n):
                tk = t + (t_new - t) * k / n
                q, _ = ctx.arms.follow(arm, pt, lean(arm, p, R0, tk), q)
                traj.append(q)
        q, R, t = q_new, R_new, t_new
        traj.append(q)
    try:
        traj = densify(q0, traj, 0.1)
    except ValueError:
        ok = False
    return traj, R, t, ok


def follow_pts(ctx, arm, pts, R0, grip, what, cap=12, t0=0.0):
    """Follow Cartesian points (one per step) from the arm's current joints. -> (final R, final lean)."""
    traj, R, t, ok = follow(ctx, arm, ctx.q[arm], pts, R0, t0)
    if not ok:
        ctx.note("ik_partial", arm, what)
    if t > 0:
        ctx.note("lean", what, round(math.degrees(t), 0))
    yield from ctx.run({arm: Path(traj, grip, settle_tol=0.02, cap=cap, what=what)}, what)
    return R, t


def _heading_of(R):
    """Heading of the closing axis (R's second column) in the table plane."""
    u = _np(R)[:, 1]
    return math.atan2(u[1], u[0])


def _lean_of(arm, p, R0, R):
    """The lean t with lean(arm, p, R0, t) == R (from LEANS)."""
    R = _np(R)
    return min(LEANS, key=lambda t: float(np.abs(_np(lean(arm, p, R0, t)) - R).sum()))


def wait_flag(ctx, name, cap=400):
    flags = ctx.mem.setdefault("fold_flags", set())
    yield from S.wait_until(ctx, lambda: name in flags, max_steps=cap)


def flag(ctx, name):
    ctx.mem.setdefault("fold_flags", set()).add(name)


def tcp(ctx, arm):
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    return _np(p)


# ------------------------------------------------------------------------------------------------ one-arm moves (generators)


def pinch(ctx, arm, xy, a, what, sync=None):
    """Above xy, (wait for sync flag,) straight down until the fingertips are just over the table, close. -> R used."""
    top = np.array([xy[0], xy[1], GRASP_Z + PRE_H])
    bot = np.array([xy[0], xy[1], GRASP_Z])
    q_top, R, ok = solve_down(ctx, arm, top, a, ctx.q[arm])
    if not ok:
        ctx.note("noik", what, np.round(top, 3).tolist())
    R0 = hand_rot(_heading_of(R))
    yield from ctx.run({arm: JointMove(q_top, 1.0, v=V_MOVE, tol=0.02, cap=80, what=what + "_pre")}, what + "_pre")
    flag(ctx, what + "_pre")
    if sync:
        yield from wait_flag(ctx, sync)
    R, t = yield from follow_pts(ctx, arm, line_pts(tcp(ctx, arm), bot, V_DOWN, V_END, 0.015), R0, 1.0, what + "_down", t0=_lean_of(arm, top, R0, R))
    flag(ctx, what + "_down")
    yield from ctx.run({arm: Grip(None, 0.0, min_t=CLOSE_STEPS, cap=CLOSE_STEPS + 8, ramp=0.34, what=what + "_close")}, what + "_close")
    flag(ctx, what + "_close")
    ctx.note("pinched", what, round(float(ctx.grip[arm]), 3))
    return R0, t


def let_go(ctx, arm, R0, t, what, up_to, forward=None):
    """Open, hold still a moment, then leave the cloth: either slide the open fingers forward (past a folded edge) and rise, or draw
    them out along their own length first (a leaning hand lifted straight up hooks the cloth with its fingertips and carries it off:
    held-out s101, two right cuffs dragged back 13-15 cm), slowly, then rise to z = up_to."""
    yield from ctx.run({arm: Grip(None, 1.0, min_t=OPEN_STEPS + SETTLE, cap=OPEN_STEPS + SETTLE + 10, ramp=0.5, what=what + "_open")}, what + "_open")
    p = tcp(ctx, arm)
    pts = []
    if forward is not None:
        out = p + np.array([forward[0], forward[1], SLIDE_UP])
        pts += line_pts(p, out, 0.006)
        p = out
        slow = p + np.array([0.0, 0.0, LEAVE_SLOW])
    else:
        approach = _np(lean(arm, p, R0, t))[:, 0]  # the fingers' direction (down, leaning)
        slow = p - LEAVE_SLOW * approach
    pts += line_pts(p, slow, V_LEAVE)
    if up_to > slow[2]:
        pts += line_pts(slow, np.array([slow[0], slow[1], up_to]), V_DOWN)
    yield from follow_pts(ctx, arm, pts, R0, 1.0, what + "_leave", t0=t)
    flag(ctx, what + "_leave")


def go_start(ctx, arm, what):
    yield from ctx.run({arm: JointMove(ctx.q_start[arm], 1.0, v=V_MOVE, tol=0.02, cap=80, what=what)}, what)
    flag(ctx, what)


def transit_high(ctx, arm, xy, a, what):
    q, R, ok = solve_down(ctx, arm, np.array([xy[0], xy[1], GRASP_Z + TRANSIT_H]), a, ctx.q[arm])
    if ok:
        yield from ctx.run({arm: JointMove(q, 1.0, v=V_MOVE, tol=0.03, cap=60, what=what)}, what)
    else:
        ctx.note("noik", what)


# ------------------------------------------------------------------------------------------------ the plan


def heading(v):
    return math.atan2(v[1], v[0])


def plan(g):
    """Pinch points, targets and finger headings from the garment estimate. -> dict per arm."""
    ex, ey, b = g.ex, g.ey, g.box
    out = {}
    hem_target_v = b["v_top"] + HEM_PAST  # the pinched hem point goes past the top edge (the fold springs back)
    for arm, side, other, sgn in ((0, "left", "right", -1.0), (1, "right", "left", 1.0)):
        cuff = np.asarray(g.kp[f"{side}_sleeve"])
        join = np.asarray(g.kp.get(f"{side}_sleeve_join", g.centre))
        along = join - cuff
        along /= max(np.linalg.norm(along), 1e-6)
        cuff_pinch = cuff + CUFF_IN * along
        chest = np.asarray(g.kp[f"{other}_chest"])  # the opposite chest
        cuff_to = chest + sgn * CUFF_DX * ex - CUFF_DY * ey  # nearer the centre line (the left cuff goes to the right: -sgn ... )
        d = cuff_to - join
        cuff_to_pinch = cuff_to - CUFF_IN * d / max(np.linalg.norm(d), 1e-6)
        corner_u = b["hem_l"] if arm == 0 else b["hem_r"]
        hem_u = corner_u - sgn * HEM_SIDE_IN
        hem_pinch = g.to_env([hem_u, b["hem_v"] + HEM_IN])
        hem_to = g.to_env([hem_u, hem_target_v])
        out[arm] = {"cuff_pinch": cuff_pinch, "cuff_a": heading(along) + math.pi / 2, "cuff_to": cuff_to_pinch,
                    "hem_pinch": hem_pinch, "hem_to": hem_to, "hem_a": heading(ey)}
    return out


def hem_arc_pts(p0, p1, n):
    """Half circle in the vertical plane from p0 over to p1 (its diameter), cut at ARC_RELEASE; n points."""
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    mid = 0.5 * (p0 + p1)
    r = 0.5 * float(np.linalg.norm(p1[:2] - p0[:2]))
    u = (p1[:2] - p0[:2]) / max(2 * r, 1e-6)
    pts = []
    for k in range(1, n + 1):
        th = math.pi * ARC_RELEASE * k / n
        xy = mid[:2] - r * math.cos(th) * u
        pts.append(np.array([xy[0], xy[1], GRASP_Z + r * math.sin(th) + 0.01 * k / n]))
    return pts


def sleeve_part(ctx, arm, cuff_pinch, cuff_a, cuff_to, tag="", wait_left=False):
    """One cuff: pinch it, carry it over (high enough to clear the cloth) to cuff_to and let it go there."""
    side = "left" if arm == 0 else "right"
    R0, t = yield from pinch(ctx, arm, cuff_pinch, cuff_a, f"{tag}{side}_cuff")
    if wait_left:
        yield from wait_flag(ctx, f"{tag}left_cuff_leave")
    here = tcp(ctx, arm)
    up = np.array([here[0], here[1], GRASP_Z + LIFT_H])
    over = np.array([cuff_to[0], cuff_to[1], GRASP_Z + LIFT_H])
    rel = np.array([cuff_to[0], cuff_to[1], GRASP_Z + RELEASE_H])
    _, t = yield from follow_pts(ctx, arm, line_pts(here, up, V_DOWN) + line_pts(up, over, V_CARRY) + line_pts(over, rel, V_DOWN), R0, 0.0,
                                 f"{tag}{side}_cuff_carry", t0=t)
    yield from let_go(ctx, arm, R0, t, f"{tag}{side}_cuff", GRASP_Z + SLEEVE_LEAVE_H)


def hem_part(ctx, arm, p, ey, n_arc, tag=""):
    """One hand's share of the hem fold (the other hand does its share at the same time; they meet at flags named with tag)."""
    side, other = ("left", "right") if arm == 0 else ("right", "left")
    R0, t = yield from pinch(ctx, arm, p["hem_pinch"], p["hem_a"], f"{tag}{side}_hem", sync=f"{tag}{other}_hem_pre")
    yield from wait_flag(ctx, f"{tag}{other}_hem_close")
    bot = tcp(ctx, arm)
    pts = hem_arc_pts(bot, np.array([p["hem_to"][0], p["hem_to"][1], GRASP_Z]), n_arc)
    _, t = yield from follow_pts(ctx, arm, pts, R0, 0.0, f"{tag}{side}_fold", cap=6, t0=t)
    flag(ctx, f"{tag}{side}_fold")
    yield from wait_flag(ctx, f"{tag}{other}_fold", cap=20)
    yield from let_go(ctx, arm, R0, t, f"{tag}{side}_fold", pts[-1][2] + SLIDE_UP + LEAVE_H, forward=SLIDE_OUT * ey)


def arm_script(ctx, arm, P, ey, n_arc):
    """Everything one arm does, in order; the two arms meet at flags."""
    side = "left" if arm == 0 else "right"
    p = P[arm]
    # 1-2. the sleeves: the left one first; the right hand takes its cuff meanwhile and waits for the left hand to be out of the way
    yield from sleeve_part(ctx, arm, p["cuff_pinch"], p["cuff_a"], p["cuff_to"], wait_left=arm == 1)
    # 3. the hem, both hands together
    if arm == 0:
        yield from go_start(ctx, arm, "left_park")  # out of the right arm's way while it lays its sleeve
        yield from wait_flag(ctx, "right_cuff_leave")
    else:
        yield from transit_high(ctx, arm, p["hem_pinch"], p["hem_a"], "right_transit")
    yield from hem_part(ctx, arm, p, ey, n_arc)
    # 4. the hand stays where it left the cloth; the script's check takes both hands part of their way home to look (look_stop)
    flag(ctx, f"{side}_folded")


def fold(ctx, g):
    """Both arms through the whole fold (sleeves, then hem), ending where each hand left the cloth."""
    P = plan(g)
    ctx.mem["fold_flags"] = set()
    d = max(float(np.linalg.norm(P[a]["hem_to"] - P[a]["hem_pinch"])) for a in (0, 1))
    n_arc = max(10, int(math.ceil(math.pi * ARC_RELEASE * 0.5 * d / ARC_STEP)))
    ctx.note("plan", {a: {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else round(float(v), 3)) for k, v in P[a].items()} for a in (0, 1)}, "n_arc", n_arc)
    yield from ctx.parallel(arm_script(ctx, 0, P, g.ey, n_arc), arm_script(ctx, 1, P, g.ey, n_arc))


# [src:hand-set] the stops tried on the way home, as shares of each hand's straight joint line from where it is to where it started;
#   the check looks from the first one at which the head camera sees the folded cloth past both arms; the last is well short of the end
LOOK_FRACS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def look_stop(ctx, pts, min_share=0.8):
    """The first stop on both hands' way home (go_start's straight joint lines, from where they are now) from which the head camera
    would see the places pts (N, 3) past both arms: the robot model's self-mask at that stop, the same test as skills.head_sees
    (min_share as there). -> (share of the way, q (2, 6)), or (None, None) when the arms would hide them at every stop."""
    q0 = ctx.q.clone()
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if not len(pts):
        return None, None
    cam = ctx.head
    u, v, d = cam.project(pts)
    ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
    inside = (d > 0.05) & (ui >= 0) & (ui < cam.W) & (vi >= 0) & (vi < cam.H)
    for f in LOOK_FRACS:
        q = q0 + f * (ctx.q_start - q0)
        rm = robot_mask(cam, ctx.arms, q)
        free = inside.copy()
        free[free] = ~rm[vi[free], ui[free]]
        if float(free.mean()) >= min_share:
            return f, q
    return None, None


def toward_start(ctx, q, what="look_stop"):
    """Both hands, fingers open, to q: a stop on their way home (the same straight joint lines go_start follows)."""
    def one(arm):
        yield from ctx.run({arm: JointMove(q[arm], 1.0, v=V_MOVE, tol=0.02, cap=80, what=what)}, what)

    yield from ctx.parallel(one(0), one(1))


def home_both(ctx):
    """The reset after the check: both hands back to where they started, each along its own straight joint line, at the same time."""
    yield from ctx.parallel(go_start(ctx, 0, "left_home"), go_start(ctx, 1, "right_home"))


def resleeve(ctx, arm, cuff_pinch, cuff_a, cuff_to, tag):
    """Redo one sleeve from a point measured on the cloth now (the end of the cloth sticking out on that side): lay it on cuff_to,
    then wait at the observation pose. The other hand waits at the observation pose too."""
    yield from S.retreat(ctx, 1 - arm)
    yield from sleeve_part(ctx, arm, cuff_pinch, cuff_a, cuff_to, tag=tag)
    yield from S.retreat(ctx, arm)


def refold_hem(ctx, P, ey, tag):
    """Redo the hem fold from pinch points measured on the cloth now (P[arm]['hem_pinch'] / 'hem_to' / 'hem_a', as plan() gives them),
    both hands together; then both wait at the observation pose."""
    d = max(float(np.linalg.norm(P[a]["hem_to"] - P[a]["hem_pinch"])) for a in (0, 1))
    n_arc = max(10, int(math.ceil(math.pi * ARC_RELEASE * 0.5 * d / ARC_STEP)))
    ctx.note("refold hem", {a: {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else round(float(v), 3)) for k, v in P[a].items()} for a in (0, 1)}, "n_arc", n_arc)

    def one(arm):
        yield from hem_part(ctx, arm, P[arm], ey, n_arc, tag=tag)
        yield from S.retreat(ctx, arm)

    yield from ctx.parallel(one(0), one(1))
