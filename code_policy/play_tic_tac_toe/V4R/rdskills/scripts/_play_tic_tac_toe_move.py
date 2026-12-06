"""Turn-based board game helpers for the tic-tac-toe script: the 3 x 3 game logic (pure) and one pick-and-place of a flat game piece
from the table onto a point of a raised surface, for one arm.

The hand copies the posture of the official human demonstration of this kind of game (pieces taken from above): the approach leans
LEAN from straight down towards a horizontal heading pointing away from the arm's base (left arm ~60 deg, right arm ~120 deg), the
closing axis horizontal and square to it, and the same hand rotation from grasp to release, so the flat piece stays flat in the fingers.
Motion and posture adapted from an earlier mesh-based expert; the heights here come from measurements (table calibration, the measured
board top, the measured piece height and width) and from the grasp height chosen by exploration runs (GRASP_TIP), none from an object
model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from .. import calib
from ..kin import frame_from_axes
from ..motion import Grip, JointMove, Line, safe_joint_move

TZ = calib.TABLE_Z
LEAN = math.radians(30.0)
HEADINGS = {0: (60.0, 45.0, 75.0, 30.0, 90.0, 105.0), 1: (120.0, 135.0, 105.0, 150.0, 90.0, 75.0)}  # deg, the demonstration's first
# [src:rl] fingertips above the supporting surface when closing on a flat piece (the leaning finger's low corner is ~4 mm lower):
# development runs with one grasp height per game, 3-12 mm (29 games, held-out layouts 160-169 and 180-199): 3-7 mm 15 of 15 games
# won, 0 misses or drops in 76 grasps; 8-9 mm 4 of 6; 10-12 mm 0 of 8. The middle of the clean range (fix_o2 STATUS, play_tic_tac_toe)
GRASP_TIP = 0.005
PRE_DZ = 0.06  # start of the straight descent above the grasp
CLEAR_MARGIN = 0.035  # [src:hand-set] fingertips this far above the tops of the pieces on the board while carrying
CARRY_MIN = 0.045  # [src:hand-set] carry height above the board top (fingertips) while the pieces' height is not measured
RELEASE_GAP = 0.003  # piece bottom above the board top when the fingers open
V_JOINT, V_DOWN, V_CARRY, V_UP = 0.13, 0.011, 0.013, 0.013


# ------------------------------------------------------------------------------------------------------------ game logic (pure)

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def winner(board):
    """board: 9 values in {+1 (us), -1 (them), 0}. -> +1, -1 or 0."""
    for a, b, c in LINES:
        s = board[a] + board[b] + board[c]
        if s == 3:
            return 1
        if s == -3:
            return -1
    return 0


_MEMO = {}


def _negamax(board, side):
    """Value of the position for `side` to move (+1 win, 0 draw, -1 loss), perfect play by both."""
    key = (tuple(board), side)
    if key in _MEMO:
        return _MEMO[key]
    w = winner(board)
    if w != 0:
        v = w * side
    elif all(board):
        v = 0
    else:
        v = -2
        for c in range(9):
            if board[c] == 0:
                board[c] = side
                v = max(v, -_negamax(board, -side))
                board[c] = 0
    _MEMO[key] = v
    return v


def best_cells(board):
    """Empty cells ranked for us (+1) to play: by the game value (perfect play), then a quick win / block, then centre > corners > edges.
    -> [(cell, value)] best first."""
    out = []
    for c in range(9):
        if board[c] != 0:
            continue
        b = list(board)
        b[c] = 1
        val = 1 if winner(b) == 1 else -_negamax(b, -1)
        block = 0
        b[c] = -1
        if winner(b) == -1:
            block = 1
        shape = 0 if c == 4 else (1 if c in (0, 2, 6, 8) else 2)
        out.append((c, val, block, shape))
    out.sort(key=lambda o: (-o[1], -o[2], o[3]))
    return [(c, v) for c, v, _, _ in out]


# ------------------------------------------------------------------------------------------------------------ the pick and place


def lean_rot(heading_rad, lean=LEAN):
    """Hand frame: approach (link6 x) leaning `lean` from straight down towards `heading`, closing axis horizontal and square to it."""
    a = np.array([math.sin(lean) * math.cos(heading_rad), math.sin(lean) * math.sin(heading_rad), -math.cos(lean)])
    u = np.array([-math.sin(heading_rad), math.cos(heading_rad), 0.0])
    return frame_from_axes(a, u)


def tcp_for_tip(tip, R):
    R = R.numpy() if hasattr(R, "numpy") else np.asarray(R)
    return np.asarray(tip, dtype=np.float64) - calib.TIP * R[:, 0].astype(np.float64)


@dataclass
class MovePlan:
    arm: int
    heading: float
    R: torch.Tensor
    src: np.ndarray  # fingertip point at the grasp
    pre: np.ndarray
    up: np.ndarray
    above: np.ndarray
    dst: np.ndarray  # fingertip point at the release
    q_pre: torch.Tensor
    q_above: torch.Tensor
    cost: float
    info: dict
    R_dst: torch.Tensor | None = None  # the hand's rotation at the release (None: the same as at the grasp)


def carry_clear(piece_h):
    """Fingertip height above the board top while carrying: over the measured tops of the pieces already on the board."""
    return CARRY_MIN if piece_h is None else piece_h + CLEAR_MARGIN


def plan_move(arms, arm, q_now, src_xy, dst_xy, board_top, grasp_tip=GRASP_TIP, headings=None, src_z=TZ, piece_h=None):
    """IK for the whole pick-and-place with one arm: joint move to above the piece, straight down, (close), straight up to the carry
    height, straight across to above the target (the hand may turn about the vertical on the way: a flat piece stays flat), straight
    down. Tries the headings in order (the same heading at both ends first), keeps the first plan that works all the way with the
    arm's body clear of the table. src_z: the surface the piece lies on (the table, or the board when a piece is put right).
    piece_h: the pieces' measured height (None: not measured). -> MovePlan or None. CPU job."""
    src = np.array([src_xy[0], src_xy[1], src_z + grasp_tip])
    pre = src + np.array([0.0, 0.0, PRE_DZ])
    carry = max(board_top + carry_clear(piece_h), pre[2])
    up = np.array([src[0], src[1], carry])
    dst = np.array([dst_xy[0], dst_xy[1], board_top + RELEASE_GAP + grasp_tip])
    above = np.array([dst[0], dst[1], carry])
    qn = torch.as_tensor(q_now, dtype=torch.float32)
    hds = list(headings or HEADINGS[arm])
    pairs = [(h, h) for h in hds] + [(h1, h2) for h1 in hds for h2 in hds if h1 != h2 and abs(h1 - h2) <= 60.0]
    firsts = {}
    for h1, h2 in pairs:
        R = lean_rot(math.radians(h1))
        R2 = lean_rot(math.radians(h2))
        if h1 not in firsts:
            tcp = lambda p, RR=R: torch.tensor(tcp_for_tip(p, RR), dtype=torch.float32)  # noqa: E731
            q_pre, ok = arms.solve(arm, tcp(pre), R, qn, seeds=32, iters=60)
            q_up = None
            if ok:
                q_g, ok = arms.follow(arm, tcp(src), R, q_pre, iters=60)
            if ok:
                q_up, ok = arms.follow(arm, tcp(up), R, q_g, iters=60)
            firsts[h1] = (q_pre, q_up) if ok else None
        if firsts[h1] is None:
            continue
        q_pre, q_up = firsts[h1]
        tcp2 = lambda p, RR=R2: torch.tensor(tcp_for_tip(p, RR), dtype=torch.float32)  # noqa: E731
        q_ab, ok = arms.solve(arm, tcp2(above), R2, q_up, seeds=24, iters=60)
        if not ok or float((q_ab - q_up).abs().max()) > 1.2:  # another IK branch for the carry: the line would swing the wrist
            continue
        q_d, ok = arms.follow(arm, tcp2(dst), R2, q_ab, iters=60)
        if not ok:
            continue
        Q = torch.stack((q_pre, q_up, q_ab))  # the free-space poses (at the grasp and the release the fingertips are meant to be low)
        if not bool(arms.clear(arm, Q, table_margin=0.005, static=True).all()):
            continue
        cost = float((q_pre - qn).abs().max()) + float(np.linalg.norm(above[:2] - up[:2])) * 3.0
        return MovePlan(arm, h1, R, src, pre, up, above, dst, q_pre, q_ab, cost, {"heading": h1, "heading_dst": h2}, R2)
    return None


def _p(ctx, arm):
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64)


def _line(ctx, arm, tip, R, grip, v, v_end=None, end_len=0.015, settle=0.012, cap=40, eased=False, what="line", R1=None):
    """Straight to the fingertip point `tip`; with R1 the hand turns from R to R1 on the way (it ends at R1)."""
    p0, R0 = ctx.arms.fk(arm, ctx.q[arm])
    R_end = R if R1 is None else R1
    return Line(ctx.arms, arm, ctx.q[arm], p0.numpy().astype(np.float64), tcp_for_tip(tip, R_end), R0 if R1 is not None else R, grip, v=v,
                R1=R1, v_end=v_end, end_len=end_len, settle_tol=settle, cap=cap, eased=eased, what=what)


def clear_opening(piece_width):
    # [src:hand-set] leave a centimetre on either side of the visually measured rim.
    return calib.open_cmd(0.5 * piece_width + 0.01)


def run_move(ctx, plan: MovePlan, piece_width, q_home, open_pre=1.0):
    """Execute a MovePlan: -> 'placed' | 'missed' (nothing between the fingers after closing; the hand is back up, open) |
    'dropped' (the piece left the fingers on the way; the hand opens where it is) | 'ik' (a line could not be followed).
    open_pre: the opening on the way down to the piece (less than full between neighbours on the board)."""
    a, R = plan.arm, plan.R
    full = calib.reading_for(piece_width)  # what the reading should be with the piece across the pads
    miss_below = 0.5 * full
    yield from ctx.run({a: safe_joint_move(ctx.arms, a, ctx.q[a], plan.q_pre, open_pre, via=ctx.shell.q_wide[a], v=V_JOINT, tol=0.02, cap=90, what="to_pre")}, "to_pre")
    m = _line(ctx, a, plan.src, R, open_pre, V_DOWN, v_end=0.004, settle=0.008, cap=30, what="down")
    if not m.ok:
        return "ik"
    yield from ctx.run({a: m}, "down")
    yield from ctx.run({a: Grip(None, 0.0, min_t=6, cap=16, ramp=0.12, what="close")}, "close")
    r = float(ctx.grip[a])
    ctx.note("grasp reading", round(r, 3), "expected", round(full, 3))
    if r < miss_below:
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.3, what="open")}, "open")
        yield from ctx.run({a: _line(ctx, a, plan.pre, R, 1.0, V_UP, settle=0.03, cap=20, what="miss_up")}, "miss_up")
        return "missed"

    def slipped():
        return "slipped" if float(ctx.grip[a]) < miss_below else None

    R2 = plan.R_dst if plan.R_dst is not None else R
    for tip, v, what, kw in ((plan.up, V_DOWN, "lift", {}), (plan.above, V_CARRY, "carry", {"eased": True, "cap": 60, "R1": R2}),
                             (plan.dst, V_DOWN, "place_down", {"v_end": 0.003, "end_len": 0.02, "settle": 0.006, "Ra": R2})):
        Ra = kw.pop("Ra", R)
        R1 = kw.pop("R1", None)
        m = _line(ctx, a, tip, Ra, 0.0, v, what=what, R1=R1 if R1 is not R else None, **kw)
        if not m.ok:
            ctx.note("line not followed", what)
            m = JointMove(plan.q_above if what == "carry" else m.goal_q, 0.0, v=0.05, tol=0.015, cap=90, what=what + "_joint")
        why = yield from ctx.run({a: m}, what, until=slipped)
        if why:
            ctx.note("piece dropped during", what, round(float(ctx.grip[a]), 3))
            yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="open")}, "open")
            return "dropped"
    rel = clear_opening(piece_width)
    p = _p(ctx, a)
    ctx.note("at release", [round(float(x), 4) for x in p], round(float(ctx.grip[a]), 3))
    yield from ctx.run({a: Grip(None, rel, min_t=4, cap=10, ramp=0.25, what="release")}, "release")
    yield from ctx.run({a: _line(ctx, a, plan.dst + np.array([0.0, 0.0, 0.05]), R2, rel, V_UP, settle=0.03, cap=20, what="up")}, "up")
    yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=6, ramp=0.4, what="open")}, "open")
    yield from ctx.run({a: JointMove(q_home[a], 1.0, v=V_JOINT, tol=0.03, cap=90, what="home")}, "home")
    return "placed"
