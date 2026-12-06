"""'Play tic-tac-toe as the first player and fill the board with the opponent.': a turn-based board game against another agent.

Our turn: look at the board with the head camera (which cells changed since the empty board), choose a cell by perfect play
(win, block, else the best value; ties: centre, corners, edges), take one of our pieces from the table with one hand (the hand leaning
like the human demonstration) and put it flat on that cell, then both hands back to where they started (the other player's turn).
Their turn: hold still at the start pose and watch the head image until one more cell holds a piece and nothing has moved for a while.
Until the board is full or we have no pieces left.

The board's cells come from one top-down wrist look at the start (with the head image: the board's top height and footprint, a square
split 3 x 3); our pieces are the pieces on the table on our side of the board. Inputs: RGB, joints, the instruction, the calibration.
"""

from __future__ import annotations

import math

import numpy as np

from .. import calib, flat, skills as S
from ..cameras import Cam
from ..ground import script
from ..motion import safe_joint_move
from . import _play_tic_tac_toe_move as M, _play_tic_tac_toe_see as V

TZ = calib.TABLE_Z
LOOK_HEIGHTS = (0.32, 0.30, 0.34, 0.28, 0.26)  # camera above the board top: the whole board in the image, clear of the fingers
ROLLS = tuple(np.linspace(-math.pi, math.pi, 13)[:-1])
OCC, CLEAN = 2.5, 1.5  # a cell's disc: added texture (mean brightness gradient, grey levels / px) meaning 'a piece is there' / 'still empty'
OFF_MAX, MAX_REPAIRS = 0.009, 2  # one of our pieces this far from its cell centre is put right (at most this many times a game)
# head-image motion (share of pixels changing per step) that counts as moving / as still, and still for how long. Held-out traces: the
# other arm pauses mid-move for up to ~12 steps (its fingers opening and closing read 0.2-1.5 per mille), a scene at rest reads 0.
M_MOVE, M_QUIET, QUIET_STEPS = 0.002, 0.0003, 10
LONG_QUIET = 30  # still for this long after moving: it has finished even if its piece is hard to see; take the most changed free cell
NO_START, MAX_WAIT = 80, 260  # steps: the other player has not started moving / has not finished


def _dump(ctx, rgb, what):
    """Development record of a head image (the eval tool's hook saves it; nothing happens without a hook)."""
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": np.asarray(rgb).copy(), "found": [], "prompts": [what]})


class _Est:
    """What the development hook reads off an estimate (centre, height)."""

    def __init__(self, centre, height):
        self.centre, self.height = centre, height


def _tip_note(ctx, what, **kw):
    """A log event that is also printed at once (the episode's log is only written when it ends)."""
    d = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}
    ctx.note(what, d)
    print(f"[ttt] env {ctx.i} t {ctx.t} {what} {d}", flush=True)


def _choose_look(ctx, arm, opts, board, wself):
    """The first look option whose camera sees the whole (coarse) board inside the image and clear of the fingers."""
    c, s = board.centre, board.side * 0.5 + 0.015
    ex = np.array([math.cos(board.yaw), math.sin(board.yaw)])
    ey = np.array([-math.sin(board.yaw), math.cos(board.yaw)])
    corners = np.array([c + a * s * ex + b * s * ey for a in (-1, 1) for b in (-1, 1)])
    edge = np.concatenate([corners[[0, 1, 3, 2, 0]][k] + np.linspace(0, 1, 12)[:, None] * (corners[[0, 1, 3, 2, 0]][k + 1] - corners[[0, 1, 3, 2, 0]][k]) for k in range(4)])
    P = np.column_stack((edge, np.full(len(edge), board.top + 0.005)))
    H, W = calib.IMAGE_SHAPE
    for cost, o in opts:
        cam = Cam(calib.WRIST_K, o["E"])
        u, v, d = cam.project(P)
        if not (d > 0.05).all() or u.min() < 10 or v.min() < 10 or u.max() > W - 10 or v.max() > H - 10:
            continue
        ui, vi = np.clip(u.astype(int), 0, W - 1), np.clip(v.astype(int), 0, H - 1)
        if wself is not None and wself[vi, ui].any():
            continue
        return o
    return opts[0][1] if opts else None


def measure_board(ctx, arm, hb):
    """One top-down look over the board with `arm`; -> Board (or None)."""
    coarse = hb["coarse"]
    tgt = np.array([coarse.centre[0], coarse.centre[1], TZ + 0.015])
    opts = yield from ctx.call(flat.look_options, ctx.arms, ctx.rig, arm, tgt, ctx.q_start[arm], LOOK_HEIGHTS, ROLLS, pool="cpu")
    if not opts:
        _tip_note(ctx, "no look pose", arm=arm)
        return None
    wself = S.wrist_self_mask(ctx, arm)
    o = _choose_look(ctx, arm, opts, coarse, wself)
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], o["q"], 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.015, cap=60, what="look_board")}, "look_board")
    yield from ctx.steps(2)
    wrgb = ctx.rgb(calib.WRIST_NAMES[arm]).copy()
    wcam = ctx.wrist_cam(arm)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": wrgb, "cam": wcam, "view": None, "kind": "top_board", "arm": arm})
    r = yield from ctx.call(V.measure_board_job, wcam, wrgb, S.wrist_self_mask(ctx, arm), ctx.head, ctx.mem["ref"], coarse.centre)
    if r is None:
        _tip_note(ctx, "board not measured", arm=arm, h=o["h"])
        return None
    b = r["board"]
    _tip_note(ctx, "board", centre=[round(float(b.centre[0]), 4), round(float(b.centre[1]), 4)], yaw_deg=math.degrees(b.yaw), side=b.side, top=b.top - TZ,
              info=b.info, coarse=[round(float(coarse.centre[0]), 4), round(float(coarse.centre[1]), 4), round(coarse.side, 4)], look_h=o["h"])
    if ctx.shell.hook:
        ctx.shell.hook("estimate", ctx, {"est": _Est(b.centre, b.top - TZ), "found": None})
    return b


def find_pieces(ctx, board):
    rgb = ctx.rgb("cam_head").copy()
    excl = V.own_arms(ctx.head, ctx.arms, ctx.q)
    ps = yield from ctx.call(V.pieces_job, ctx.head, rgb, excl, board)
    ctx.note("pieces", [([round(float(p.xy[0]), 4), round(float(p.xy[1]), 4)], round(p.width, 4), round(p.score, 2)) for p in ps])
    if ctx.shell.hook:
        for p in ps:
            ctx.shell.hook("pose", ctx, {"c": p.xy})
    return ps


def plan_for(ctx, cell_xy, pieces, board, q_seed):
    """(arm, piece) pairs, the first that plans: each arm takes the pieces on its own side of the robot (an arm reaching across to a piece
    beside the other arm's hand ends at the edge of its reach: held-out grasps closed on air), the outer ones first (the inner ones
    reach every cell, so they are kept for the end), then the shorter carry; reaching across only when nothing else plans."""
    pairs = []
    for k, p in enumerate(pieces):
        for a in (0, 1):
            own = (a == 0 and p.xy[0] <= 0.03) or (a == 1 and p.xy[0] >= -0.03)
            pairs.append((float(np.linalg.norm(p.xy - cell_xy)) - 0.25 * abs(float(p.xy[0])) + (0.0 if own else 1.0), a, k))
    pairs.sort()
    for _, a, k in pairs[:8]:
        plan = yield from ctx.call(M.plan_move, ctx.arms, a, q_seed[a], pieces[k].xy, cell_xy, board.top, pool="cpu")
        if plan is not None:
            return plan, k
    return None, None


def wait_turn(ctx, st, known):
    """Hold still (hands at the start pose) until the other player has put one more piece on the board and nothing has moved for
    QUIET_STEPS steps. -> the new cell, or None (nothing happened / not sure)."""
    keep = ~V.small_mask(V.own_arms(ctx.head, ctx.arms, ctx.q))
    prev, moving, quiet, seen, t0, trace, last = None, 0, 0, False, ctx.t, [], None
    while True:
        rgb = ctx.rgb("cam_head")
        g = V.small_gray(rgb)
        if prev is not None:
            m = V.motion(prev, g, keep)
            trace.append(round(1000 * m, 1))
            if m > M_MOVE:
                moving, quiet = moving + 1, 0
            elif m < M_QUIET:
                quiet += 1
            else:
                quiet = 0
            if moving >= 3:
                seen = True
        prev = g
        if seen and quiet >= QUIET_STEPS:
            sc = V.cell_change(rgb, st["ref"], st["cmasks"], ref_grad=st["ref_grad"])
            new = [c for c in range(9) if c not in known and sc[c] > OCC]
            dirty = [c for c in range(9) if c not in known and c not in new and not sc[c] < CLEAN]
            last = (new, dirty, [round(float(x), 2) for x in sc])
            pick = new[0] if len(new) == 1 and not dirty else None
            if pick is None and quiet >= LONG_QUIET:
                free = [c for c in range(9) if c not in known and np.isfinite(sc[c])]
                best = max(free, key=lambda c: sc[c]) if free else None
                if best is not None and sc[best] > CLEAN:
                    pick = best
            if pick is not None:
                _tip_note(ctx, "their move", cell=pick, after=ctx.t - t0, change=last[2], quiet=quiet)
                ctx.note("motion", trace)
                _dump(ctx, rgb, "their_move")
                return pick
        if not seen and ctx.t - t0 > NO_START:
            _tip_note(ctx, "the other player did not move", after=ctx.t - t0)
            ctx.note("motion", trace)
            _dump(ctx, rgb, "no_move")
            return None
        if ctx.t - t0 > MAX_WAIT:
            _tip_note(ctx, "wait timed out", last=str(last))
            ctx.note("motion", trace)
            _dump(ctx, rgb, "timeout")
            return last[0][0] if last and len(last[0]) == 1 else None
        yield


def cells_now(ctx, st):
    return V.cell_change(ctx.rgb("cam_head"), st["ref"], st["cmasks"], exclude=V.own_arms(ctx.head, ctx.arms, ctx.q), ref_grad=st["ref_grad"])


def put_right(ctx, st, board, ours):
    """Find our pieces on the board (head image); the one furthest off its cell centre, if more than OFF_MAX, is picked up again and
    put down on the centre. -> whether a piece was put right."""
    rgb = ctx.rgb("cam_head").copy()
    found = yield from ctx.call(V.pieces_on_board_job, ctx.head, rgb, board, list(ours))
    offs = {c: round(1000 * d, 1) for c, (xy, d) in found.items()}
    ctx.note("our pieces on the board, off by mm", offs, "missing", [c for c in ours if c not in found])
    bad = sorted(((d, c) for c, (xy, d) in found.items() if d > OFF_MAX), reverse=True)
    if not bad:
        return False
    d, c = bad[0]
    xy = found[c][0]
    w = st["width"]
    plan = None
    for a in ((0, 1) if xy[0] < 0 else (1, 0)):
        plan = yield from ctx.call(M.plan_move, ctx.arms, a, ctx.q_start[a], xy, board.cells[c], board.top, src_z=board.top, pool="cpu")
        if plan is not None:
            break
    if plan is None:
        _tip_note(ctx, "cannot put right", cell=c, off_mm=1000 * d)
        return False
    _tip_note(ctx, "put right", cell=c, off_mm=1000 * d, arm=plan.arm)
    out = yield from M.run_move(ctx, plan, w, ctx.q_start, open_pre=min(1.0, calib.reading_for(w + 0.02)))
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": board.cells[c]})
    _tip_note(ctx, "put right done", cell=c, out=out)
    return out == "placed"


@script(r"play tic-?tac-?toe(?: as the (?P<order>first|second) player)?")
def play_tic_tac_toe(ctx, order=None):
    st = ctx.mem
    yield from ctx.steps(2)
    st["ref"] = ref = ctx.rgb("cam_head").copy()  # the empty board, our hands at the start pose
    excl = V.own_arms(ctx.head, ctx.arms, ctx.q)
    hb = yield from ctx.call(V.head_board_job, ctx.head, ref, excl)
    if hb is None:
        ctx.result["fail"] = "no board"
        yield from S.hold(ctx)
    ctx.note("board glance", hb["prompt"], hb["sam"], [round(float(x), 4) for x in hb["coarse"].centre], round(hb["coarse"].side, 4))
    pieces = yield from find_pieces(ctx, hb["coarse"])
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": ref, "found": [], "prompts": ["start"]})
    grid = [0] * 9  # +1 ours, -1 theirs
    if order == "second":
        c = yield from wait_turn(ctx, st, [])
        if c is not None:
            grid[c] = -1
    # the first move's arm looks at the board from above first (it is then already in the air)
    first = M.best_cells(grid)[0][0]
    coarse = hb["coarse"]
    plan0, _ = yield from plan_for(ctx, coarse.cells[first], pieces, coarse, ctx.q_start)
    look_arm = plan0.arm if plan0 is not None else 0
    board = yield from measure_board(ctx, look_arm, hb)
    if board is None:
        board = yield from measure_board(ctx, 1 - look_arm, hb)
    if board is None:
        ctx.result["fail"] = "board not measured"
        _tip_note(ctx, "board not measured")
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    st["board"] = board
    st["cmasks"] = V.cell_masks(ctx.head, board)
    st["ref_grad"] = V.grad_of(ref)
    st["width"] = float(np.median([p.width for p in pieces])) if pieces else 0.05
    ours, theirs, failures, fresh, owed, repairs, owed_misses = [], [], 0, True, False, 0, 0
    while True:
        if owed:  # their turn: hands at the start pose, watch until they have put a piece down
            yield from S.go_home(ctx)
            sc = cells_now(ctx, st)
            _tip_note(ctx, "after our move", cell=ours[-1], change=float(sc[ours[-1]]))
            c = yield from wait_turn(ctx, st, ours + theirs)
            if c is not None:
                grid[c] = -1
                theirs.append(c)
                owed, owed_misses = False, 0
            else:
                owed_misses += 1
        # our turn. First: a piece of ours that sits off its cell is put right (it may not count, and the other player only moves
        # once every piece on the board is on a cell)
        if ours and repairs < MAX_REPAIRS:
            did = yield from put_right(ctx, st, board, ours)
            if did:
                repairs += 1
                if owed and owed_misses <= 1:
                    continue  # now they can move: wait for them again
        owed = False
        if all(grid):
            break
        if not fresh:
            pieces = yield from find_pieces(ctx, board)
        fresh = False
        if not pieces:
            ctx.note("no pieces left")
            break
        sc = cells_now(ctx, st)
        taken = [c for c in range(9) if grid[c] == 0 and sc[c] > OCC]
        if taken:  # a piece we did not see arrive (the other player's): theirs
            _tip_note(ctx, "cells taken unseen", cells=taken, change=[round(float(x), 2) for x in sc])
            for c in taken:
                grid[c] = -1
                theirs.append(c)
            if all(grid):
                break
        ranked = M.best_cells(grid)
        plan, k = None, None
        for c, val in ranked:
            plan, k = yield from plan_for(ctx, board.cells[c], pieces, board, ctx.q_start)
            if plan is not None:
                cell = c
                break
        if plan is None:
            ctx.note("no plan for any free cell")
            ctx.result["fail"] = "plan"
            break
        _tip_note(ctx, "our move", cell=cell, value=dict(ranked)[cell], arm=plan.arm, heading=plan.heading, piece=[round(float(x), 4) for x in pieces[k].xy])
        out = yield from M.run_move(ctx, plan, pieces[k].width, ctx.q_start)
        if out != "placed":
            failures += 1
            _tip_note(ctx, "move failed", out=out)
            yield from S.go_home(ctx)
            if failures > 3:
                ctx.result["fail"] = out
                break
            continue
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": board.cells[cell]})
        grid[cell] = 1
        ours.append(cell)
        ctx.result["placed"] = len(ours)
        owed = not all(grid)
    # the board is full (or we cannot go on) and the episode still runs: look at our pieces once more and put right what is off
    yield from S.go_home(ctx)
    while repairs < MAX_REPAIRS + 1:
        did = yield from put_right(ctx, st, board, ours)
        if not did:
            break
        repairs += 1
        yield from S.go_home(ctx)
    ctx.result.update(ours=ours, theirs=theirs, repairs=repairs)
    _tip_note(ctx, "game over", ours=ours, theirs=theirs, repairs=repairs)
    yield from S.hold(ctx)
