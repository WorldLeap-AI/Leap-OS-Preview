"""'Play tic-tac-toe as the first player and fill the board with the opponent.': a turn-based board game against another agent.

Our turn: look at the board with the head camera (which cells changed since the empty board), choose a cell by perfect play
(win, block, else the best value; ties: centre, corners, edges), take one of our pieces from the table with one hand (the hand leaning
like the human demonstration) and put it flat on that cell, then both hands back to where they started (the other player's turn).
Their turn: hold still at the start pose and watch the head image until one more cell holds a piece and nothing has moved for a while.
Until the board is full or we have no pieces left.

The board's cells come from one top-down wrist look at the start (with the head image: the board's top height and footprint, a square
split 3 x 3); our pieces are the pieces on the table on our side of the board, their height from a second top-down wrist look over
them (with the head image, as for the board's top). Inputs: RGB, joints, the instruction, the calibration.
At the end (skills.work_until_done): the head camera looks at our pieces on the board; one that sits off its cell centre is picked up
and put down on it again, until every one of them sits on its cell; then the hands stay home and the script keeps looking.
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
PIECE_LOOK_HEIGHTS = (0.22, 0.20, 0.24, 0.26, 0.18)  # [src:hand-set] camera above our pieces: two or three of them large in the image
ROLLS = tuple(np.linspace(-math.pi, math.pi, 13)[:-1])
OCC, CLEAN = 2.5, 1.5  # a cell's disc: added texture (mean brightness gradient, grey levels / px) meaning 'a piece is there' / 'still empty'
OFF_MAX, MAX_REPAIRS = 0.009, 2  # one of our pieces this far from its cell centre is put right (during the game at most this many times)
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


def _choose_look_at(opts, pts, wself):
    """The first look option whose camera sees all the points pts (N, 3) inside the image and clear of its own fingers."""
    H, W = calib.IMAGE_SHAPE
    for cost, o in opts:
        cam = Cam(calib.WRIST_K, o["E"])
        u, v, d = cam.project(pts)
        if not (d > 0.05).all() or u.min() < 10 or v.min() < 10 or u.max() > W - 10 or v.max() > H - 10:
            continue
        ui, vi = np.clip(u.astype(int), 0, W - 1), np.clip(v.astype(int), 0, H - 1)
        if wself is not None and wself[vi, ui].any():
            continue
        return o
    return None


def measure_piece_height(ctx, arm, pieces, ref):
    """One top-down wrist look over our pieces (the ones on `arm`'s side of the robot, at most three, outermost first; fewer only when
    no look pose sees them all): the height of their top faces by plane sweep of that image and the head image of the start (the
    pieces have not moved since). At most one look. -> h (m) or None."""
    if not pieces:
        return None
    side = sorted(pieces, key=lambda p: (1.0 if arm == 0 else -1.0) * float(p.xy[0]))  # outermost on this arm's side first (left: -x)
    for group in (side[:3], side[:2], side[:1]):
        tgt_xy = np.mean([p.xy for p in group], 0)
        tgt = np.array([tgt_xy[0], tgt_xy[1], TZ + 0.01])
        opts = yield from ctx.call(flat.look_options, ctx.arms, ctx.rig, arm, tgt, ctx.q[arm], PIECE_LOOK_HEIGHTS, ROLLS, pool="cpu")
        if not opts:
            continue
        ang = np.linspace(0, 2 * math.pi, 8, endpoint=False)
        pts = np.concatenate([np.column_stack((p.xy[0] + 0.5 * p.width * np.cos(ang), p.xy[1] + 0.5 * p.width * np.sin(ang), np.full(8, TZ)))
                              for p in group])
        o = _choose_look_at(opts, pts, S.wrist_self_mask(ctx, arm))
        if o is None:
            continue
        yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], o["q"], 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.015, cap=60, what="look_pieces")}, "look_pieces")
        yield from ctx.steps(2)
        wrgb = ctx.rgb(calib.WRIST_NAMES[arm]).copy()
        wcam = ctx.wrist_cam(arm)
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": wrgb, "cam": wcam, "view": None, "kind": "top_pieces", "arm": arm})
        r = yield from ctx.call(V.piece_height_job, ctx.head, ref, wcam, wrgb, S.wrist_self_mask(ctx, arm), group)
        _tip_note(ctx, "piece height", arm=arm, h=r["h"], n=r["n"], pieces=r["pieces"], look_h=o["h"])
        return r["h"]
    return None


def find_pieces(ctx, board):
    rgb = ctx.rgb("cam_head").copy()
    excl = V.own_arms(ctx.head, ctx.arms, ctx.q)
    ps = yield from ctx.call(V.pieces_job, ctx.head, rgb, excl, board, ph=ctx.mem.get("ph"))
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
        plan = yield from ctx.call(M.plan_move, ctx.arms, a, q_seed[a], pieces[k].xy, cell_xy, board.top, grasp_tip=ctx.mem["grasp_tip"],
                                   piece_h=ctx.mem.get("ph"), pool="cpu")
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


def our_pieces(ctx, st, board, ours):
    """Head image: where our pieces on the board are. -> (off: [(offset, cell, xy, width)] of those more than OFF_MAX off their cell
    centre, worst first; missing: the cells of ours where none was found)."""
    rgb = ctx.rgb("cam_head").copy()
    found = yield from ctx.call(V.pieces_on_board_job, ctx.head, rgb, board, list(ours), ph=st.get("ph"))
    offs = {c: round(1000 * d, 1) for c, (xy, d, w) in found.items()}
    missing = [c for c in ours if c not in found]
    ctx.note("our pieces on the board, off by mm", offs, "missing", missing)
    off = sorted(((d, c, xy, w) for c, (xy, d, w) in found.items() if d > OFF_MAX), key=lambda o: -o[0])
    return off, missing


def put_right_one(ctx, st, board, c, xy, d, w):
    """Pick our piece at xy (width w, measured) up from the board and put it down on the centre of cell c. -> whether it was placed."""
    plan = None
    for a in ((0, 1) if xy[0] < 0 else (1, 0)):
        plan = yield from ctx.call(M.plan_move, ctx.arms, a, ctx.q_start[a], xy, board.cells[c], board.top, grasp_tip=st["grasp_tip"],
                                   src_z=board.top, piece_h=st.get("ph"), pool="cpu")
        if plan is not None:
            break
    if plan is None:
        _tip_note(ctx, "cannot put right", cell=c, off_mm=1000 * d)
        return False
    _tip_note(ctx, "put right", cell=c, off_mm=1000 * d, arm=plan.arm, width=w)
    out = yield from M.run_move(ctx, plan, w, ctx.q_start, open_pre=M.clear_opening(w))
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": board.cells[c]})
    _tip_note(ctx, "put right done", cell=c, out=out)
    return out == "placed"


def put_right(ctx, st, board, ours):
    """Find our pieces on the board (head image); the one furthest off its cell centre, if more than OFF_MAX, is picked up again and
    put down on the centre. -> whether a piece was put right."""
    off, _ = yield from our_pieces(ctx, st, board, ours)
    if not off:
        return False
    d, c, xy, w = off[0]
    did = yield from put_right_one(ctx, st, board, c, xy, d, w)
    return did


RELOOK = 10  # [src:hand-set] control steps before a look that found nothing (the board, a measurable board) is tried again


def play(ctx, st, pieces=None):
    """The game from where it stands (st: grid, ours, theirs, owed, repairs): wait for the other player when it is their turn, put
    right a piece of ours that sits off its cell, take a piece of ours from the table and put it on the best free cell, and so on until
    the board is full. pieces: our pieces on the table as just seen (None: look). -> why it stopped: 'full' | 'no pieces' | 'plan' |
    the outcome of the last of several failed moves."""
    board, grid, ours, theirs = st["board"], st["grid"], st["ours"], st["theirs"]
    failures, fresh = 0, pieces is not None
    while True:
        if st["owed"]:  # their turn: hands at the start pose, watch until they have put a piece down
            yield from S.go_home(ctx)
            sc = cells_now(ctx, st)
            _tip_note(ctx, "after our move", cell=ours[-1], change=float(sc[ours[-1]]))
            proposed = yield from wait_turn(ctx, st, ours + theirs)
            free = [k for k, v in enumerate(grid) if v == 0]
            seen = yield from ctx.call(V.pieces_on_board_job, ctx.head, ctx.rgb("cam_head").copy(), board,
                                       free, ph=st.get("ph"), crosses=True)
            # Allow a late look after the opposing arm has returned and its piece is visible.
            c = proposed if proposed in seen else next(iter(seen)) if len(seen) == 1 else None
            if c is not None:
                grid[c] = -1
                theirs.append(c)
                st["owed"], st["owed_misses"] = False, 0
            else:
                st["owed_misses"] += 1
        # our turn. First: a piece of ours that sits off its cell is put right (it may not count, and the other player only moves
        # once every piece on the board is on a cell)
        if ours:
            off, missing = yield from our_pieces(ctx, st, board, ours)
            if off:
                d, c, xy, w = off[0]
                yield from put_right_one(ctx, st, board, c, xy, d, w)
                yield from S.go_home(ctx)
                continue  # observe again before accepting the correction
            if missing:
                recovered = yield from ctx.call(V.pieces_on_board_job, ctx.head, ctx.rgb("cam_head").copy(),
                                                board, ours, ph=st.get("ph"), recover=True)
                cell = missing[0]
                if cell in recovered:
                    xy, d, width = recovered[cell]
                    yield from put_right_one(ctx, st, board, cell, xy, d, width)
                    yield from S.go_home(ctx)
                elif cells_now(ctx, st)[cell] < CLEAN:
                    loose = yield from find_pieces(ctx, board)
                    plan, k = yield from plan_for(ctx, board.cells[cell], loose, board, ctx.q_start)
                    if plan is not None:
                        yield from M.run_move(ctx, plan, loose[k].width, ctx.q_start)
                        yield from S.go_home(ctx)
                yield from ctx.steps(RELOOK)
                continue
            elif st["owed"]:
                continue  # the observed piece is on the board; wait for the other hand
        st["owed"] = False
        if all(grid):
            return "full"
        if not fresh:
            pieces = yield from find_pieces(ctx, board)
        fresh = False
        if not pieces:
            ctx.note("no pieces left")
            return "no pieces"
        sc = cells_now(ctx, st)
        taken = [c for c in range(9) if grid[c] == 0 and sc[c] > OCC]
        # Occupancy keeps a hand out of a doubtful cell. Opponent moves are recorded one at a time.
        ranked = [(c, value) for c, value in M.best_cells(grid) if c not in taken]
        plan, k = None, None
        for c, val in ranked:
            plan, k = yield from plan_for(ctx, board.cells[c], pieces, board, ctx.q_start)
            if plan is not None:
                cell = c
                break
        if plan is None:
            ctx.note("no plan for any free cell")
            ctx.result["fail"] = "plan"
            return "plan"
        _tip_note(ctx, "our move", cell=cell, value=dict(ranked)[cell], arm=plan.arm, heading=plan.heading, piece=[round(float(x), 4) for x in pieces[k].xy])
        out = yield from M.run_move(ctx, plan, pieces[k].width, ctx.q_start)
        if out != "placed":
            failures += 1
            _tip_note(ctx, "move failed", out=out)
            yield from S.go_home(ctx)
            if failures > 3:  # [src:hand-set] failed moves in a row before the game is handed to the end check (which resumes it)
                ctx.result["fail"] = out
                return out
            continue
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": board.cells[cell]})
        # Fresh head view with the placing arm clear of the board.
        seen = yield from ctx.call(V.pieces_on_board_job, ctx.head, ctx.rgb("cam_head").copy(),
                                   board, [cell], ph=st.get("ph"))
        if cell not in seen:
            recovered = yield from ctx.call(V.pieces_on_board_job, ctx.head, ctx.rgb("cam_head").copy(),
                                            board, ours + [cell], ph=st.get("ph"), recover=True)
            if cell in recovered:
                xy, d, w = recovered[cell]
                yield from put_right_one(ctx, st, board, cell, xy, d, w)
                yield from S.go_home(ctx)
                seen = yield from ctx.call(V.pieces_on_board_job, ctx.head, ctx.rgb("cam_head").copy(),
                                           board, [cell], ph=st.get("ph"))
            if cell not in seen:
                yield from S.go_home(ctx)
                fresh = False
                continue
        grid[cell] = 1
        ours.append(cell)
        ctx.result["placed"] = len(ours)
        st["owed"] = not all(grid)


@script(r"play tic-?tac-?toe(?: as the (?P<order>first|second) player)?")
def play_tic_tac_toe(ctx, order=None):
    st = ctx.mem
    st["grasp_tip"] = M.GRASP_TIP
    yield from ctx.steps(2)
    while True:
        st["ref"] = ref = ctx.rgb("cam_head").copy()  # the empty board, our hands at the start pose
        excl = V.own_arms(ctx.head, ctx.arms, ctx.q)
        hb = yield from ctx.call(V.head_board_job, ctx.head, ref, excl)
        if hb is not None:
            break
        _tip_note(ctx, "no board in the head image: looking again")
        yield from ctx.steps(RELOOK)
    ctx.note("board glance", hb["prompt"], hb["sam"], [round(float(x), 4) for x in hb["coarse"].centre], round(hb["coarse"].side, 4))
    pieces = yield from find_pieces(ctx, hb["coarse"])
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": ref, "found": [], "prompts": ["start"]})
    grid = [0] * 9  # +1 ours, -1 theirs
    st.update(grid=grid, ours=[], theirs=[], owed=False, owed_misses=0, repairs=0)
    if order == "second":
        c = yield from wait_turn(ctx, st, [])
        if c is not None:
            grid[c] = -1
            st["theirs"].append(c)
    # the first move's arm looks at the board from above first (it is then already in the air)
    first = M.best_cells(grid)[0][0]
    coarse = hb["coarse"]
    plan0, _ = yield from plan_for(ctx, coarse.cells[first], pieces, coarse, ctx.q_start)
    look_arm = plan0.arm if plan0 is not None else 0
    board = None
    while board is None:
        for a in (look_arm, 1 - look_arm):
            board = yield from measure_board(ctx, a, hb)
            if board is not None:
                look_arm = a
                break
        if board is None:
            _tip_note(ctx, "board not measured: looking again")
            yield from S.go_home(ctx)
            yield from ctx.steps(RELOOK)
    st["board"] = board
    st["cmasks"] = V.cell_masks(ctx.head, board)
    st["ref_grad"] = V.grad_of(ref)
    # the pieces' height: the arm that looked at the board (still in the air) looks at our pieces; the other arm if that fails
    st["ph"] = yield from measure_piece_height(ctx, look_arm, pieces, ref)
    if st["ph"] is None:
        st["ph"] = yield from measure_piece_height(ctx, 1 - look_arm, pieces, ref)
    if st["ph"] is not None:  # centres and widths again with the measured height, from the start's head image (the pieces have not
        pieces = yield from ctx.call(V.pieces_job, ctx.head, ref, excl, board, ph=st["ph"])  # moved; a hand is now over them)
    other = 1 - look_arm  # it looked too if the first look failed: back to the start pose, out of the first move's way
    if float((ctx.q[other] - ctx.q_start[other]).abs().max()) > 0.02:
        yield from S.go_home(ctx, (other,))
    why = yield from play(ctx, st, pieces)
    _tip_note(ctx, "game over", why=why, ours=st["ours"], theirs=st["theirs"], repairs=st["repairs"])

    # the end: our own check of the result with the head camera (the game is over and each of our pieces sits on its cell centre);
    # what is not so is put right (or the game goes on); once all is well the hands stay home (skills.work_until_done: home, then
    # keep looking from there)
    def check(c):
        ours = st["ours"]
        cells = board.cells[ours] if ours else board.cells
        pts = np.column_stack((cells, np.full(len(cells), board.top)))
        if not S.head_sees(c, pts)[0]:
            yield from S.go_home(c)  # the hands are home between moves; from there the head camera sees the board
        off, missing = yield from our_pieces(c, st, board, ours)
        over = all(st["grid"])
        ctx.result.update(ours=ours, theirs=st["theirs"], repairs=st["repairs"])
        return (bool(ours) and over and not off and not missing), {"off": off, "missing": missing, "over": over}

    def repair(c, what):
        if what["off"]:  # the piece furthest off its cell centre: up and down on the centre again
            d, cell, xy, w = what["off"][0]
            yield from put_right_one(c, st, board, cell, xy, d, w)
            yield from S.go_home(c)
            return True
        if not what["over"]:  # the game is not over: play on
            n0 = len(st["ours"])
            why = yield from play(c, st)
            _tip_note(c, "play on", why=why, ours=st["ours"])
            return len(st["ours"]) > n0 or why == "full"
        return False  # a piece of ours not seen on its cell and nothing else to do: look again later

    yield from S.work_until_done(ctx, check, repair)
