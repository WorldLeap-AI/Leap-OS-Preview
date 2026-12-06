"""'Wait for the opponent to discard a tile, then declare a kong with the matching tiles.'

From the cameras, the joints and the robot model only (helpers: _make_kong_see for the images, _make_kong_act for the motions):
1. Wait: both arms hold still at their start pose (the instruction says to wait for the other player) while the head image is watched:
   the other player's move is over once its arm has come and gone and the picture has settled (_make_kong_see.Watch).
2. What was discarded: the region that changed between the first head frame and now; the colour it lost is the tiles' back colour
   (the discarded tile stood with its back to the robot), the bottom of that region the edge it tipped over. The row of standing tiles
   (the long back-coloured band of their tops, faces below it) and the wall (other back-coloured tiles lying elsewhere) from the same
   head frame.
3. Look: both hands go over the two halves of the row, pointing down, wrist cameras on the robot side looking forward-down; one frame
   each shows the faces of the row and the fallen tile. The tile's size comes from the fallen tile (tile_dims); the row's faces are
   rectified into one strip at 1 px/mm; the three tiles whose faces look like the fallen tile's face are the kong (match).
4. Kong: each of the three is tipped over onto its back with the closed fingertips (face up: the tiles are shown); the tiles left of
   the middle by the left arm, the others by the right, one arm in the row at a time.
5. Draw (the human demonstrations do this after the kong): the left hand looks down at the wall and takes the top tile of the stack
   nearest the robot by its ends, hands it over in the air to the right hand, which stands it upright, face towards the robot, one
   tile-spacing right of the row's right end, and lets go.
6. The end (skills.work_until_done): the head camera finds the row again; done when its right end now reaches the drawn tile's place.
   Then both hands go home (the task does not ask for it; it is the common end of every script).
"""

import math

import numpy as np
import torch

from .. import calib, objects as O, skills as S
from ..cameras import robot_mask
from ..ground import script
from ..motion import JointMove, Line
from . import _make_kong_act as A
from . import _make_kong_see as K

TZ = calib.TABLE_Z
MAX_WAIT = 160  # [src:hand-set] steps of waiting for the other player's move: go on even if the picture never settles (a timeout of the
#   wait at the start, not a budget of the episode)
LOOK_DY, LOOK_DZ = 0.11, 0.27  # look pose: TCP this far in front of the row's front line and above the table, hand down (two such
# views cover 80+ cm of row at 0.6-0.8 mm/px)
SETTLE = 8  # steps after the last tile was tipped over before the wall is touched


def _note(ctx, what, d):
    ctx.note(what, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})


def _dump(ctx, cam_name, kind, arm=-1):
    """Development pictures (eval_inproc --dump); no effect on behaviour."""
    if ctx.shell.hook:
        cam = ctx.head if cam_name == "cam_head" else ctx.wrist_cam(arm)
        ctx.shell.hook("look", ctx, {"rgb": ctx.rgb(cam_name).copy(), "cam": cam, "view": None, "kind": kind, "arm": arm,
                                     "extra": {"q": ctx.q.numpy().copy(), "grip": ctx.grip.numpy().copy()}})


def _truth(ctx, tag):
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": tag})


def _trace(ctx, tag):
    """Development: simulator truth of everything, and the full pose of the thing nearest the right hand (no effect on behaviour)."""
    if ctx.shell.hook:
        _truth(ctx, tag)
        p, _ = ctx.arms.fk(1, ctx.q[1])
        ctx.shell.hook("pose", ctx, {"c": p.numpy()[:2].astype(float).tolist()})
        ctx.note("trace_tcp", tag, [round(float(v), 4) for v in p.numpy()])


def _self_mask(ctx, arm, rgb):
    return S.wrist_self_mask(ctx, arm) | K.dark_border_mask(rgb)


def _head_scene(cam, rgb, first, robot0):
    """First look (CPU job): the discard, the row and the wall from the head camera."""
    disc = K.discard_from_change(cam, first, rgb, robot0)
    if disc is None or "x" not in disc:
        return disc, None, None
    row = K.head_row(cam, rgb, disc["back"], robot0)
    wall = K.find_wall(K.back_blobs(cam, rgb, disc["back"], robot0), row, disc)
    return disc, row, wall


def _read_views(frames, disc, row):
    """Second look (CPU job): the tile size, the row strip, the fallen tile's face and the three tiles that match it."""
    out = {}
    dims, dinfo = K.tile_dims(frames, disc["x"], disc["y_line"], disc["back"])
    out["dims_info"] = dinfo
    if dims is None:
        return None, out
    W, H, T = dims
    # wide: the head camera's view of the row's ends can be cut by the robot's own hands at their start pose
    strip, valid, xa = K.row_strip(frames, row["y_front"], row["x0"], row["x1"], H, margin=0.15)
    pitch = K.row_pitch(strip, valid) or (W + 0.001)
    cols, xl, xr = K.row_columns(strip, valid, xa)
    face, finfo = K.discard_face(frames, disc["x"], disc["y_line"], dims)
    out.update(dims=dims, pitch=pitch, ends=(xl, xr), face=finfo)
    if face is None:
        return None, out
    xs, minfo = K.match(strip, valid, xa, face, pitch)
    out["match"] = minfo
    if xs is None:
        return None, out
    out["xs"] = xs
    return out, out


def _brief(info):
    return {k: v for k, v in info.items() if k not in ("mask",)}


@script(r"wait for the opponent to discard a tile,? then declare a kong with the matching tiles")
def make_kong(ctx):
    # 1. wait, holding still
    robot0 = robot_mask(ctx.head, ctx.arms, ctx.q)
    first = ctx.rgb("cam_head").copy()
    w = K.Watch(keep=~robot0)
    while ctx.t < MAX_WAIT and not w.feed(ctx.t, ctx.rgb("cam_head")):
        yield
    _note(ctx, "waited", {"t": ctx.t, "why": w.why or "max", "moved": w.moved_t, "peak": w.peak})
    _truth(ctx, "waited")
    yield from S.scene(ctx)  # the monocular depth map (rescaled to the table), arms still at their start pose: for the wall's height
    disc = row = wall = None
    for k in range(3):
        rgb = ctx.rgb("cam_head").copy()
        disc, row, wall = yield from ctx.call(_head_scene, ctx.head, rgb, first, robot0, pool="cpu")
        if disc is not None and "x" in disc and row is not None:
            break
        _note(ctx, "head_look_retry", {"k": k, "disc": None if disc is None else _brief(disc), "row": row})
        yield from ctx.steps(4)
    _dump(ctx, "cam_head", "head")
    _note(ctx, "head_scene", {"disc": None if disc is None else _brief(disc), "row": row, "wall": wall})
    if disc is None or "x" not in disc or row is None:
        ctx.result["fail"] = "discard or row not seen"
        yield from S.hold(ctx)

    # 2. look at the row's two halves and the fallen tile
    x0, x1 = row["x0"], row["x1"]
    L = max(0.2, x1 - x0)
    ms = {}
    for a, x in ((0, x0 + 0.27 * L - 0.04), (1, x0 + 0.73 * L)):  # the left further out: at its start pose it hides the row's left end
        tcp = np.array([x, row["y_front"] - LOOK_DY, TZ + LOOK_DZ])
        p, R0 = ctx.arms.fk(a, ctx.q[a])
        m = Line(ctx.arms, a, ctx.q[a], p.numpy().astype(np.float64), tcp, R0, 1.0, v=0.018, R1=ctx.arms.rot_down(0.0), lim=0.09, cap=50, what="look")
        if not m.ok:
            q, ok = ctx.arms.solve(a, torch.tensor(tcp, dtype=torch.float32), ctx.arms.rot_down(0.0), ctx.q[a], seeds=48, iters=60)
            m = JointMove(q, 1.0, v=0.12, tol=0.01, cap=60, what="look_j") if ok else None
        if m is not None:
            ms[a] = m
    yield from ctx.run(ms, "look_row")
    yield from ctx.steps(2)
    frames = []
    for a, cam_name in ((0, "cam_left_wrist"), (1, "cam_right_wrist")):
        rgb = ctx.rgb(cam_name).copy()
        frames.append((rgb, ctx.wrist_cam(a), _self_mask(ctx, a, rgb)))
        _dump(ctx, cam_name, f"row_{a}", a)
    sc, info = yield from ctx.call(_read_views, frames, disc, row, pool="cpu")
    _note(ctx, "views", info)
    if sc is None:
        ctx.result["fail"] = "kong tiles not found"
        yield from S.hold(ctx)
    W, H, T = sc["dims"]
    if abs(W - sc["pitch"]) > 0.004:  # the fallen face's width read badly (a finger in the way): the row's spacing is the better width
        W = sc["pitch"]
        sc["dims"] = (W, H, T)
    kong_x = sorted(sc["xs"])
    ctx.result["kong_x"] = [round(x, 4) for x in kong_x]

    # 3. kong: tip the three over, one arm in the row at a time; the left arm then looks at the wall
    mid = 0.5 * (calib.ARM_BASE_POS[0][0] + calib.ARM_BASE_POS[1][0])
    jobs = {0: [x for x in kong_x if x < mid], 1: sorted([x for x in kong_x if x >= mid], reverse=True)}
    st = {"pushed": 0, "wall": None}

    def pushes(arm):
        xs = jobs[arm]
        if not xs:
            return
        yield from S.claim(ctx, arm, "row")
        for k, x in enumerate(xs):
            plan = yield from ctx.call(A.push_plan, ctx.arms, arm, ctx.q[arm].clone(), x, row["y_front"], TZ + H, pool="cpu")
            if plan is None:
                plan = yield from ctx.call(A.push_plan, ctx.arms, 1 - arm, ctx.q[1 - arm].clone(), x, row["y_front"], TZ + H, pool="cpu")
                _note(ctx, "push_unreachable", {"x": x, "arm": arm})
                if plan is None:
                    continue
                st.setdefault("handoff", []).append(x)
                continue
            _note(ctx, "push", {"arm": arm, "x": x, "heading": plan["heading"]})
            yield from A.tip_over(ctx, plan)
            st["pushed"] += 1
            st["t_pushed"] = ctx.t
        yield from A.leave_row(ctx, arm)
        ctx.ws.release(arm, "row")

    # the wall's height: its head mask on the monocular depth map ([src:measured]; was assumed 6.5 cm); its stacks are searched at the
    # layer counts up to it (was 1-3 layers)
    wall_h, layers = None, None
    depth = ctx.mem.get("depth_head")
    if wall is not None and depth is not None and wall.get("mask") is not None:
        wall_h = float(O.from_depth(ctx.head, wall["mask"], depth).height)
        n_est = max(1, int(round(wall_h / T)))
        layers = tuple(range(1, n_est + 2))  # every count up to one more than the measured height gives
    elif wall is not None:  # no depth map: [src:hand-set] every layer count up to 20 cm above the table (below the look heights)
        layers = tuple(range(1, max(1, int(0.20 // T)) + 1))
    _note(ctx, "wall height", {"h": wall_h, "layers": layers})

    def left_side():
        yield from pushes(0)
        # the wall: a top look from above it, aimed at its measured top (one tile thickness up when there is no depth map)
        target = np.array([wall["cx"], wall["cy"], TZ + (wall_h if wall_h is not None else T)]) if wall is not None else None
        if target is None:
            return
        plan = ctx.rig.plan_top_look(0, target, ctx.q[0], heights=(0.20, 0.24, 0.16))
        if plan is None:
            _note(ctx, "wall_look_unreachable", {"x": wall["cx"], "y": wall["cy"]})
            return
        p, R0 = ctx.arms.fk(0, ctx.q[0])
        Tl = ctx.arms.fk_T(0, plan["q"])
        m = Line(ctx.arms, 0, ctx.q[0], p.numpy().astype(np.float64), Tl[:3, 3], R0, 1.0, v=0.02, R1=torch.tensor(Tl[:3, :3], dtype=torch.float32), lim=0.09, cap=50, what="wall_look")
        if not m.ok:
            m = JointMove(plan["q"], 1.0, v=0.12, tol=0.01, cap=60, what="wall_look_j")
        yield from ctx.run({0: m}, "wall_look")
        yield from ctx.steps(2)
        rgb = ctx.rgb("cam_left_wrist").copy()
        _dump(ctx, "cam_left_wrist", "wall", 0)
        st["wall"] = yield from ctx.call(K.wall_top, rgb, ctx.wrist_cam(0), (wall["cx"], wall["cy"]), sc["dims"], disc["back"], _self_mask(ctx, 0, rgb),
                                         0.45, 0.15, layers, pool="cpu")

    def right_side():
        yield from pushes(1)
        if st.get("handoff"):  # tiles only the right arm reaches but were planned for the left (rare): push them now
            yield from S.claim(ctx, 1, "row")
            for x in st["handoff"]:
                plan = yield from ctx.call(A.push_plan, ctx.arms, 1, ctx.q[1].clone(), x, row["y_front"], TZ + H, pool="cpu")
                if plan is not None:
                    yield from A.tip_over(ctx, plan)
                    st["pushed"] += 1
                    st["t_pushed"] = ctx.t
            yield from A.leave_row(ctx, 1)
            ctx.ws.release(1, "row")

    yield from ctx.parallel(left_side(), right_side())
    ctx.result["pushed"] = st["pushed"]
    _note(ctx, "kong_done", {"pushed": st["pushed"], "wall": st["wall"]})
    _truth(ctx, "kong")
    if st["wall"] is None:
        ctx.result["fail"] = "wall tile not found"
        yield from S.hold(ctx)
    while ctx.t - st.get("t_pushed", 0) < SETTLE:
        yield

    # 4. draw: take the wall's top tile, hand it over, stand it at the end of the row
    xr = sc["ends"][1]
    # the next place in the row, right of its right end, with a 1 cm gap: coming down on the row's last tile pushes the row and tips the
    # new one over, and the tile can still sit a few mm off in the taking hand (the wall tile's estimate: up to 7 mm on held-out)
    place = (xr + sc["pitch"] / 2 + 0.010, row["y_front"] + T / 2)
    ctx.result["place"] = [round(place[0], 4), round(place[1], 4)]
    plan, why = yield from ctx.call(A.plan_draw, ctx.arms, ctx.q[0].clone(), ctx.q[1].clone(), st["wall"], sc["dims"], place, TZ + H, pool="cpu")
    if plan is None:
        _note(ctx, "draw_unplanned", {"why": why})
        ctx.result["fail"] = "draw: " + why
        yield from S.hold(ctx)
    _note(ctx, "draw_plan", {"phi": plan["give"]["phi"], "theta": plan["take"]["theta"], "turn": plan["turn_deg"], "gap": plan["gap"], "cost": plan["cost"]})
    dst = {"trace": lambda tag: _trace(ctx, tag)}
    yield from ctx.parallel(A.giver(ctx, plan, dst), A.taker(ctx, plan, dst))
    dst.pop("trace", None)
    ctx.result["placed"] = dst.get("placed") is not None
    _note(ctx, "drawn", {k: v for k, v in dst.items()})
    _truth(ctx, "end")

    def check(c):
        """Done = the head camera's row of standing tiles now reaches the drawn tile's place (its right end within half a tile spacing
        of it). From where the hands are when the head camera sees that place (robot model), else with both hands out of its view."""
        ok, share = S.head_sees(c, np.array([[place[0], place[1], TZ + 0.5 * H]]))
        if not ok:
            _note(c, "check: head view blocked", {"share": round(share, 2)})
            yield from S.observe_pose(c)
        rgb = c.rgb("cam_head").copy()
        row2 = yield from c.call(K.head_row, c.head, rgb, disc["back"], robot_mask(c.head, c.arms, c.q), pool="cpu")
        _note(c, "check: row", {"row": row2, "place_x": round(place[0], 4)})
        if row2 is not None and row2["x1"] >= place[0] - 0.5 * sc["pitch"]:
            return True, None
        return False, row2

    def repair(c, row2):  # drawing again would take a second tile from the wall: nothing is redone, the next check looks again
        return False

    yield from S.work_until_done(ctx, check, repair)
