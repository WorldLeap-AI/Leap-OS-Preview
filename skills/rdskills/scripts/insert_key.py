"""'Pick up the <key>, hand it over to the other hand, insert it into the <keyhole>, then turn it.' (task insert_key)

A key lies flat on the table; a lock with a keyhole in its top face stands elsewhere. Every step the instruction names is done:
1. Head image (arms at home: the table between them is in view): SAM 3 finds the key and the keyhole (coarse places).
2. A = the arm on the key's side looks straight down at the key (wrist camera): bow, shaft, tip and the side with the bits, metric on
   the table plane. B = the other arm looks straight down at the keyhole from two places: the face's height (where the two views of
   the opening coincide), the round part of the opening and the heading of its slit.
3. Pick up: A takes the shaft from above at the middle of the key's length and lifts it.
4. Hand over: A brings the key level and on edge to a point between the arms, bow towards B; B comes in along the key's axis and
   closes on the bow's flat faces; A opens and backs away.
5. Insert: B stands the key up (bits along the slit), carries it over the keyhole, its wrist camera finds the tip, the tip goes in
   first, the bow comes over the hole, B goes down until the key is stopped deep in the hole (felt as the arm being held back).
6. Turn: B turns the key about its own axis, clockwise seen from above (the usual way a key turns).
Everything comes from the instruction, the images, the joints and the robot's calibration.
"""

import math

import numpy as np
import torch

from .. import calib, seg as SG, skills as S
from ..ground import phrase_prompts, script
from ..motion import Grip, Hold, JointMove
from . import _insert_key_move as M
from . import _insert_key_see as V

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
KEY_Z = TZ + 0.005  # a key lying flat is a few millimetres thick: the plane its outline is measured in
HOLE_Z0 = TZ + 0.05  # first guess of the height of the face with the keyhole (measured by the two wrist views)
LOOK_H = 0.14  # wrist camera this high over what it looks at
MISS = 0.004  # gripper reading below this with the fingers shut = nothing between them
HOLE_WORDS = ("hole",)  # the generic word, after the instruction's own (a close wrist view of an opening)


def _flag(ctx, name):
    ctx.mem.setdefault("flags", set()).add(name)
    ctx.note("signal", name)


def _has(ctx, name):
    return name in ctx.mem.get("flags", set())


def _look(ctx, arm, target, height, kind, dx=0.0, dy=0.0, settle=3):
    """Put `arm`'s wrist camera `height` over target (+ dx, dy), looking at target; -> (rgb, cam, self mask) or None."""
    cam_pos = np.asarray(target, dtype=np.float64) + np.array([dx, dy, height])
    got = yield from ctx.call(ctx.rig.solve_view, arm, cam_pos, np.asarray(target, dtype=np.float64) + np.array([0.0, 1e-4, 0.0]), ctx.q[arm],
                              (0.0, 0.8, -0.8, 1.57, -1.57, 2.4, -2.4, 3.14), pool="cpu")
    if got is None:
        ctx.note("look", kind, "no ik")
        return None
    yield from ctx.run({arm: JointMove(got[0], 1.0, v=M.Plan.V_MOVE, tol=0.01, cap=60, what=kind)}, kind)
    for _ in range(settle):
        yield
    rgb = ctx.rgb(WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    sm = S.wrist_self_mask(ctx, arm)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": kind, "arm": arm})
    return rgb, cam, sm


def _key_from_shape(sh):
    """The measured key as a Key (frame lying on the table, length, grasp point)."""
    O = np.array([sh["O"][0], sh["O"][1], KEY_Z])
    zk = -np.array([sh["u_tip"][0], sh["u_tip"][1], 0.0])
    xk = np.array([sh["x_k"][0], sh["x_k"][1], 0.0])
    yk = np.cross(zk, xk)
    K0 = M.frame(np.stack([xk, yk, zk], 1), O)
    grip_zk = 0.5 * (sh["R"] - sh["L"])  # the middle of the key's length (bow edge to tip)
    return M.Key(K0=K0, L=float(sh["L"]), R_bow=float(sh["R"]), w=float(sh["w"]), grip_zk=float(grip_zk),
                 info={"yk_up": bool(yk[2] > 0), "bits": round(sh["bits"] * 1e3, 1)})


def _fail(ctx, why, arms=(0, 1)):
    ctx.result["fail"] = why
    ctx.note("fail", why)
    _flag(ctx, "fail")


@script(r"pick up the (?P<obj>.+?), hand it over to the other hand, insert it into the (?P<hole>.+?),? then turn it\.?$")
def take_insert_turn(ctx, obj, hole):
    kp = phrase_prompts(obj)
    hp = phrase_prompts(hole)
    keys = yield from S.see(ctx, kp, threshold=0.08, min_area=4, max_area=6000)
    holes = yield from S.see(ctx, hp, threshold=0.05, min_area=2, max_area=6000)
    # one mask can answer both prompts (the keyhole scores for "key" too): each is the other's best that the other did not take
    if keys and holes and SG.iou(keys[0].mask, holes[0].mask) > 0.3:
        if keys[0].score >= holes[0].score:
            holes = [h for h in holes if SG.iou(h.mask, keys[0].mask) < 0.3]
        else:
            keys = [k for k in keys if SG.iou(k.mask, holes[0].mask) < 0.3]
    if not keys or not holes:
        _fail(ctx, "not found: " + ("key" if not keys else "keyhole"))
        yield from S.hold(ctx)
        return
    kv, ku = np.nonzero(keys[0].mask)
    kxy = ctx.head.to_plane(ku.mean() + 0.5, kv.mean() + 0.5, KEY_Z)[:2]
    hv, hu = np.nonzero(holes[0].mask)
    hxy = ctx.head.to_plane(hu.mean() + 0.5, hv.mean() + 0.5, HOLE_Z0)[:2]
    A = 0 if kxy[0] < 0 else 1
    B = 1 - A
    st = {"kxy": kxy, "hxy": hxy, "key": None, "hole": None, "plan": None, "hp": list(dict.fromkeys(hp + list(HOLE_WORDS)))}
    ctx.note("head", {"key": np.round(kxy, 3).tolist(), "hole": np.round(hxy, 3).tolist(), "A": A, "hole_prompt": holes[0].prompt})
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": kxy, "theta": 0.0})
    ctx.result["A"] = A
    yield from ctx.parallel(_arm_A(ctx, A, kp, st), _arm_B(ctx, B, st))
    yield from S.hold(ctx)


# ---------------------------------------------------------------------------------------------------------------- A: pick up, hand over
def _arm_A(ctx, A, kp, st):
    got = yield from _look(ctx, A, (st["kxy"][0], st["kxy"][1], KEY_Z), LOOK_H, "key_top")
    if got is None:
        _fail(ctx, "key look")
        return
    rgb, cam, sm = got
    sh, info = yield from ctx.call(V.key_top_job, cam, rgb, kp, sm, st["kxy"], KEY_Z)
    ctx.note("key_top", info, None if sh is None else {"O": np.round(sh["O"], 4).tolist(), "R": round(sh["R"] * 1e3, 1), "L": round(sh["L"] * 1e3, 1),
                                                      "w": round(sh["w"] * 1e3, 1), "bits": round(sh["bits"] * 1e3, 1), "axis_off": round(sh["axis_off"] * 1e3, 2)})
    if sh is None:
        _fail(ctx, "key not measured")
        return
    key = _key_from_shape(sh)
    st["key"] = key
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": key.K0[:2, 3], "theta": 0.0})
    # the meeting pose: with the keyhole as far as it is known now (its heading only matters for B's later turns)
    hole = st["hole"] or M.Hole(p=np.array([st["hxy"][0], st["hxy"][1], HOLE_Z0]), yaw=0.0)
    plan = M.Plan(ctx.arms, A, key, hole, ctx.q_start)
    route = yield from ctx.call(plan.choose, pool="cpu")
    ctx.note("plan", plan.log)
    if route is None:
        _fail(ctx, "no meeting pose")
        yield from S.go_home(ctx, arms=(A,))
        return
    st["plan"] = plan
    _flag(ctx, "planned")
    ra = route["A"]
    G0, T_KA, G1 = ra["G0"], ra["T_KA"], ra["G1"]
    pre = G0[:3, 3] + (0, 0, 0.06)
    q_pre, ok, _ = M.follow(ctx.arms, A, pre, G0[:3, :3], ra["q_g"], iters=60)  # on the planned branch (the carry was checked from it)
    if not ok:
        q_pre, ok = M.solve(ctx.arms, A, pre, G0[:3, :3], ra["q_g"])
    gap = key.w + 2 * 0.012
    yield from ctx.run({A: JointMove(q_pre, 1.0, v=M.Plan.V_MOVE, grip_late=M.open_cmd(gap), what="A_to_key")}, "A_to_key")
    down = M.PosePath(ctx.arms, A, ctx.q[A], M.line_poses(pre, G0[:3, 3], G0[:3, :3], M.Plan.V_DOWN, M.Plan.V_END, 0.015), M.open_cmd(gap), what="A_down")
    yield from ctx.run({A: down}, "A_down")
    yield from ctx.run({A: Grip(None, 0.0, min_t=5, cap=14, ramp=0.12, what="A_close")}, "A_close")
    up = M.PosePath(ctx.arms, A, ctx.q[A], M.line_poses(G0[:3, 3], G0[:3, 3] + (0, 0, plan.A_LIFT), G0[:3, :3], M.Plan.V_DOWN), 0.0, what="A_up")
    yield from ctx.run({A: up}, "A_up")
    if float(ctx.grip[A]) < MISS:
        _fail(ctx, "A missed the key")
        yield from ctx.run({A: Grip(None, 1.0, min_t=2, cap=8, ramp=0.2)}, "A_reopen")
        yield from S.go_home(ctx, arms=(A,))
        return
    yield from ctx.run({A: JointMove(ra["q_roll"], 0.0, v=M.Plan.V_CARRY, tol=0.01, what="A_carry")}, "A_carry")
    yield from ctx.run({A: M.PosePath(ctx.arms, A, ctx.q[A], M.line_poses(G1[:3, 3] + (0, 0, plan.ROLL_UP), G1[:3, 3], G1[:3, :3], 0.008), 0.0,
                                      settle_tol=0.005, cap=6, what="A_to_meet")}, "A_to_meet")
    yield from ctx.run({A: Hold(None, 0.0, n=4)}, "A_settle")
    if float(ctx.grip[A]) < MISS:
        _fail(ctx, "A dropped the key")
        yield from S.go_home(ctx, arms=(A,))
        return
    _flag(ctx, "A_ready")
    yield from S.wait_until(ctx, lambda: _has(ctx, "B_closed") or _has(ctx, "fail"), max_steps=120)
    yield from ctx.run({A: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="A_open")}, "A_open")
    _flag(ctx, "A_open")
    back = M.PosePath(ctx.arms, A, ctx.q[A], M.line_poses(G1[:3, 3], G1[:3, 3] - plan.RETREAT * G1[:3, 0], G1[:3, :3], 0.012), 1.0, what="A_back")
    yield from ctx.run({A: back}, "A_back")
    _flag(ctx, "A_clear")
    yield from ctx.run({A: JointMove(ctx.q_start[A], 1.0, v=M.Plan.V_MOVE, what="A_home")}, "A_home")


# ---------------------------------------------------------------------------------------------------------------- B: look, take, insert, turn
def _arm_B(ctx, B, st):
    side = -1.0 if B == 0 else 1.0
    tgt = (st["hxy"][0], st["hxy"][1], HOLE_Z0)
    v1 = yield from _look(ctx, B, tgt, LOOK_H, "hole_top")
    v2 = yield from _look(ctx, B, tgt, LOOK_H - 0.01, "hole_top2", dx=0.05 * side, dy=-0.03)
    views = [v for v in (v1, v2) if v is not None]
    hole = None
    if views:
        sh, info = yield from ctx.call(V.keyhole_job, [(c, r, m) for r, c, m in views], st["hp"], st["hxy"], HOLE_Z0)
        ctx.note("hole_top", info, None if sh is None else {"c": np.round(sh["c"], 4).tolist(), "z": round(sh["z"] - TZ, 4),
                                                            "yaw": None if sh["yaw"] is None else round(math.degrees(sh["yaw"]), 1)})
        if sh is not None and sh["yaw"] is not None:
            hole = M.Hole(p=np.array([sh["c"][0], sh["c"][1], sh["z"]]), yaw=float(sh["yaw"]), info=info)
            st["hole"] = hole
            if ctx.shell.hook:
                ctx.shell.hook("pose", ctx, {"c": hole.p[:2], "theta": hole.yaw})
    if hole is None:
        _fail(ctx, "keyhole not measured")
        yield from S.go_home(ctx, arms=(B,))
        return
    ok = yield from S.wait_until(ctx, lambda: _has(ctx, "planned") or _has(ctx, "fail"), max_steps=150)
    if _has(ctx, "fail") or st["plan"] is None:
        yield from S.go_home(ctx, arms=(B,))
        return
    plan = st["plan"]
    plan.hole = hole
    route = plan.route
    K_H, d = route["K_H"], route["d"]
    # B's own route with the measured keyhole (the stand-up ends with the bits along the slit)
    rb = None
    for sb in (-1.0, 1.0):
        rb = yield from ctx.call(plan.b_route, sb, K_H, d, ctx.q[B], pool="cpu")
        if rb is not None:
            break
    if rb is None:
        rb = route["B"]
        ctx.note("B route", "kept the first plan")
    GB, T_KB = rb["GB"], rb["T_KB"]
    gap = 0.010 + 2 * 0.012  # around the bow's faces: a key's bow is about a centimetre thick
    yield from ctx.run({B: JointMove(rb["q_pre"], M.open_cmd(gap), v=M.Plan.V_MOVE, what="B_to_meet")}, "B_to_meet")
    yield from S.wait_until(ctx, lambda: _has(ctx, "A_ready") or _has(ctx, "fail"), max_steps=200)
    if _has(ctx, "fail"):
        yield from S.go_home(ctx, arms=(B,))
        return
    p_pre = GB[:3, 3] + plan.PRE_BACK * d
    yield from ctx.run({B: M.PosePath(ctx.arms, B, ctx.q[B], M.line_poses(p_pre, GB[:3, 3], GB[:3, :3], M.Plan.V_DOWN, M.Plan.V_END, 0.02),
                                      M.open_cmd(gap), what="B_in")}, "B_in")
    yield from ctx.run({B: Grip(None, 0.0, min_t=5, cap=14, ramp=0.12, what="B_close")}, "B_close")
    _flag(ctx, "B_closed")
    ctx.note("B_reading", round(float(ctx.grip[B]), 3))
    yield from S.wait_until(ctx, lambda: _has(ctx, "A_clear"), max_steps=30)
    stand = rb["stand"]
    stand.i, stand.t = 0, 0
    yield from ctx.run({B: stand}, "B_stand_up")
    if float(ctx.grip[B]) < MISS:
        _fail(ctx, "B lost the key")
        yield from S.hold(ctx)
        return
    # held by the bow only, bow up, the key settles a little lower between the pads than where they closed (calibrated on held-out
    # runs: without it the tip looks came out 1.5 mm high on average and 0.6 mm short along the slit)
    T_KB = T_KB @ M.frame(np.eye(3), (0.0, 0.0, -SLIDE))
    # over the keyhole, x_k along the slit
    p_axis, syaw = plan.keyhole_axis()
    z_above = plan.z_above()
    G2 = M.key_standing((p_axis[0], p_axis[1], z_above), syaw) @ M.inv(T_KB)
    q2, ok = M.solve(ctx.arms, B, G2[:3, 3], G2[:3, :3], ctx.q[B])
    if not ok:
        _fail(ctx, "no pose over the keyhole")
        yield from S.hold(ctx)
        return
    yield from ctx.run({B: M.SoftJointMove(q2, 0.0, v=M.Plan.V_CARRY_B, tol=0.004, acc=M.Plan.ACC_B, what="B_to_hole")}, "B_to_hole")
    yield from ctx.run({B: Hold(None, 0.0, n=6)}, "B_settle")
    corr = yield from _tip_look(ctx, B, plan, T_KB, G2, p_axis, syaw)
    ok = yield from _insert(ctx, B, plan, T_KB, p_axis, syaw, corr)
    ctx.result["inserted"] = bool(ok)
    yield from _turn(ctx, B, plan, T_KB)


SLIDE = 0.0015  # how much lower the key sits in B's fingers after the stand-up (see _arm_B)
TIP_AIM = 0.0002  # the tip this far along the slit from the round part's centre (the bits pass the slit first)
TIP_MAX = 0.010  # a larger correction is not trusted


def _tip_look(ctx, B, plan, T_KB, G2, p_axis, syaw):
    """B's wrist camera over the keyhole: where the tip really is (the key swings a little in the fingers). -> world xy shift for the
    key's origin that puts the tip on the aimed point, or None."""
    G_now = M.tcp_T(ctx.arms, B, ctx.q[B])
    K_now = G_now @ T_KB
    rgb = ctx.rgb(WR[B]).copy()
    cam = ctx.wrist_cam(B)
    sm = S.wrist_self_mask(ctx, B)
    got = yield from ctx.call(V.tip_job, cam, rgb, K_now, plan.key.L, plan.key.w, sm)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "tip", "arm": B,
                                     "extra": {"K": K_now, "L": plan.key.L, "w": plan.key.w, "tip": got.get("tip", np.zeros(3)) if got else np.zeros(3)}})
        ctx.shell.hook("pose", ctx, {"c": K_now[:2, 3], "theta": 0.0})
    if not got or "tip" not in got:
        ctx.note("tip_look", None if not got else {k: v for k, v in got.items() if k != "line"})
        return None
    c, s_ = math.cos(syaw), math.sin(syaw)
    aim = p_axis[:2] + TIP_AIM * np.array([c, s_])
    corr = aim - np.asarray(got["tip"][:2], dtype=np.float64) + (G_now[:2, 3] - G2[:2, 3])
    cs = (1e3 * (c * corr[0] + s_ * corr[1]), 1e3 * (-s_ * corr[0] + c * corr[1]))
    ctx.note("tip_look", {"tip": np.round(got["tip"], 4).tolist(), "theta": round(math.degrees(got["theta"]), 2), "end_px": round(got["end_px"], 1),
                          "reach0": round(got["reach0"], 1), "corr_slot_mm": [round(cs[0], 2), round(cs[1], 2)]})
    if float(np.linalg.norm(corr)) > TIP_MAX:
        ctx.note("tip_look", "correction too big")
        return None
    return corr


SEARCH = ((0.0, 0.0008), (0.0, -0.0008), (0.0012, 0.0), (-0.0012, 0.0), (0.0, 0.0016), (0.0, -0.0016))  # keyhole frame, m
DEEP = 0.022  # a key stopped this deep below the face is down in the hole (the turn needs it at the bottom)
MAX_DEEP = 0.036  # never deeper than this (the fingers stay above the face)
STEP_LIMIT = 300
LAST_TRY = 40


def _insert(ctx, B, plan, T_KB, p_axis, syaw, corr=None):
    """Guarded descent: tip onto the aimed point just above the face, down until it is in, the bow back over the axis, on down until
    stopped; stopped shallow: up 5 mm, a small shift across / along the slit, again. -> whether the key is down in the hole."""
    c, s_ = math.cos(syaw), math.sin(syaw)
    corr = np.zeros(2) if corr is None else np.asarray(corr, float)
    z_top = float(plan.hole.p[2])
    L = plan.key.L
    z_start = plan.z_above()
    z_touch = z_top + 0.0015 + L
    z_in = z_top - 0.004 + L
    z_str = z_in - 0.012
    z_end = z_top - MAX_DEEP + L
    dz_tcp = float((M.key_standing((p_axis[0], p_axis[1], z_end), syaw) @ M.inv(T_KB))[2, 3] - z_end)
    tcp_at = lambda pos: M.key_standing(pos, syaw) @ M.inv(T_KB)  # noqa: E731
    for k, (ox, oy) in enumerate(((0.0, 0.0),) + SEARCH):
        if ctx.t > STEP_LIMIT - LAST_TRY:
            break
        px, py = p_axis[0] + c * ox - s_ * oy, p_axis[1] + s_ * ox + c * oy
        ax, ay = px + corr[0], py + corr[1]
        Gs = tcp_at((ax, ay, z_start))
        if k > 0:
            p_now = M.tcp_T(ctx.arms, B, ctx.q[B])[:3, 3]
            yield from ctx.run({B: M.PosePath(ctx.arms, B, ctx.q[B], M.line_poses(p_now, Gs[:3, 3], Gs[:3, :3], 0.002), 0.0, settle_tol=0.01, cap=4,
                                              what="B_reseat")}, "B_reseat")
        way = [np.array([ax, ay, min(z_touch, z_start)]), np.array([ax, ay, min(z_in, z_start)]), np.array([px, py, min(z_str, z_start)]),
               np.array([px, py, z_end])]
        cur = np.array([px, py, z_start]) if k == 0 else np.array([ax, ay, z_start])
        keys = []
        for b in way:
            n = int(math.ceil(max(abs(b[2] - cur[2]), float(np.linalg.norm(b[:2] - cur[:2]))) / plan.V_INSERT - 1e-9))
            keys += [cur + (b - cur) * (j / max(n, 1)) for j in range(1, max(n, 1) + 1)]
            cur = b
        R_s = Gs[:3, :3]
        gp = M.GuardedPath(ctx.arms, B, ctx.q[B], [(tcp_at(tuple(kp))[:3, 3], R_s) for kp in keys], 0.0, lag=0.0025, patience=2, what="B_insert")
        yield from ctx.run({B: gp}, "B_insert")
        z_key = float(M.tcp_T(ctx.arms, B, ctx.q[B])[2, 3]) - dz_tcp
        depth = z_top - (z_key - L)
        ctx.note("insert", k, "blocked" if gp.blocked else "free", "depth_mm", round(depth * 1e3, 1))
        if not gp.blocked or depth > DEEP:
            plan.p_in = np.array([px, py, z_key])
            return True
        z_start = z_key + 0.005
    return False


def _turn(ctx, B, plan, T_KB):
    p = getattr(plan, "p_in", None)
    if p is None:
        p = M.tcp_T(ctx.arms, B, ctx.q[B]) @ T_KB
        p = p[:3, 3]
    syaw = plan.hole.yaw
    yield from ctx.run({B: Hold(None, 0.0, n=3)}, "B_insert_settle")
    poses = []
    for k in range(1, plan.TURN_STEPS + 1):
        Gk = M.key_standing((p[0], p[1], p[2] - 0.001), syaw + plan.TURN * k / plan.TURN_STEPS) @ M.inv(T_KB)
        poses.append((Gk[:3, 3], Gk[:3, :3]))
    yield from ctx.run({B: M.PosePath(ctx.arms, B, ctx.q[B], poses, 0.0, settle_tol=0.03, cap=6, what="B_turn")}, "B_turn")
    ctx.note("turned")
    if ctx.shell.hook:  # development: the key's true pose after the turn (the official route has no hook)
        ctx.shell.hook("all", ctx, {"tag": "after_turn"})
    yield from ctx.run({B: Hold(None, 0.0, n=30)}, "B_hold_turned")
