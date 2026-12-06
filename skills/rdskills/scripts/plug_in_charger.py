"""'Plug the <plug> into the <socket>.': find the plug and the socket (power strip) in the head image, measure both with wrist looks
(visual hull: low + top-down look), find which end of the plug carries the blades and where the socket's 2-pin outlets are (slot pairs
in the top-down wrist image), grasp the plug across its body with the hand tilted towards the blades, turn it blades-down, lower it
onto the outlet and push it in, let go, back out, both arms home. When the arm on the socket's side cannot reach the plug, the other
arm first lays it down where both reach (relay), the inserting arm waits beside and then takes it.

Inputs: head and wrist RGB, joints, the instruction, robot and camera calibration, SAM 3 (and monocular depth for the coarse first look).
Nothing here comes from the benchmark's assets or layouts: sizes, heights, blade side and spacing, outlet positions are all measured.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib, skills as S
from ..ground import phrase_prompts, script
from ..motion import Grip, JointMove, Line, safe_joint_move
from . import _plug_in_charger_plan as P
from . import _plug_in_charger_vision as V

WR = calib.WRIST_NAMES
TZ = calib.TABLE_Z

# other names a plug-in power adapter and a multi-outlet socket go by (language knowledge for the open-vocabulary segmenter)
PLUG_WORDS = ("phone charger", "wall adapter", "power adapter")
SOCKET_WORDS = ("socket", "power socket", "extension socket")
V_INSERT = 0.003
PLACE_DROP = 0.003
WAIT_SIDE = 0.22  # the waiting hand stays this far beside the relay spot (each hand's cross beam is 17.4 cm wide)
OUTLET_LOOK_MAX_H = 0.25  # a socket top look from higher than this is too coarse for the slots: look again from ~17 cm


def _prompts(phrase, words):
    out = phrase_prompts(phrase)
    for w in words:
        if w.lower() not in [o.lower() for o in out]:
            out.append(w)
    return out


def _inside(mask, px=3):
    return not (mask[:px].any() or mask[-px:].any() or mask[:, :px].any() or mask[:, -px:].any())


def _fk(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64), R.numpy().astype(np.float64)


def _pose_note(ctx, xy):
    if ctx.shell.hook:  # development record only (truth beside the estimate); never changes behaviour
        ctx.shell.hook("pose", ctx, {"c": np.asarray(xy, dtype=float)})


def _top_image(ctx, est, arm):
    """The wrist image and camera of the top-down look that inspect() ended with (the arm has not moved since), and the object's mask in it."""
    if est is None or not est.views or est.views[-1].name != "top":
        return None
    v = est.views[-1]
    return ctx.rgb(WR[arm]).copy(), ctx.wrist_cam(arm), v.mask


def _look_plug(ctx, found, prompts, arm, only):
    est = yield from S.inspect(ctx, found, prompts, looks=("low", "top"), arm=arm, only_arm=only)
    if est is None or not est.ok:
        ctx.note("plug: no estimate")
        return None
    got = _top_image(ctx, est, arm)
    if got is None:  # the top look did not work: try it alone once more
        est2 = yield from S.inspect(ctx, found, prompts, looks=("top",), arm=arm, only_arm=only)
        got = _top_image(ctx, est2, arm)
    if got is None:
        ctx.note("plug: no top view")
        return {"est": est, "blades": None}
    rgb, cam, mask = got
    z_blade = TZ + 0.5 * est.height  # a plug's blades leave the middle of its end face (category prior; the body lies on a broad side)
    bl = yield from ctx.call(V.find_blades, rgb, cam, mask, z_blade, est.top, np.asarray(est.centre, dtype=np.float64), pool="cpu")
    if bl is None:
        ctx.note("plug: blades not found")
    else:
        ctx.note("blades", {"out": np.round(bl.out, 3).tolist(), "root": np.round(bl.root, 4).tolist(), "spacing_mm": round(1000 * bl.spacing, 1),
                            "len_mm": round(1000 * bl.length, 1), "side_mm": round(1000 * bl.side_len, 1), "score": round(bl.score, 2), **bl.info})
    _pose_note(ctx, est.centre)
    return {"est": est, "blades": bl, "z_blade": z_blade}


def _look_socket(ctx, found, prompts, arm, only):
    import cv2

    est = yield from S.inspect(ctx, found, prompts, looks=("low", "top"), arm=arm, only_arm=only)
    if est is None or not est.ok:
        ctx.note("socket: no estimate")
        return None
    got = _top_image(ctx, est, arm)
    if got is None:
        est2 = yield from S.inspect(ctx, found, prompts, looks=("top",), arm=arm, only_arm=only)
        got = _top_image(ctx, est2, arm)
    if got is None:
        ctx.note("socket: no top view")
        return {"est": est, "slots": []}
    rgb, cam, mask = got
    region = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    slots, info = yield from ctx.call(V.find_slots, rgb, cam, est.top, region, pool="cpu")
    info["cam_h"] = round(float(cam.pos[2] - est.top), 3)
    ctx.note("slots", len(slots), info, [(np.round(s.c, 4).tolist(), round(1000 * s.length, 1), round(1000 * s.width, 1)) for s in slots[:20]])
    if info["cam_h"] > OUTLET_LOOK_MAX_H or not V.outlets(slots):
        # the general top look was planned from a coarse height and can end up far (1 mm per pixel at 40 cm: the 1.6 mm slots blur):
        # one more look straight down at the socket from close by
        s2, i2 = yield from _outlet_look(ctx, est, arm)
        if len(V.outlets(s2)) >= len(V.outlets(slots)):
            slots, info = s2, i2
    _pose_note(ctx, est.centre)
    return {"est": est, "slots": slots, "z_face": est.top}


def _outlet_look(ctx, est, arm):
    """A close top-down look at a measured socket (camera ~17 cm above its face, over its centre) and the slots in it; the image region
    is the socket's measured hull projected into the new view."""
    import cv2

    target = np.array([est.centre[0], est.centre[1], est.top])
    plan = ctx.rig.plan_top_look(arm, target, ctx.q[arm], heights=(0.17, 0.19, 0.15, 0.21))
    if plan is None:
        ctx.note("outlet look: no pose")
        return [], {"why": "no pose"}
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.015, cap=45, what="outlet_look")},
                       "outlet_look")
    yield from ctx.steps(2)
    rgb, cam = ctx.rgb(WR[arm]).copy(), ctx.wrist_cam(arm)
    u, v, d = cam.project(est.points)
    ok = d > 0.02
    region = np.zeros(rgb.shape[:2], np.uint8)
    if ok.sum() >= 3:
        hull = cv2.convexHull(np.stack((u[ok], v[ok]), 1).astype(np.float32))
        cv2.fillConvexPoly(region, np.round(hull).astype(np.int32), 1)
        region = cv2.dilate(region, np.ones((15, 15), np.uint8))
    slots, info = yield from ctx.call(V.find_slots, rgb, cam, est.top, region.astype(bool), pool="cpu")
    info["cam_h"] = round(float(cam.pos[2] - est.top), 3)
    ctx.note("outlet look slots", len(slots), info)
    return slots, info


def _strip_dist(est, xy):
    """Distance from a table point to the socket's footprint rectangle (0 inside)."""
    c, s = math.cos(est.yaw), math.sin(est.yaw)
    d = np.asarray(xy, dtype=float) - np.asarray(est.centre)
    lx, ly = abs(c * d[0] + s * d[1]) - 0.5 * est.size[0], abs(-s * d[0] + c * d[1]) - 0.5 * est.size[1]
    return float(math.hypot(max(lx, 0.0), max(ly, 0.0)))


def _pick(ctx, arm, g):
    """Pre-grasp -> along the approach to the grasp -> close -> lift. -> gripper reading after closing."""
    arms = ctx.arms
    yield from ctx.run({arm: safe_joint_move(arms, arm, ctx.q[arm], g["q_pre"], 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.02, cap=80, what="to_pre")}, "to_pre")
    p0, _ = _fk(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p0, g["tcp"], torch.tensor(g["R"], dtype=torch.float32), 1.0, v=0.012, v_end=0.004, end_len=0.015, cap=40,
                                  what="descend")}, "descend")
    yield from ctx.run({arm: Grip(None, 0.0, min_t=6, cap=20, ramp=0.08, what="close")}, "close")
    reading = float(ctx.grip[arm])
    p0, _ = _fk(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p0, p0 + np.array([0.0, 0.0, P.LIFT]), torch.tensor(g["R"], dtype=torch.float32), 0.0, v=0.012, cap=30,
                                  what="lift")}, "lift")
    ctx.note("picked", arm, round(reading, 3), round(float(ctx.grip[arm]), 3))
    return reading


def _insert(ctx, arm, ins):
    """Carry (turning the plug blades-down on the way) to above the outlet, down, push in slowly, let go, back out along the hand."""
    arms = ctx.arms
    R1 = torch.tensor(ins["R"], dtype=torch.float32)
    hi = ins["tcp"] + np.array([0.0, 0.0, P.HIGH + P.PRESS])
    p0, R0 = _fk(ctx, arm)
    m = Line(arms, arm, ctx.q[arm], p0, hi, R0, 0.0, v=0.012, R1=ins["R"], eased=True, lim=0.06, cap=150, what="carry")
    if not m.ok:
        ctx.note("carry: joint move")
        m = JointMove(ins["q_hi"], 0.0, v=0.08, tol=0.015, cap=90, what="carry_j")
    yield from ctx.run({arm: m}, "carry")
    p0, _ = _fk(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p0, ins["tcp"] + np.array([0.0, 0.0, P.PRE_INSERT + P.PRESS]), R1, 0.0, v=0.01, cap=30, what="down")}, "down")
    p0, _ = _fk(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p0, ins["tcp"], R1, 0.0, v=V_INSERT, v_end=V_INSERT, settle_tol=0.004, cap=30, what="insert")}, "insert")
    p, _ = _fk(ctx, arm)
    ctx.note("inserted", {"dz_mm": round(1000 * float(p[2] - ins["tcp"][2]), 1), "dxy_mm": round(1000 * float(np.linalg.norm(p[:2] - ins["tcp"][:2])), 2)})
    yield from ctx.run({arm: Grip(None, 1.0, min_t=4, cap=12, ramp=0.15, what="release")}, "release")
    p0, R0 = _fk(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p0, p0 - P.BACK * ins["R"][:, 0] + np.array([0.0, 0.0, 0.02]), R1, 1.0, v=0.012, cap=25, what="back")}, "back")


def _give(ctx, plan, flag):
    """Relay, giving arm: take the plug, lay it down on the spot, let go, rise, go home. Records where the plug was laid down."""
    a, arms = plan.giver, ctx.arms
    yield from _pick(ctx, a, plan.give)
    pa = plan.place
    Rg = torch.tensor(plan.give["R"], dtype=torch.float32)
    p0, _ = _fk(ctx, a)
    over = pa["tcp"] + np.array([0.0, 0.0, 0.08])
    up = np.array([p0[0], p0[1], max(p0[2], over[2])])
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p0, up, Rg, 0.0, v=0.012, cap=30, what="rise")}, "rise")
    m = Line(arms, a, ctx.q[a], up, over, Rg, 0.0, v=0.012, R1=pa["R"], eased=True, lim=0.06, cap=150, what="to_spot")
    if not m.ok:
        q_sh, ok = arms.follow(a, P.T(over), P.T(pa["R"]), pa["q_g"], iters=40)
        m = JointMove(q_sh if ok else pa["q_l"], 0.0, v=0.08, tol=0.02, cap=80, what="to_spot_j")
    yield from ctx.run({a: m}, "to_spot")
    p0, _ = _fk(ctx, a)
    Rp = torch.tensor(pa["R"], dtype=torch.float32)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p0, pa["tcp"] + np.array([0.0, 0.0, PLACE_DROP]), Rp, 0.0, v=0.012, v_end=0.004, settle_tol=0.02, cap=25,
                                what="lower")}, "lower")
    # where the plug now lies: the planned spot moved by the hand's actual offset (fingers centre it across, the table sets its height)
    p, R = _fk(ctx, a)
    d = p - pa["tcp"]
    Xc = -R[:, 1]
    yaw_x = math.atan2(Xc[1], Xc[0])
    flag["placed"] = (np.array([plan.spot[0] + d[0], plan.spot[1] + d[1]]), np.array([-math.sin(yaw_x), math.cos(yaw_x)]))
    ctx.note("placed", {"dx_mm": round(1000 * float(d[0]), 1), "dy_mm": round(1000 * float(d[1]), 1), "yaw": round(math.degrees(yaw_x), 1)})
    yield from ctx.run({a: Grip(None, 1.0, min_t=4, cap=12, ramp=0.15, what="let_go")}, "let_go")
    p0, _ = _fk(ctx, a)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p0, p0 - 0.04 * pa["R"][:, 0] + np.array([0.0, 0.0, 0.04]), Rp, 1.0, v=0.012, settle_tol=0.03, cap=15,
                                what="up")}, "up")
    flag["up"] = True
    yield from S.go_home(ctx, arms=(a,))
    flag["home"] = True


def _take(ctx, plan, flag, z_blade, outlets, z_face):
    """Relay, inserting arm: wait beside the spot (high), then take the plug where it was laid down and insert it."""
    a, arms = plan.arm, ctx.arms
    tb = plan.grasp
    side = 1.0 if a == 1 else -1.0
    wait_p = tb["tcp"] - P.PRE * tb["R"][:, 0] + np.array([WAIT_SIDE * side, 0.0, 0.08])
    q_wait, ok = arms.solve(a, P.T(wait_p), P.T(tb["R"]), tb["q_pre"], seeds=32, iters=50)
    if ok:
        yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], q_wait, 1.0, via=ctx.shell.q_wide[a], v=0.13, tol=0.03, cap=80, what="wait_pose")}, "wait_pose")
    yield from S.wait_until(ctx, lambda: flag.get("up", False), max_steps=400)
    if "placed" in flag:  # the plug's root where the giving hand actually laid it down
        root, ydir = flag["placed"]
        fr = P.frame_flat(root, z_blade, ydir)
    else:
        fr = P.frame_flat(plan.spot[:2], z_blade, np.array([-math.sin(math.radians(plan.spot[2])), math.cos(math.radians(plan.spot[2]))]))
    g = P.plan_grasp(arms, a, fr, plan.hold, ctx.q[a]) or tb
    ins = P.plan_insert(arms, a, outlets, z_face, plan.hold, g["q_l"]) or plan.insert
    yield from _pick(ctx, a, g)
    yield from _insert(ctx, a, ins)


@script(r"^plug the (?P<obj>.+?) into the (?P<dst>.+?)\.?$")
def plug_in(ctx, obj, dst):
    p_prompts = _prompts(obj, PLUG_WORDS)
    s_prompts = _prompts(dst, SOCKET_WORDS)
    yield from S.observe_pose(ctx)
    # several names for the same thing: the object most of them find wins (a look-alike, or a bit of the robot at the image edge, that
    # one name scores alone loses)
    socks = yield from S.see(ctx, s_prompts, consensus=True, threshold=0.1)
    plugs = yield from S.see(ctx, p_prompts, consensus=True, threshold=0.08)
    yield from S.scene(ctx)
    # the head camera sees the whole reachable table: a hand-sized thing cut by the image border is not on it (it is the robot's own
    # arm reaching into the view, or off the table)
    socks = [f for f in socks if _inside(f.mask)] or socks
    plugs = [f for f in plugs if _inside(f.mask)] or plugs
    if not socks or not plugs:
        ctx.note("not found", len(socks), len(plugs))
        ctx.result["fail"] = "not found"
        yield from S.finish(ctx)
        return
    sock = socks[0]
    plugs = [f for f in plugs if (f.mask & sock.mask).sum() < 0.3 * f.mask.sum()] or plugs
    plug = plugs[0]
    a_s = 0 if sock.xy[0] < 0 else 1
    a_p = 0 if plug.xy[0] < 0 else 1
    if a_s != a_p:
        rp, rs = yield from ctx.parallel(_look_plug(ctx, plug, p_prompts, a_p, True), _look_socket(ctx, sock, s_prompts, a_s, True))
    else:
        rp = yield from _look_plug(ctx, plug, p_prompts, a_p, False)
        rs = yield from _look_socket(ctx, sock, s_prompts, a_s, False)
    if rp is None or rs is None or rp.get("blades") is None:
        ctx.result["fail"] = "perception"
        yield from S.finish(ctx)
        return
    est_p, bl, z_blade = rp["est"], rp["blades"], rp["z_blade"]
    est_s, z_face = rs["est"], rs["z_face"]
    # the plug's own blade spacing picks the outlet (a 2-pin pair, not a pin and the earth slot beside it); a weak blade side (the
    # winning side's evidence under twice the runner-up's) or an odd spacing falls back to a household plug's spacing range
    spacing = bl.spacing if bl.score >= 2.0 and np.isfinite(bl.spacing) and V.PIN_SPACING_RANGE[0] <= bl.spacing <= V.PIN_SPACING_RANGE[1] else None
    outs = V.outlets(rs["slots"], spacing=spacing, spacing_tol=0.003) if spacing else []
    if not outs:
        outs = V.outlets(rs["slots"], spacing=None)
    if not outs:
        ctx.result["fail"] = "no outlet"
        yield from S.finish(ctx)
        return
    c_s = np.asarray(est_s.centre)
    outs.sort(key=lambda o: float(np.linalg.norm(o.c - c_s)))  # the middle one first (most room around it)
    ctx.note("outlets", [(np.round(o.c, 4).tolist(), round(1000 * o.spacing, 1), round(o.score, 2)) for o in outs])
    ctx.result["outlets"] = len(outs)
    # the plug's frame on the table (body outline and blade side from the top look; the hull's outline takes the thin blades in, so
    # only its height is used); the hand holds the body at its middle (y) and centred across it (x)
    ydir = -bl.out
    length = bl.length
    xdir = np.array([ydir[1], -ydir[0]])  # Xc = Yc x Zc
    lat = float(bl.lat @ xdir)  # the blades' midpoint beside the body's centre line (both seen in the same top view)
    root = np.asarray(bl.root, dtype=np.float64)
    flat = P.frame_flat(root, z_blade, ydir)
    hold_xy = (-lat, 0.5 * length)
    ctx.note("plug frame", {"root": np.round(root, 4).tolist(), "ydir": np.round(ydir, 3).tolist(), "len_mm": round(1000 * length, 1), "lat_mm": round(1000 * lat, 1),
                            "h_mm": round(1000 * est_p.height, 1), "z_face": round(z_face, 4)})
    obst, _ = S.obstacles_except(ctx, plug.mask)
    plan = yield from ctx.call(P.plan_all, ctx.arms, ctx.q_start, flat, hold_xy, outs, z_face, a_s, obst if len(obst) else None,
                               lambda xy: _strip_dist(est_s, xy), pool="cpu")
    ctx.note("plan", plan.mode, plan.arm, plan.giver, plan.info, None if plan.insert is None else (plan.insert["k"], plan.insert["flip"]), plan.spot)
    ctx.result["mode"] = plan.mode
    if plan.mode == "none":
        ctx.result["fail"] = "no plan"
        yield from S.finish(ctx)
        return
    if plan.mode == "direct":
        a = plan.arm
        other = 1 - a
        yield from ctx.parallel(_direct(ctx, plan), S.go_home(ctx, arms=(other,)))
    else:
        flag = {}
        yield from ctx.parallel(_give(ctx, plan, flag), _take(ctx, plan, flag, z_blade, outs, z_face))
    yield from S.finish(ctx)


def _direct(ctx, plan):
    yield from _pick(ctx, plan.arm, plan.grasp)
    yield from _insert(ctx, plan.arm, plan.insert)
