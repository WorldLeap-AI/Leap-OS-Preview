"""'Hold the pen holder with one hand, place all pens into it with the other hand, then put it back down.'

One hand (the one on the container's side) measures the container (wrist low + top looks), takes it from the side, lifts it and holds
it up where the other hand can reach over it. At the same time the other hand looks down at the pens from above (one wrist view: each
pen's axis, length, width profile, and which end is the narrow writing end), then takes them one by one: from above across the pen, a
few cm past its middle towards the wide end, lifts it, turns the hand 90 deg about the closing axis so that the pen stands writing end
down, carries it over the opening and lets go with the hand just above the rim. When the head camera sees no pen left on the table, the
holding hand puts the container back down, opens fully, slides back, and both hands go home.
Everything comes from the instruction and the images (helpers: scripts/_fill_pen_holder.py).
"""

import math

import numpy as np
import torch

from .. import calib, grasp as G, skills as S
from ..ground import phrase_prompts, script
from ..motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move
from . import _fill_pen_holder as H

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
HOLD_LIFT = 0.04  # the container is held this far above the table ("hold ... then put it back down")
PEN_LIFT = 0.05  # a pen is lifted this much, then stood up while rising faster than its end swings down
CONF_LOOK = 0.03  # below this (or when the pen's mask touched the image border) the writing end is checked again in a closer top look
T_LAST_PEN = 820  # no new pen after this step (the step limit is in the episode, not here: put down + home take ~120 steps)
T_PUT_DOWN = 960  # the container goes back down by this step whatever is left


def _in_workspace(xy):
    """The table in front of the arms, where they work (the robot's own grippers at rest are outside it)."""
    return abs(float(xy[0])) <= 0.45 and float(xy[1]) >= -0.30


class Shared:
    """What the two hands tell each other."""

    def __init__(self):
        self.box = None  # _fill_pen_holder.Container (where it is now)
        self.ready = False  # held up, still: the other hand may come
        self.failed = False  # the container could not be taken
        self.sticks = None  # the pens measured from above
        self.done = False  # no more pens will come
        self.down = False
        self.was_held = False
        self.above = 0.03  # how far above the rim a pen being brought in must stay (pens already in stick out)


def _fk(ctx, a):
    p, R = ctx.arms.fk(a, ctx.q[a])
    return p.numpy().astype(np.float64), R.numpy().astype(np.float64)


def _line(ctx, a, p1, R1=None, grip=0.0, v=0.008, lim=0.035, what="line", **kw):
    """A Cartesian line from the present pose (rotation slerped to R1); if the IK cannot follow it, a slow joint move to the end."""
    p0, R0 = _fk(ctx, a)
    m = Line(ctx.arms, a, ctx.q[a], p0, p1, R0, grip, v=v, R1=R1, lim=lim, cap=kw.pop("cap", 120), what=what, **kw)
    if not m.ok:
        Rt = torch.as_tensor(R0 if R1 is None else R1, dtype=torch.float32)
        q, ok = ctx.arms.solve(a, tuple(np.asarray(p1, dtype=np.float64)), Rt, ctx.q[a], seeds=24, iters=60)
        if not ok:
            return None
        m = JointMove(q, grip, v=lim, tol=0.015, cap=150, what=what + "_joint")
    return m


@script(r"hold the (?P<holder>[a-z ]+?) with one hand,? (?:and )?(?:place|put) all (?:the )?(?P<things>[a-z]+) (?:in|into) it with the other hand")
def fill_holder(ctx, holder, things):
    hp = phrase_prompts(holder)
    tp = H.thing_prompts(things)
    yield from S.observe_pose(ctx)
    hf = yield from S.see(ctx, hp, consensus=True, threshold=0.1)
    pf = yield from S.see(ctx, tp, threshold=0.1)
    yield from S.scene(ctx)
    if not hf:
        ctx.result["fail"] = "no container"
        yield from S.hold(ctx)
    box_f = hf[0]
    pens = [f for f in pf if (f.mask & box_f.mask).sum() < 0.3 * f.mask.sum()]
    ests = (yield from S.estimate_all(ctx, pens)) if pens else []
    keep = [(f, e) for f, e in zip(pens, ests) if e.ok and 0.05 <= e.size[0] <= 0.32 and e.size[0] >= 2.0 * e.size[1] and _in_workspace(e.centre)]
    ctx.note("pens seen", len(pf), "kept", len(keep))
    ha = 1 if box_f.xy[0] >= 0.0 else 0  # the hand on the container's side holds it; the other one brings the pens
    sh = Shared()
    sh.prompts = tp
    yield from ctx.parallel(_holder_hand(ctx, sh, ha, box_f, hp), _pen_hand(ctx, sh, 1 - ha, [e for _, e in keep], tp))
    ctx.result.update(held=bool(sh.was_held), put_down=bool(sh.down))
    yield from S.finish(ctx)


# ---------------------------------------------------------------------- the holding hand


def _holder_hand(ctx, sh, a, found, prompts):
    est = yield from S.inspect(ctx, found, prompts, looks=("low", "top"), arm=a, only_arm=True)
    held = None
    for attempt in range(2):
        if est is None or not est.ok:
            break
        sh.box = H.container_of(est)
        ctx.note("container", np.round(sh.box.centre, 4).tolist(), "h", round(sh.box.height, 4), "r_in", round(sh.box.r_in, 4), "r_out", round(sh.box.r_out, 4))
        cands = yield from ctx.call(H.container_grasps, est, a, pool="cpu")
        held = yield from S.pick(ctx, est, arm=a, only_arm=True, cands=cands, lift=HOLD_LIFT, retries=1, v_down=0.010)
        if held is not None:
            break
        yield from S.retreat(ctx, a)
        again = yield from S.see(ctx, prompts, consensus=True, threshold=0.1)
        if not again:
            break
        est = yield from S.inspect(ctx, again[0], prompts, looks=("low", "top"), arm=a, only_arm=True)
    if held is None:
        sh.failed = True
        ctx.note("container: no grasp")
        yield from S.retreat(ctx, a)
        return False
    # where to hold it up: here, or nearer the middle (the other hand must reach over it, clear of the pens still lying there)
    yield from S.wait_until(ctx, lambda: sh.sticks is not None, max_steps=40)
    pts = np.concatenate([st.pts for st in sh.sticks]) if sh.sticks else np.zeros((0, 2))
    comfort = np.array([0.08 if a == 1 else -0.08, -0.08])
    box0 = sh.box.moved(np.r_[0.0, 0.0, 0.0])
    spot = yield from ctx.call(H.hold_spot, ctx.arms, a, 1 - a, ctx.q.clone(), held.plan.pos, held.plan.R, box0, pts, HOLD_LIFT, comfort, pool="cpu")
    ctx.note("hold spot", None if spot is None else {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v) for k, v in spot.items() if k not in ("q", "R")})
    if spot is not None and (spot["k"] != 0 or spot["dyaw_deg"] != 0):
        m = _line(ctx, a, spot["p"], R1=spot["R"] if spot["dyaw_deg"] != 0 else None, v=0.008, lim=0.03, eased=True, what="carry_container")
        if m is not None:
            yield from ctx.run({a: m}, "carry_container")
    yield from ctx.steps(3)
    # where the container is now: the hand's motion since the grasp (a turn about the vertical + a shift) applied to its axis
    p, Rn = _fk(ctx, a)
    Rg = np.asarray(held.plan.R.numpy(), dtype=np.float64)
    D = Rn @ Rg.T
    dyaw = math.atan2(D[1, 0], D[0, 0])
    c_now = p[:2] + H.rotz(dyaw)[:2, :2] @ (box0.centre - np.asarray(held.plan.pos[:2], dtype=np.float64))
    box = H.Container(c_now, box0.bottom + (p[2] - float(held.plan.pos[2])), box0.height, box0.r_in, box0.r_out)
    box.held = True
    sh.box = box
    sh.ready = sh.was_held = True
    ctx.note("holding", np.round(box.centre, 4).tolist(), "bottom", round(box.bottom - TZ, 4), "grip", round(float(ctx.grip[a]), 3))
    yield from S.wait_until(ctx, lambda: sh.done or ctx.t > T_PUT_DOWN)
    sh.ready = False
    yield from _put_down(ctx, a, sh)
    sh.down = True
    yield from S.go_home(ctx, arms=(a,))
    return True


def _put_down(ctx, a, sh):
    """Lower the container onto the table, open fully (fingertips are narrower than the pads: a half-open hand drags it), slide back
    level, then up."""
    p, R = _fk(ctx, a)
    dz = sh.box.bottom - (TZ + 0.002)
    m = _line(ctx, a, p - np.array([0.0, 0.0, dz + 0.01]), v=0.006, v_end=0.003, end_len=0.02, what="put_down", lim=0.03, cap=50)
    hist = []

    def landed():  # the arm has stopped short of the target: the container stands on the table
        hist.append(ctx.q[a].clone())
        return "landed" if len(hist) > 6 and float((hist[-1] - hist[-4]).abs().max()) < 0.002 and _fk(ctx, a)[0][2] < p[2] - dz + 0.012 else None

    if m is not None:
        yield from ctx.run({a: m}, "put_down", until=landed)
    yield from ctx.run({a: Grip(None, 1.0, min_t=8, cap=16, ramp=0.08, what="let_go")}, "let_go")
    yield from ctx.steps(3)
    p, R = _fk(ctx, a)
    ad = np.array([R[0, 0], R[1, 0], 0.0])
    ad /= np.linalg.norm(ad) + 1e-9
    m = _line(ctx, a, p - 0.09 * ad, grip=1.0, v=0.008, what="slide_back")
    if m is not None:
        yield from ctx.run({a: m}, "slide_back")
    p, _ = _fk(ctx, a)
    m = _line(ctx, a, p + np.array([0.0, 0.0, 0.06]), grip=1.0, v=0.012, what="up")
    if m is not None:
        yield from ctx.run({a: m}, "up")


# ---------------------------------------------------------------------- the pen hand


def _pen_hand(ctx, sh, a, ests, prompts):
    sticks = yield from _overview(ctx, a, ests, prompts)
    sh.sticks = sticks
    # the other hand is measuring the container: knowing where it is lets the first pen be chosen and planned with it in mind
    yield from S.wait_until(ctx, lambda: sh.box is not None or sh.failed, max_steps=25)
    placed, gone = 0, 0
    for round_ in range(3):
        todo = list(sticks)
        while todo:
            st = _order(sh, a, todo)[0]  # chosen afresh each time: where the container will be is known only after a while
            todo.remove(st)
            if ctx.t > T_LAST_PEN or sh.failed and sh.box is None:
                break
            others = [o for o in sticks if o is not st]
            ok = yield from _place_one(ctx, sh, a, st, placed, others, prompts)
            placed += ok is True
            gone += ok is not None
        if ctx.t > T_LAST_PEN:
            break
        yield from S.retreat(ctx, a)
        sticks = yield from _leftovers(ctx, sh, a, prompts)
        ctx.note("round", round_, "placed", placed, "left on the table", len(sticks))
        if not sticks:
            break
    ctx.result.update(placed=placed)
    sh.done = True
    yield from S.go_home(ctx, arms=(a,))


def _order(sh, a, sticks):
    """Which pen first: those lying where the container may be held up (near it, or between it and the middle of the table on its side),
    which the hand could not reach past it later; then the wide ones, while the opening is empty."""
    if sh.box is None or sh.ready or not sticks:
        return sorted(sticks, key=lambda s: -s.width)
    comfort = np.array([0.08 if a == 0 else -0.08, -0.08])
    seg = [sh.box.centre + t * (comfort - sh.box.centre) for t in np.linspace(0.0, 1.0, 6)]

    def near(st):
        P = st.pts if len(st.pts) else st.centre[None]
        return min(float(np.min(np.linalg.norm(P - c, axis=1))) for c in seg) < sh.box.r_out + 0.11

    return sorted(sticks, key=lambda s: (not near(s), -s.width))


def _overview(ctx, a, ests, prompts, height_hint=None):
    """One top-down wrist view over all the pens: -> [Stick] measured there (axis, length, width, narrow end); pens the head saw but the
    view did not show come from their head estimate with an unknown end (looked at again before they are taken)."""
    pts = [e.points[:, :2] for e in ests if e.ok]
    if not pts:
        return []
    P = np.concatenate(pts)
    lo, hi = P.min(0) - 0.03, P.max(0) + 0.03
    c, ext = 0.5 * (lo + hi), hi - lo
    need = max(float(ext.max()) / 2 / 0.75, float(ext.min()) / 2 / 0.56) + 0.03
    obst, _ = S.obstacles_except(ctx, None)
    got = None
    for hh in (float(np.clip(need, 0.22, 0.40)), 0.30, 0.25):
        got = yield from ctx.call(ctx.rig.solve_view, a, np.array([c[0], c[1], TZ + hh]), np.array([c[0], c[1] + 1e-4, TZ]), ctx.q[a].clone(),
                                  rolls=(0.0, 1.57, -1.57, 3.14, 0.8, -0.8, 2.4, -2.4), seeds=16, iters=50, obstacles=obst, pool="cpu")
        if got is not None:
            break
    sticks = []
    if got is not None:
        yield from ctx.run({a: safe_joint_move(ctx.arms, a, ctx.q[a], got[0], 1.0, via=ctx.shell.q_wide[a], v=0.13, tol=0.015, cap=60, what="overview")}, "overview")
        yield from ctx.steps(2)
        rgb, cam = ctx.rgb(WR[a]).copy(), ctx.wrist_cam(a)
        res = yield from ctx.call(H.sticks_job, cam, rgb, prompts, S.wrist_self_mask(ctx, a))
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "overview", "arm": a})
        for st, _ in res:
            if not any(H.same_stick(st, o) for o in sticks):
                sticks.append(st)
    for e in ests:  # thickness from the head estimate; pens the view missed
        ce = np.array(e.centre)
        near = [st for st in sticks if np.linalg.norm(st.centre - ce) < 0.04]
        if near:
            near[0].height = float(np.clip(e.height, 0.006, 0.035))
            continue
        d = np.array([math.cos(e.yaw), math.sin(e.yaw)])
        st = H.Stick(ce, d, float(e.size[0]), float(e.size[1]), float(np.clip(e.height, 0.006, 0.035)), 0.0, e.points[:, :2][:: max(1, len(e.points) // 300)])
        st.info["need_look"] = True
        sticks.append(st)
    ctx.note("sticks", [{"c": np.round(st.centre, 3).tolist(), "d": np.round(st.d, 2).tolist(), "L": round(st.length, 3), "w": round(st.width, 4),
                         "h": round(st.height, 3), "conf": round(st.conf, 2), **{k: st.info.get(k) for k in ("prompt", "end_w", "need_look", "border")}} for st in sticks])
    return sticks


def _look_stick(ctx, a, st, prompts, height=0.25):
    """A closer top-down look at one pen (its narrow end was unclear): -> the re-measured Stick or None."""
    c = st.centre
    obst, _ = S.obstacles_except(ctx, None)
    got = yield from ctx.call(ctx.rig.solve_view, a, np.array([c[0], c[1], TZ + height]), np.array([c[0], c[1] + 1e-4, TZ]), ctx.q[a].clone(),
                              rolls=(0.0, 1.57, -1.57, 3.14, 0.8, -0.8), seeds=16, iters=50, obstacles=obst, pool="cpu")
    if got is None:
        return None
    yield from ctx.run({a: safe_joint_move(ctx.arms, a, ctx.q[a], got[0], 1.0, via=ctx.shell.q_wide[a], v=0.13, tol=0.015, cap=60, what="look_pen")}, "look_pen")
    yield from ctx.steps(2)
    rgb, cam = ctx.rgb(WR[a]).copy(), ctx.wrist_cam(a)
    res = yield from ctx.call(H.sticks_job, cam, rgb, prompts, S.wrist_self_mask(ctx, a))
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "pen", "arm": a})
    best = None
    for s2, _ in res:
        dist = float(np.linalg.norm(s2.centre - st.centre))
        if dist < 0.05 and (best is None or dist < best[0]):
            best = (dist, s2)
    if best is None:
        return None
    s2 = best[1]
    s2.height = st.height
    ctx.note("pen re-measured", {"c": np.round(s2.centre, 3).tolist(), "L": round(s2.length, 3), "conf": round(s2.conf, 2), "end_w": s2.info.get("end_w"),
                                 "same_end": bool(float(s2.d @ st.d) > 0) if not st.info.get("need_look") else None})
    return s2


def _place_one(ctx, sh, a, st, k, others, prompts):
    """Take one pen, stand it up, put it into the held container. -> True (let go over the opening), False (could not: it is where it was
    or nearby), None (nothing tried)."""
    arms = ctx.arms
    if st.conf < CONF_LOOK or st.info.get("need_look") or st.info.get("border"):
        s2 = yield from _look_stick(ctx, a, st, prompts)
        if s2 is not None and (not s2.info.get("border") or st.info.get("need_look") or s2.conf > st.conf):
            st = s2
    pts = [o.pts for o in others if len(o.pts)]
    others_pts = np.concatenate(pts) if pts else np.zeros((0, 2))
    cands = H.stick_grasps(st, others_pts)
    if not cands:
        ctx.note("pen: no room for the fingers", np.round(st.centre, 3).tolist())
        return None
    obst = None
    if sh.box is not None and sh.box.held:
        Pb, _ = H.body_np(arms, 1 - a, ctx.q[1 - a])
        tall = H.Container(sh.box.centre, sh.box.bottom, sh.box.height + sh.above, sh.box.r_in, sh.box.r_out)
        obst = np.concatenate([tall.points(), Pb])
    got = yield from _pick_stick(ctx, a, st, cands, obst, prompts, others_pts, check=_upright_check(ctx, sh, a, st, k))
    if got is None:
        return False
    plan, reading, st = got
    g = plan.g
    off = float(g.info.get("off", 0.03))
    B = 0.5 * st.length + off  # from the fingers to the narrow end
    ex = plan.extra
    ctx.note("pen held", {"reading": round(reading, 3), "off": round(off, 3), "B": round(B, 3), "L": round(st.length, 3), "planned": ex is not None,
                          "move": None if ex is None else ex["move"]})

    def dropped():
        return "dropped" if float(ctx.grip[a]) < 0.004 else None

    # stand it up while rising (narrow end down), straight into the turn it goes over the opening with
    p, R = _fk(ctx, a)
    if ex is not None:
        R_up, z_up, v_h = ex["R"], ex["z_up"], ex["v_h"]
    else:
        v_h = np.asarray(plan.R.numpy(), dtype=np.float64).T @ (np.array([g.pos[0], g.pos[1], TZ + 0.5 * st.height]) - np.asarray(plan.pos, dtype=np.float64))
        Rt = H.turn_rot(R, st.d)
        z_up = p[2] + 0.12
        if sh.box is not None:
            z_up = max(z_up, sh.box.top + (HOLD_LIFT if not sh.box.held else 0.0) + B + sh.above - float((Rt @ v_h)[2]))
        up = yield from ctx.call(H.plan_stand_up, arms, a, ctx.q[a].clone(), p, Rt, z_up, pool="cpu")
        if up is None:
            ctx.note("pen: cannot stand it up here")
            yield from _set_down(ctx, a)
            return False
        R_up = up[0]
    m = _line(ctx, a, np.array([p[0], p[1], z_up]), R1=R_up, v=0.012, lim=0.04, what="stand_up")
    if m is None:
        ctx.note("pen: cannot stand it up here")
        yield from _set_down(ctx, a)
        return False
    why = yield from ctx.run({a: m}, "stand_up", until=dropped)
    if why:
        ctx.note("pen dropped while standing it up")
        return False
    # the container must be held up (the other hand)
    yield from S.wait_until(ctx, lambda: sh.ready or sh.failed or ctx.t > T_PUT_DOWN - 60)
    if not sh.ready:
        if sh.failed and sh.box is not None:
            box = sh.box  # it could not be held: fill it where it stands (best effort)
        else:
            yield from _set_down(ctx, a)
            return False
    else:
        box = sh.box
    p, R = _fk(ctx, a)
    ins = None
    dpsis = sorted(np.radians(np.arange(-180, 180, 15)), key=abs)
    for kk in (k, k + 1, k + 2, k + 3):
        ins = yield from ctx.call(H.plan_insert, arms, a, ctx.q[a].clone(), R, v_h, B, box, None, 1 - a, ctx.q[1 - a].clone(), half=0.5 * st.width,
                                  keep=2.0, dpsis=dpsis, above=sh.above, floor_gap=_floor_gap(kk), slot_off=H.slot_offset(box, kk, st), pool="cpu")
        if ins is not None:
            break
    if ins is None:
        ctx.note("pen: no way over the opening")
        yield from _set_down(ctx, a)
        return False
    ctx.note("insert plan", {"slot": ins["slot"], "k": kk, "dpsi": ins["dpsi_deg"], "z_rel": round(ins["p_rel"][2] - TZ, 3), "raised": ins["raised"],
                             "tip_above_floor": ins["tip_above_floor"], "centre": np.round(box.centre, 4).tolist(), "above": round(sh.above, 3)})
    # up (if needed), across (turning about the vertical only if the plan says so), down, let go, up past the pen's top, back
    p, _ = _fk(ctx, a)
    if p[2] < ins["p_above"][2] - 0.005:
        m = _line(ctx, a, np.array([p[0], p[1], ins["p_above"][2]]), v=0.012, lim=0.04, what="carry_up")
        if m is not None:
            why = yield from ctx.run({a: m}, "carry_up", until=dropped)
            if why:
                return False
    m = _line(ctx, a, ins["p_above"], R1=ins["R"] if abs(ins["dpsi_deg"]) > 0.1 else None, v=0.012, lim=0.04, eased=True, what="carry_over")
    if m is None:
        m = JointMove(ins["q_above"], 0.0, v=0.04, tol=0.015, cap=150, what="carry_over_joint")
    why = yield from ctx.run({a: m}, "carry_over", until=dropped)
    if why:
        ctx.note("pen dropped on the way")
        return False
    m = _line(ctx, a, ins["p_rel"], v=0.008, v_end=0.004, end_len=0.02, lim=0.03, what="lower_in")
    if m is not None:
        yield from ctx.run({a: m}, "lower_in")
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="let_go")}, "let_go")
    yield from ctx.steps(2)
    sh.above = max(sh.above, st.length - (box.height - 0.008) + 0.01)  # what now sticks out of the opening
    p, R = _fk(ctx, a)
    m = _line(ctx, a, p + np.array([0.0, 0.0, max(0.05, st.length - B + 0.03)]), grip=1.0, v=0.015, what="rise")
    if m is not None:
        yield from ctx.run({a: m}, "rise")
    p, R = _fk(ctx, a)
    ah = np.array([R[0, 0], R[1, 0]])
    ah /= np.linalg.norm(ah) + 1e-9
    m = _line(ctx, a, p + np.array([-0.08 * ah[0], -0.08 * ah[1], 0.02]), grip=1.0, v=0.015, what="back_off")
    if m is not None:
        yield from ctx.run({a: m}, "back_off")
    return True


def _floor_gap(k):
    """How far above the floor the k-th stick's lower end is let go: the first two stand side by side on a free floor, later ones come
    down onto the others (a higher release does not push on them)."""
    return 0.008 if k % 4 in (0, 1) else 0.03


def _upright_check(ctx, sh, a, st, k):
    """For the grasp planner: does this grasp let the pen be stood up straight into a turn that goes over the opening? (the container
    where it is held, or where it will be: here, lifted). Runs in a worker thread: everything it needs is copied now."""
    if sh.box is None:
        return None
    box = sh.box if sh.box.held else sh.box.moved(np.r_[0.0, 0.0, HOLD_LIFT])
    b = 1 - a
    q_b = ctx.q[b].clone() if sh.box.held else ctx.shell.q_wide[b].clone()
    above, arms, st_ = sh.above, ctx.arms, st
    off = H.slot_offset(box, k, st)
    fg = _floor_gap(k)

    def check(o):
        axis_pt = np.array([o.g.pos[0], o.g.pos[1], TZ + 0.5 * st_.height])
        B = 0.5 * st_.length + float(o.g.info.get("off", 0.03))
        return H.plan_upright(arms, a, o.q_lift, o.R.numpy(), o.pos, axis_pt, st_.d, B, float(o.lift[2]), box, off, st_, b, q_b, above=above, floor_gap=fg)

    return check


def _pick_stick(ctx, a, st, cands, obstacles, prompts, others_pts, retries=1, check=None):
    """Grasp a lying pen from above (plans: _fill_pen_holder.plan_stick_pick), close, lift by PEN_LIFT. The gripper reading (it follows
    the fingers) near 0 = missed or slipped: open, back up, look at the pen again, another grasp. -> (plan, reading, Stick) or None."""
    arms = ctx.arms
    used = []
    for tries in range(retries + 1):
        plan = yield from ctx.call(H.plan_stick_pick, arms, a, cands, ctx.q.clone(), tuple(used), PEN_LIFT, 0.07, obstacles=obstacles, check=check, pool="cpu")
        if plan is None:
            ctx.note("pen: no reachable grasp", len(cands), "candidates")
            return None
        used.append((plan.g.pos, plan.g.ang))
        ctx.note("pen pick plan", plan.info)
        oc = G.open_cmd(plan.g.half)
        yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], plan.q_pre, oc, via=ctx.shell.q_wide[a], v=0.13, tol=0.02, cap=70, what="to_pre",
                                               obstacles=obstacles)}, "to_pre")
        yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pre, plan.pos, plan.R, oc, plan.q, v=0.012, lim=0.08, v_end=0.005, end_len=0.02,
                                            settle_tol=0.01, cap=40, what="down")}, "down")
        yield from ctx.run({a: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
        yield from ctx.run({a: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
        why = "missed" if float(ctx.grip[a]) < 0.010 else None
        if why is None:
            why = yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=0.010, lim=0.05, cap=60, what="lift")},
                                     "lift", until=lambda: "slipped" if float(ctx.grip[a]) < 0.008 else None)
        if not why:
            return plan, float(ctx.grip[a]), st
        ctx.note("pen pick:", why, round(float(ctx.grip[a]), 3))
        p, R = _fk(ctx, a)
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
        yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.06]), R, 1.0, 0.012, cap=12, what="up")}, "up")
        if tries >= retries or ctx.t > T_LAST_PEN + 40:
            return None
        s2 = yield from _look_stick(ctx, a, st, prompts)  # it may have been pushed
        if s2 is not None and float(np.linalg.norm(s2.centre - st.centre)) > 0.004:
            if float(s2.d @ st.d) < 0 and s2.conf < st.conf:
                s2.flip()  # keep the end decided from the better view
            st, used = s2, []
            cands = H.stick_grasps(st, others_pts)
            if not cands:
                return None
    return None


def _set_down(ctx, a):
    """A pen that cannot go in: lower the hand and let go on the table where it is (it is picked up again later)."""
    p, _ = _fk(ctx, a)
    m = _line(ctx, a, np.array([p[0], p[1], max(TZ + 0.13, p[2] - 0.08)]), v=0.01, what="set_down")
    if m is not None:
        yield from ctx.run({a: m}, "set_down")
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="let_go")}, "let_go")
    yield from S.retreat(ctx, a)


def _leftovers(ctx, sh, a, prompts):
    """Pens still lying on the table (head camera; things in or above the container do not count) -> [Stick] (re-measured from above)."""
    pf = yield from S.see(ctx, prompts, threshold=0.12)
    if sh.box is not None:
        b = sh.box
        tall = H.Container(b.centre, b.bottom, b.height + 0.12, b.r_in, b.r_out + 0.015)
        region = ctx.head.silhouette(tall.points(step=0.01), dilate=6)
        pf = [f for f in pf if (f.mask & region).sum() < 0.3 * f.mask.sum()]
    if not pf:
        return []
    yield from S.scene(ctx)
    ests = yield from S.estimate_all(ctx, pf)
    ests = [e for e in ests if e.ok and 0.05 <= e.size[0] <= 0.32 and e.size[0] >= 2.0 * e.size[1] and _in_workspace(e.centre)]
    if not ests:
        return []
    return (yield from _overview(ctx, a, ests, prompts))
