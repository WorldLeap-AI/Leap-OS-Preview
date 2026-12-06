"""'Hold the pen holder with one hand, place all pens into it with the other hand, then put it back down.'

One hand (the one on the container's side) measures the container (wrist low + top looks), takes it from the side deep into the open
hand (its near side against the palm, the wrist camera just above its near rim: how the human demonstrations hold it), lifts it and
holds it up in front of the robot where the other hand can reach over it from the far side. At the same time the other hand looks down at the pens from above (one wrist view: each
pen's axis, length, width profile, and which end is the narrow writing end), then takes them one by one: from above across the pen, a
few cm past its middle towards the wide end, lifts it, turns the hand 90 deg about the closing axis so that the pen stands writing end
down, carries it over the opening and lets go with the hand just above the rim. When the pen hand has gone through every pen (the head
camera's look for pens left on the table between rounds) it goes home; the holding hand puts the container back down, opens fully,
slides back and goes home. The end is skills.work_until_done: the head camera looks (from home) for pens still lying on the table; if
there are, the container is taken up again for them; when there are none, the hands stay home.
Everything comes from the instruction and the images (helpers: scripts/_fill_pen_holder.py).
"""

import math

import numpy as np
import torch

from .. import calib, grasp as G, skills as S
from ..ground import phrase_prompts, script
from ..kin import hand_rot
from ..motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move
from . import _fill_pen_holder as H

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
HOLD_LIFT = 0.04  # the container is held this far above the table ("hold ... then put it back down")
PEN_LIFT = 0.05  # a pen is lifted this much, then stood up while rising faster than its end swings down
CONF_LOOK = 0.03  # below this (or when the pen's mask touched the image border) the writing end is checked again in a closer top look
V_TURN = 0.05  # joint speed limit (rad/step) while a pen in the hand is stood up and carried
MIN_IN = 0.045  # a pen that stops with its lower end at least this far below the rim is let go there (it stays in, leaning)
MAX_TRIES = 9  # places in the opening tried by feel for one pen
FEEL_FIRM = 2.5  # once the pen's lower end is inside the opening the contact limits are this many times higher
FEEL_HOLD = 0.0006  # rad: the holding arm's joints pushed this far off where they rested = the pen presses on the container
FEEL_LAG = 0.002  # m: the lowering hand this much further behind its command than in free motion = held up
LEAN_FAR = math.radians(20)  # a pen taken with the hand leaning more than this and no way planned from there is first brought nearer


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
        self.half = None  # the holding hand's finger half gap (from its reading) while it holds
        self.back = 0.09  # how far the holding hand slides back after letting go, to be clear of the container
        self.lengths = []  # the pens' lengths and thicknesses as the head camera measured them (for planning before the wrist looks)
        self.heights = []
        self.corr = None  # the container's placement corrections for this episode (_fill_pen_holder.explore)
        self.placed_now = 0  # pens let go in the opening in this round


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


def _pens_on_table(ctx, tp, box_f=None, box=None):
    """The head camera's pens lying on the table (not in or above the container) -> [(Found, Estimate)]."""
    pf = yield from S.see(ctx, tp, threshold=0.1)
    if box is not None:  # things in or above the container do not count (as _leftovers)
        tall = H.Container(box.centre, box.bottom, box.height + 0.12, box.r_in, box.r_out + 0.015)
        region = ctx.head.silhouette(tall.points(step=0.01), dilate=6)
        pf = [f for f in pf if (f.mask & region).sum() < 0.3 * f.mask.sum()]
    elif box_f is not None:
        pf = [f for f in pf if (f.mask & box_f.mask).sum() < 0.3 * f.mask.sum()]
    if not pf:
        return []
    yield from S.scene(ctx)
    ests = yield from S.estimate_all(ctx, pf)
    return [(f, e) for f, e in zip(pf, ests) if e.ok and 0.05 <= e.size[0] <= 0.32 and e.size[0] >= 2.0 * e.size[1] and _in_workspace(e.centre)]


@script(r"hold the (?P<holder>[a-z ]+?) with one hand,? (?:and )?(?:place|put) all (?:the )?(?P<things>[a-z]+) (?:in|into) it with the other hand")
def fill_holder(ctx, holder, things):
    hp = phrase_prompts(holder)
    tp = H.thing_prompts(things)
    yield from S.observe_pose(ctx)
    hf = yield from S.see(ctx, hp, consensus=True, threshold=0.1)
    nap = 8  # [src:hand-set] no container seen: look again after 8 steps, then 16, 32 ... (at most 200), never giving up
    while not hf:
        ctx.result["fail"] = "no container"
        yield from ctx.steps(nap)
        nap = min(2 * nap, 200)
        hf = yield from S.see(ctx, hp, consensus=True, threshold=0.1)
    ctx.result.pop("fail", None)
    box_f = hf[0]
    keep = yield from _pens_on_table(ctx, tp, box_f=box_f)
    ctx.note("pens kept", len(keep))
    ha = 1 if box_f.xy[0] >= 0.0 else 0  # the hand on the container's side holds it; the other one brings the pens
    corr = H.explore(ctx)
    ctx.note("container corrections", {k: round(v, 4) for k, v in corr.items()})
    state = {"rounds": 0, "stuck": False, "sh": None}

    def hold_and_fill(ests, box_found):
        sh = Shared()
        sh.prompts = tp
        sh.corr = corr
        sh.lengths = [float(e.size[0]) for e in ests]
        sh.heights = [float(e.height) for e in ests]
        state["sh"] = sh
        yield from ctx.parallel(_holder_hand(ctx, sh, ha, box_found, hp), _pen_hand(ctx, sh, 1 - ha, ests, tp))
        ctx.result.update(held=bool(sh.was_held), put_down=bool(sh.down))
        return sh

    yield from hold_and_fill([e for _, e in keep], box_f)

    def check(c):
        """Done = no pen lying on the table any more (head camera) and the container put back down."""
        sh_ = state["sh"]
        if sh_.was_held and not sh_.down:
            return False, ("put down",)
        if state["stuck"]:  # the last round could not take a single pen in: what the camera still sees there is left lying
            return True, None
        pts = [np.r_[np.asarray(st.centre, dtype=np.float64), TZ + 0.01] for st in (sh_.sticks or [])]  # [src:hand-set] 1 cm up
        if pts and not S.at_home(c):  # from home it judges what it sees there (the hands are not taken out again on every look)
            ok, share = S.head_sees(c, np.array(pts))
            if not ok:
                c.note("check: head view blocked", round(share, 2))
                yield from S.observe_pose(c)
        left = yield from _pens_on_table(c, tp, box=sh_.box)
        c.note("check: pens on the table", len(left))
        if left:
            return False, ("pens", left)
        return True, None

    def repair(c, what):
        if what[0] == "put down":  # (a round ended with the container still held: put it down)
            sh_ = state["sh"]
            yield from _put_down(c, ha, sh_)
            sh_.down = True
            return True
        state["rounds"] += 1
        again = yield from S.see(c, hp, consensus=True, threshold=0.1)
        if not again:
            return False
        before = c.result.get("placed", 0)
        sh_ = yield from hold_and_fill([e for _, e in what[1]], again[0])
        if not sh_.placed_now:
            state["stuck"] = True
        c.result["placed"] = before + sh_.placed_now
        return True

    yield from S.work_until_done(ctx, check, repair)


# ---------------------------------------------------------------------- the holding hand


def _comfort(hold_arm):
    """Where the container is held up if it has to be moved: in front of the robot, a little to the holding arm's side (where the
    human demonstrations hold it)."""
    return np.array([0.07 if hold_arm == 1 else -0.07, -0.13])


def _deep_pick(ctx, a, est, cands):
    """Take the container deep into the open hand: over it, down with the fingers either side of it, forward until the palm meets its
    near side, close, lift. -> (Held or None, why: None | 'no plan' | 'missed' | 'slipped')."""
    arms = ctx.arms
    plan = yield from ctx.call(H.plan_deep_pick, arms, a, cands, ctx.q.clone(), HOLD_LIFT, pool="cpu")
    if plan is None:
        return None, "no plan"
    ctx.note("pick plan", plan.info)
    own = est.points[:: max(1, len(est.points) // 400)]
    yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], plan.q_hover, 1.0, via=ctx.shell.q_wide[a], v=0.13, tol=0.02, cap=70, what="to_over", obstacles=own,
                                           obstacle_margin=0.01)}, "to_over")
    yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.hover, plan.pre, plan.R, 1.0, plan.q_pre, v=0.012, lim=0.08, v_end=0.005, end_len=0.02, settle_tol=0.01,
                                        cap=40, what="down_over")}, "down_over")
    yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pre, plan.pos, plan.R, 1.0, plan.q, v=0.004, lim=0.08, settle_tol=0.006, cap=14, what="seat")}, "seat")
    yield from ctx.run({a: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
    yield from ctx.run({a: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
    ref = float(ctx.grip[a])
    why = "missed" if ref < S.SLIP_READ else None
    if why is None:
        why = yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], plan.pos, plan.lift, plan.R, 0.0, plan.q_lift, v=0.010, lim=0.05, cap=60, what="lift")}, "lift",
                                 until=lambda: "slipped" if float(ctx.grip[a]) < S.SLIP_READ else None)
    if not why:
        ctx.note("pick: holding", round(float(ctx.grip[a]), 3), "deep")
        return S.Held(a, plan, est, float(ctx.grip[a]), 1), None
    ctx.note("pick:", why, round(float(ctx.grip[a]), 3))
    p, R = _fk(ctx, a)
    yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.09]), R, 1.0, 0.012, cap=14, what="up")}, "up")
    return None, why


def _take_container(ctx, a, est, attempt):
    """Take the container up. First deep into the open hand, against the palm, wrist camera up (the demonstrations' hold: it cannot
    turn in the hand about the line between the fingers); if the arm cannot reach such a grasp, pinched between the pads high on its
    sides as before. -> Held or None."""
    cands = yield from ctx.call(H.deep_grasps, est, a, all_sides=attempt >= 2, pool="cpu")
    if cands:
        held, why = yield from _deep_pick(ctx, a, est, cands)
        if held is not None or why != "no plan":
            return held
        ctx.note("container: no deep grasp within reach", len(cands), "candidates")
    cands = yield from ctx.call(H.container_grasps, est, a, all_sides=attempt >= 2, pool="cpu")
    flips = (math.pi,) if attempt < 2 else (0.0, math.pi)  # pinched: wrist camera down first (nothing of the hand above the rim)
    held = yield from S.pick(ctx, est, arm=a, only_arm=True, cands=cands, lift=HOLD_LIFT, retries=1, v_down=0.010, flips=flips)
    return held


def _holder_hand(ctx, sh, a, found, prompts):
    est = yield from S.inspect(ctx, found, prompts, looks=("low", "top"), arm=a, only_arm=True)
    held = None
    for attempt in range(4):  # keep trying to take it up (a fresh look, then any side); pens only ever go into it while it is held
        if est is None or not est.ok:
            break
        sh.box = H.container_of(est, sh.corr)
        ctx.note("container", np.round(sh.box.centre, 4).tolist(), "h", round(sh.box.height, 4), "r_in", round(sh.box.r_in, 4), "r_out", round(sh.box.r_out, 4),
                 "attempt", attempt)
        held = yield from _take_container(ctx, a, est, attempt)
        if held is not None:
            break
        yield from S.retreat(ctx, a)
        again = yield from S.see(ctx, prompts, consensus=True, threshold=0.1)
        if not again:
            break
        est = yield from S.inspect(ctx, again[0], prompts, looks=("low", "top"), arm=a, only_arm=True)
    if held is None:  # it could not be held: no pen goes into it (the other hand puts back what it holds); both hands go home
        sh.failed = True
        ctx.note("container: no grasp")
        yield from S.retreat(ctx, a)
        return False
    deep = held.plan.g.kind == "deep"
    if deep:  # seated against the palm, midway between the fingers: where it is now follows from the hand
        g = held.plan.g
        sh.box = H.Container(H.seated_centre(held.plan), sh.box.bottom, sh.box.height, sh.box.r_in, sh.box.r_out, False, sh.box.floor_dz)
        sh.back = max(0.09, float(g.info["depth"]) + calib.TIP + float(g.info["near"]) + 0.02)
    sh.half = 0.5 * calib.gap_of_reading(float(ctx.grip[a]))
    ctx.note("container held", {"deep": deep, "reading": round(float(ctx.grip[a]), 3), "half": round(sh.half, 4), "centre": np.round(sh.box.centre, 4).tolist(),
                               **({k: held.plan.g.info.get(k) for k in ("depth", "lat", "w", "near", "far")} if deep else {})})
    if ctx.shell.hook:  # development record only: the true pose beside the seated estimate
        ctx.shell.hook("pose", ctx, {"c": sh.box.centre, "what": "seated"})
    # where to hold it up: here, or nearer the middle (the other hand must reach over it, clear of the pens still lying there)
    yield from S.wait_until(ctx, lambda: sh.sticks is not None, max_steps=40)
    pts = np.concatenate([st.pts for st in sh.sticks]) if sh.sticks else np.zeros((0, 2))
    comfort = _comfort(a)
    box0 = sh.box.moved(np.r_[0.0, 0.0, 0.0])
    # [src:measured] a held pen's lower end below the fingers, for the longest pen measured (head camera, then the wrist look: the place
    #   must let every pen to come in): half its length + the grasp's offset past the middle ([src:hand-set] 3 cm, as _place_one);
    #   was a fixed 11.5 cm
    lens = [st.length for st in sh.sticks] if sh.sticks else sh.lengths
    b_typ = 0.5 * float(max(lens)) + 0.03 if lens else None
    spot = None
    if b_typ is not None:
        spot = yield from ctx.call(H.hold_spot, ctx.arms, a, 1 - a, ctx.q.clone(), held.plan.pos, held.plan.R, box0, pts, HOLD_LIFT, comfort, b_typ, half_h=sh.half, pool="cpu")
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
    box = H.Container(c_now, box0.bottom + (p[2] - float(held.plan.pos[2])), box0.height, box0.r_in, box0.r_out, False, box0.floor_dz)
    box.held = True
    sh.box = box
    sh.ready = sh.was_held = True
    ctx.note("holding", np.round(box.centre, 4).tolist(), "bottom", round(box.bottom - TZ, 4), "grip", round(float(ctx.grip[a]), 3))
    yield from S.wait_until(ctx, lambda: sh.done)  # the pen hand has gone through every pen (no step count)
    sh.ready = False
    yield from _put_down(ctx, a, sh)
    sh.down = True
    yield from S.go_home(ctx, arms=(a,))  # as V5R: straight home from the put-down; the script's check then looks from there
    return True


def _put_down(ctx, a, sh):
    """Lower the container onto the table, open fully (fingertips are narrower than the pads: a half-open hand drags it), slide back
    level until the fingers are clear of it, then up. Where: here, if the arm can make that slide back from here; else first as far
    forward along the hand as it takes (held deep, the hand must come back about 9 cm; near the arm's own base it could not, went
    straight up with the container still between its fingers and the pens' tops under its wrist camera, and tipped it over)."""
    arms = ctx.arms
    p, R = _fk(ctx, a)
    Rt = torch.as_tensor(R, dtype=torch.float32)
    ad = np.array([R[0, 0], R[1, 0], 0.0])
    ad /= np.linalg.norm(ad) + 1e-9
    dz = sh.box.bottom - (TZ + 0.002)
    down = np.array([0.0, 0.0, dz])
    lying = [st.pts for st in (sh.sticks or []) if len(st.pts)]
    lying = np.concatenate(lying) if lying else np.zeros((0, 2))
    c_rel = sh.box.centre - p[:2]
    fwd = None
    def reach(q, p0, p1):  # can the arm follow the straight line p0 -> p1 from q? -> (q at p1, ok)
        n = max(1, int(math.ceil(float(np.linalg.norm(p1 - p0)) / 0.025)))
        for k in range(1, n + 1):
            q, ok = arms.follow(a, tuple(p0 + (p1 - p0) * k / n), Rt, q, iters=40)
            if not ok:
                return q, False
        return q, True

    for s_ in (0.0, 0.03, 0.06, 0.09, sh.back + 0.02):
        q1, ok1 = reach(ctx.q[a], p, p + ad * s_)
        q2, ok2 = reach(q1, p + ad * s_, p + ad * s_ - down) if ok1 else (q1, False)
        q3, ok3 = reach(q2, p + ad * s_ - down, p + ad * (s_ - sh.back) - down) if ok2 else (q2, False)
        if not (ok1 and ok2 and ok3):
            continue
        c = p[:2] + ad[:2] * s_ + c_rel
        if s_ > 0 and len(lying) and float(np.min(np.linalg.norm(lying - c, axis=1))) < sh.box.r_out + 0.03:  # not onto a pen lying there
            continue
        fwd = s_
        break
    ctx.note("put down", {"forward": fwd, "back": round(sh.back, 3)})
    if fwd:
        m = _line(ctx, a, p + ad * fwd, v=0.008, lim=0.03, eased=True, what="carry_container")
        if m is not None:
            yield from ctx.run({a: m}, "carry_container")
            yield from ctx.steps(2)
        p, R = _fk(ctx, a)
    m = _line(ctx, a, p - np.array([0.0, 0.0, dz + 0.01]), v=0.006, v_end=0.003, end_len=0.02, what="put_down", lim=0.03, cap=50)
    hist = []

    def landed():  # the arm has stopped short of the target: the container stands on the table
        hist.append(ctx.q[a].clone())
        return "landed" if len(hist) > 6 and float((hist[-1] - hist[-4]).abs().max()) < 0.002 and _fk(ctx, a)[0][2] < p[2] - dz + 0.012 else None

    if m is not None:
        yield from ctx.run({a: m}, "put_down", until=landed)
    # where the container stands now: it moved with the hand (no turn on the way down), its base on the table (the check after this
    # looks for pens outside it there, not where it was held)
    p_set, _ = _fk(ctx, a)
    sh.box = H.Container(p_set[:2] + c_rel, float(TZ), sh.box.height, sh.box.r_in, sh.box.r_out, False, sh.box.floor_dz)
    ctx.note("container set down at", np.round(sh.box.centre, 4).tolist())
    yield from ctx.run({a: Grip(None, 1.0, min_t=8, cap=16, ramp=0.08, what="let_go")}, "let_go")
    yield from ctx.steps(3)
    p, R = _fk(ctx, a)
    ad = np.array([R[0, 0], R[1, 0], 0.0])
    ad /= np.linalg.norm(ad) + 1e-9
    for part in (1.0, 0.75, 0.5):  # as far back as the arm can go; then up
        m = _line(ctx, a, p - part * sh.back * ad, grip=1.0, v=0.008, what="slide_back")
        if m is not None:
            yield from ctx.run({a: m}, "slide_back")
            break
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
            nxt = _order(sh, a, todo)  # chosen afresh each time: where the container will be is known only after a while
            if not nxt:  # every pen left lies near the container the other hand is taking: wait until it is held up
                yield from S.wait_until(ctx, lambda: sh.ready or sh.failed)
                nxt = _order(sh, a, todo) or todo
            st = nxt[0]
            todo = [o for o in todo if o is not st]
            if sh.failed:
                break
            others = [o for o in sticks if o is not st]
            ok = yield from _place_one(ctx, sh, a, st, placed, others, prompts)
            placed += ok is True
            gone += ok is not None
        if sh.failed:
            break
        yield from S.retreat(ctx, a)
        sticks = yield from _leftovers(ctx, sh, a, prompts)
        ctx.note("round", round_, "placed", placed, "left on the table", len(sticks))
        if not sticks:
            break
    ctx.result.update(placed=placed)
    sh.placed_now = placed
    sh.done = True
    yield from S.go_home(ctx, arms=(a,))  # as V5R: home after the last pen; the script's check then looks from there


def _order(sh, a, sticks):
    """Which pen next: the wide ones first, while the opening is empty. Until the container is held up, only pens well away from it and
    from the way it may be carried (the other hand is taking it there: two hands at one place knocked it over or closed on nothing in
    2 of 10 held-out layouts); [] if there is none such: wait."""
    out = sorted(sticks, key=lambda s: -s.width)
    if sh.box is None or sh.ready or sh.failed:
        return out
    comfort = _comfort(1 - a)
    seg = [sh.box.centre + t * (comfort - sh.box.centre) for t in np.linspace(0.0, 1.0, 6)]

    def far(st):
        P = st.pts if len(st.pts) else st.centre[None]
        return min(float(np.min(np.linalg.norm(P - c, axis=1))) for c in seg) > sh.box.r_out + 0.13

    return [st for st in out if far(st)]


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
        # [src:measured] the pens are measured on the plane through their middle: half their thickness (head estimates) above the table
        z_plane = TZ + 0.5 * float(np.median([e.height for e in ests if e.ok]))
        res = yield from ctx.call(H.sticks_job, cam, rgb, prompts, S.wrist_self_mask(ctx, a), z_plane)
        if ctx.shell.hook:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "overview", "arm": a})
        for st, _ in res:
            if not any(H.same_stick(st, o) for o in sticks):
                sticks.append(st)
    h_med = float(np.median([e.height for e in ests if e.ok]))
    for st in sticks:  # [src:measured] thickness: the head estimate's (below); a pen no estimate matches gets the median of the others
        st.height = float(np.clip(h_med, 0.006, 0.035))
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
    res = yield from ctx.call(H.sticks_job, cam, rgb, prompts, S.wrist_self_mask(ctx, a), TZ + 0.5 * float(st.height))  # [src:measured] its middle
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
    for nearer in (False, True):
        got = yield from _pick_stick(ctx, a, st, cands, obst, prompts, others_pts, check=_upright_check(ctx, sh, a, st, k))
        if got is None:
            if ctx.mem.get("stick_why") == "no plan" and not nearer and not st.info.get("raked"):
                # out of reach however the hand leans along it: pull it nearer with the closed fingertips; it is found and measured
                # again when the table is looked over for what is left
                yield from _rake_near(ctx, a, st, others_pts)
                st.info["raked"] = True
            return False
        plan, reading, st = got
        if nearer or plan.extra is not None or abs(plan.tilt) < LEAN_FAR:
            break
        # taken with the hand leaning far over (a pen at the far edge of reach) and no way planned from there: stood up from such a
        # grasp the hand ends pitched up and cannot carry the pen over the opening (held-out: all 3 "no way" of 10 layouts were
        # such pens). So it is first carried nearer, lying as it is, put down, and taken again with the hand upright.
        st2 = yield from _bring_near(ctx, sh, a, st, plan, others_pts)
        if st2 is None:
            break
        if st2.info.get("need_look"):  # let fall from a hand turned upright: see where and how it lies now
            s3 = yield from _look_stick(ctx, a, st2, prompts)
            if s3 is None:
                return False  # not seen there: it is found again when the table is looked over
            if float(s3.d @ st2.d) < 0 and s3.conf < st.conf:
                s3.flip()  # keep the end decided from the better view
            st2 = s3
        st = st2
        cands = H.stick_grasps(st, others_pts)
        if not cands:
            return False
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
    m = None
    if ex is not None and sh.ready:
        # the container is held already: stand it up on the way, ending 8 cm short of the opening at the carry height
        pa = ex["ins"]["p_above"]
        d = pa[:2] - p[:2]
        n = float(np.linalg.norm(d))
        way = np.array([pa[0] - 0.08 * d[0] / max(n, 1e-6), pa[1] - 0.08 * d[1] / max(n, 1e-6), pa[2]]) if n > 0.08 else np.array([p[0], p[1], pa[2]])
        m = Line(arms, a, ctx.q[a], p, way, R, 0.0, v=0.014, R1=R_up, lim=V_TURN, cap=150, what="stand_up_go")
        if not m.ok:
            m = None
    if m is None:
        m = _line(ctx, a, np.array([p[0], p[1], z_up]), R1=R_up, v=0.014, lim=V_TURN, what="stand_up")
    if m is None:
        ctx.note("pen: cannot stand it up here")
        yield from _set_down(ctx, a)
        return False
    why = yield from ctx.run({a: m}, "stand_up", until=dropped)
    if why:
        ctx.note("pen dropped while standing it up")
        return False
    # the container must be held up (the other hand)
    yield from S.wait_until(ctx, lambda: sh.ready or sh.failed)
    if not sh.ready:  # not held up (could not be taken): the pen goes back on the table, never into a container on the table
        yield from _set_down(ctx, a)
        return False
    box = sh.box
    p, R = _fk(ctx, a)
    ins = None
    dpsis = sorted(np.radians(np.arange(-180, 180, 15)), key=abs)
    for kk in (k, k + 1, k + 2, k + 3):
        ins = yield from ctx.call(H.plan_insert, arms, a, ctx.q[a].clone(), R, v_h, B, box, None, 1 - a, ctx.q[1 - a].clone(), half=0.5 * st.width,
                                  keep=2.0, dpsis=dpsis, above=sh.above, floor_gap=_floor_gap(kk), slot_off=H.slot_offset(box, kk, st), half_b=sh.half,
                                  pool="cpu")
        if ins is not None:
            break
    if ins is None:
        ctx.note("pen: no way over the opening")
        yield from _set_down(ctx, a)
        return False
    ctx.note("insert plan", {"slot": ins["slot"], "k": kk, "dpsi": ins["dpsi_deg"], "z_rel": round(ins["p_rel"][2] - TZ, 3), "raised": ins["raised"], "face": ins.get("face"),
                             "tip_above_floor": ins["tip_above_floor"], "centre": np.round(box.centre, 4).tolist(), "above": round(sh.above, 3)})
    # up (if needed), across (turning about the vertical only if the plan says so), down, let go, up past the pen's top, back
    p, _ = _fk(ctx, a)
    if p[2] < ins["p_above"][2] - 0.005:
        m = _line(ctx, a, np.array([p[0], p[1], ins["p_above"][2]]), v=0.012, lim=0.04, what="carry_up")
        if m is not None:
            why = yield from ctx.run({a: m}, "carry_up", until=dropped)
            if why:
                return False
    m = _line(ctx, a, ins["p_above"], R1=ins["R"] if abs(ins["dpsi_deg"]) > 0.1 else None, v=0.016, lim=V_TURN, eased=True, what="carry_over")
    if m is None:
        m = JointMove(ins["q_above"], 0.0, v=V_TURN, tol=0.015, cap=150, what="carry_over_joint")
    why = yield from ctx.run({a: m}, "carry_over", until=dropped)
    if why:
        ctx.note("pen dropped on the way")
        return False
    # Down by feel (_lower_feel): the hand stops as soon as the pen meets something. Stopped with its lower end well inside (on the
    # floor, or wedged between the pens already in): it is let go there. Stopped at the top (on the end of a pen that is in, or on
    # the rim): it is not pushed on - a pen pressed down onto another one's end pushed the container round in the holding fingers
    # however it was held (held-out truth: 5 of 10 third pens) - but lifted a little, moved a few mm and lowered again, like
    # feeling for the gap: first around where it touched (outwards first: the tops of the pens that are in lean over the middle),
    # then the other places in the opening. No place found: the pen goes back on the table.
    R_ins = np.asarray(ins["R"], dtype=np.float64)
    Rt_ins = torch.as_tensor(R_ins, dtype=torch.float32)
    t_tip = R_ins @ v_h  # axis point at the hand, relative to the TCP; the lower end is B below it
    ah = R_ins[:2, 0] / (np.linalg.norm(R_ins[:2, 0]) + 1e-9)
    uh = R_ins[:2, 1] / (np.linalg.norm(R_ins[:2, 1]) + 1e-9)
    slot0, xy0 = np.asarray(ins["slot"][:2], dtype=np.float64), np.asarray(ins["p_rel"][:2], dtype=np.float64)
    z_rel, z_low, z_above = float(ins["p_rel"][2]), float(ins["z_low"]), float(ins["p_above"][2])
    z_firm = box.top - 0.010 - float(t_tip[2]) + B  # TCP height at which the lower end is 1 cm inside
    Mb = H.hand_model(arms, 1 - a, ctx.q[1 - a], sh.half)
    r_max = box.r_in - 0.5 * min(st.width, st.height) - 0.002
    places = H.feel_places(box, slot0, ah, uh, H.slot_alternatives(box, kk, st)[1:])
    n_try, placed_in, best, lost = 0, False, None, False
    for slot in places:
        if n_try >= MAX_TRIES:
            break
        if n_try:  # hop to the next place: up a little (right over the tops if it is far), across
            if float(np.linalg.norm(slot - box.centre)) > r_max:
                continue
            p, _ = _fk(ctx, a)
            xy = xy0 + (slot - slot0)
            far = float(np.linalg.norm(xy - p[:2])) > 0.016
            z_hop = z_above if far else min(z_above, p[2] + 0.008)
            q1, ok1 = arms.follow(a, (xy[0], xy[1], z_hop), Rt_ins, ctx.q[a], iters=40)
            q2, ok2 = arms.follow(a, (xy[0], xy[1], z_rel), Rt_ins, q1, iters=40)
            if not (ok1 and ok2):
                continue
            M2 = H.hand_model(arms, a, q2, 0.5 * st.width)
            if H.gap2(M2, Mb) < 0.004 or H.hand_low2(M2, box.centre, box.r_out + 0.01) < box.top + 0.008:
                continue
            m = _line(ctx, a, np.array([p[0], p[1], z_hop]), v=0.012, what="hop")
            if m is not None:
                yield from ctx.run({a: m}, "hop", until=dropped)
            m = _line(ctx, a, np.array([xy[0], xy[1], z_hop]), v=0.012, what="shift")
            if m is not None:
                yield from ctx.run({a: m}, "shift", until=dropped)
        n_try += 1
        # slowly while its lower end is above the rim or just in (what it meets there is the end of a pen or the rim: rigid, and
        # it has been pushed by one step before the sign shows), quicker once inside
        why, z_stop = yield from _lower_feel(ctx, a, 1 - a, max(z_rel, z_firm), None, v=0.004, what="lower_in")
        if not why and z_rel < z_stop - 1e-3:
            why, z_stop = yield from _lower_feel(ctx, a, 1 - a, z_rel, z_firm, what="lower_in")
        if not why and z_low < z_stop - 1e-3:
            why, z_stop = yield from _lower_feel(ctx, a, 1 - a, z_low, z_firm, what="lower_touch")
        tip_in = box.top - (z_stop + float(t_tip[2]) - B)  # how far below the rim its lower end is taken to be
        ctx.note("lowered", {"why": why, "z": round(z_stop - TZ, 3), "tip_in": round(tip_in, 3), "try": n_try, "slot": np.round(slot, 4).tolist()})
        if why == "lost":
            lost = True
            break
        if not why or tip_in >= MIN_IN:
            placed_in = True
            break
        if best is None or tip_in > best[0]:
            best = (tip_in, slot)
    if lost:
        ctx.note("pen lost from the fingers over the opening")
        p, _ = _fk(ctx, a)
        m = _line(ctx, a, np.array([p[0], p[1], z_above]), grip=1.0, v=0.015, what="rise")
        if m is not None:
            yield from ctx.run({a: m}, "rise")
        return False
    if not placed_in:
        ctx.note("pen: no free place in the opening found by feel", n_try, "tries", None if best is None else round(best[0], 3))
        p, R = _fk(ctx, a)
        m = _line(ctx, a, np.array([p[0], p[1], z_above]), v=0.015, what="back_up")
        if m is not None:
            yield from ctx.run({a: m}, "back_up", until=dropped)
        p, R = _fk(ctx, a)
        ah3 = np.array([R[0, 0], R[1, 0]])
        ah3 /= np.linalg.norm(ah3) + 1e-9
        m = _line(ctx, a, p + np.array([-0.13 * ah3[0], -0.13 * ah3[1], 0.0]), v=0.015, what="back_away")  # clear of the container first
        if m is not None:
            yield from ctx.run({a: m}, "back_away", until=dropped)
        yield from _set_down(ctx, a)
        return False
    # let go only as wide as this pen needs (1 cm either side): the fingers are down among the tops of the pens already in, and a
    # hand flung fully open there swept them aside and tipped the container (held-out frames); wide open again once it is above them
    oc = G.open_cmd(0.5 * st.width + 0.010)
    yield from ctx.run({a: Grip(None, oc, min_t=3, cap=10, ramp=0.25, what="let_go")}, "let_go")
    yield from ctx.steps(2)
    sh.above = max(sh.above, st.length - (box.top - box.floor) + 0.01)  # what now sticks out of the opening ([src:hand-set] + 1 cm)
    p, R = _fk(ctx, a)
    m = _line(ctx, a, p + np.array([0.0, 0.0, max(0.05, st.length - B + 0.03)]), grip=oc, v=0.02, what="rise")
    if m is not None:
        yield from ctx.run({a: m}, "rise")
    p, R = _fk(ctx, a)
    ah = np.array([R[0, 0], R[1, 0]])
    ah /= np.linalg.norm(ah) + 1e-9
    m = _line(ctx, a, p + np.array([-0.08 * ah[0], -0.08 * ah[1], 0.02]), grip=1.0, v=0.02, what="back_off")
    if m is not None:
        yield from ctx.run({a: m}, "back_off")
    return True


def _lower_feel(ctx, a, b, z_to, z_firm=None, v=0.006, what="lower_in"):
    """Lower hand a straight down to TCP height z_to at a steady `v` per step, stopping as soon as what it holds meets something. Two
    signs, both from joint encoders: the arm b that holds the container still is pushed off where it rests (any joint FEEL_HOLD rad
    from how it stood when the descent began), or arm a falls FEEL_LAG m further behind its command than in free motion at the start.
    Below TCP height z_firm (the pen's lower end is inside the opening) the limits are FEEL_FIRM times higher: there the pen may
    push its way down between the pens that are in, which give way sideways; above it, it would be standing on the end of one.
    (Held-out traces: untouched, the holding arm's joints stay within 0.1 mrad and the lag within 0.2 mm; the first step of a contact
    shows 0.9-1.8 mrad and +1.3-2.3 mm. The descent is slow because what was met has already been pushed by one step by then: at
    12 mm a step the container had turned 3-6 deg in the fingers before the sign showed.)
    -> (why: 'pushed' | 'held up' | 'lost' (the fingers have closed: the pen is gone) | None = reached z_to, the TCP height where it
    stopped)."""
    arms = ctx.arms
    p, R = _fk(ctx, a)
    if p[2] <= z_to + 1e-4:
        return None, float(p[2])
    m = Line(arms, a, ctx.q[a], p, np.array([p[0], p[1], z_to]), R, 0.0, v=v, lim=0.03, cap=int((p[2] - z_to) / v) + 12, what=what)
    rest = (ctx.q[b] - ctx.tq[b]).clone()
    lags = []

    def touched():
        if float(ctx.grip[a]) < 0.004:
            return "lost"
        pc, _ = arms.fk(a, ctx.tq[a])
        pa, _ = arms.fk(a, ctx.q[a])
        k = FEEL_FIRM if z_firm is not None and float(pa[2]) < z_firm else 1.0
        if float(((ctx.q[b] - ctx.tq[b]) - rest).abs().max()) > k * FEEL_HOLD:
            return "pushed"
        lags.append(float(pa[2] - pc[2]))  # how far the hand is above where it was told to be
        if len(lags) <= 4:  # the first step or two it is still picking up speed
            return None
        return "held up" if lags[-1] > max(lags[1:4]) + k * FEEL_LAG else None

    why = yield from ctx.run({a: m}, what, until=touched)
    pa, _ = arms.fk(a, ctx.q[a])
    if why:  # stop pushing: hold where the hand is now
        ctx.tq[a] = ctx.q[a].clone()
    return why, float(pa[2])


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
    half_b = sh.half if sh.box.held else None

    def check(o):
        axis_pt = np.array([o.g.pos[0], o.g.pos[1], TZ + 0.5 * st_.height])
        B = 0.5 * st_.length + float(o.g.info.get("off", 0.03))
        return H.plan_upright(arms, a, o.q_lift, o.R.numpy(), o.pos, axis_pt, st_.d, B, float(o.lift[2]), box, off, st_, b, q_b, above=above, floor_gap=fg,
                              half_b=half_b)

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
            if tries == 0:
                ctx.mem["stick_why"] = "no plan"
            return None
        ctx.mem["stick_why"] = None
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
        if tries >= retries:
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


def _rake_near(ctx, a, st, others_pts, tip_z=0.004):
    """A lying pen that no grasp reaches (far out, lying across the arm's reach, so that leaning the hand along it does not help):
    draw it nearer. The closed fingertips are set on the table just beyond it, the hand leaning back towards the arm's base, and
    pulled towards the base. -> True if the stroke was made (where the pen lies now is not known: look again)."""
    arms = ctx.arms
    base = np.asarray(calib.ARM_BASE_POS[a][:2], dtype=np.float64)
    r = st.centre - base
    dist = float(np.linalg.norm(r))
    r = r / max(dist, 1e-9)
    if dist < 0.44:  # not a matter of reach
        return False
    pull = float(np.clip(dist - 0.38, 0.06, 0.16))
    P = st.pts if len(st.pts) else st.centre[None]
    beyond = float(np.max((P - st.centre) @ r)) + 0.022  # the fingertips go down this far past its middle (past its far side)
    start, end = st.centre + r * beyond, st.centre + r * (beyond - pull)
    if len(others_pts):  # nothing else in the way of the stroke
        seg = np.stack([start + t * (end - start) for t in np.linspace(0.0, 1.0, 8)])
        if float(np.min(np.linalg.norm(others_pts[None, ::4] - seg[:, None], axis=-1))) < 0.035:
            ctx.note("pen: out of reach, and no clear way to draw it nearer")
            return False
    u = np.array([-r[1], r[0]])
    plan = None
    for lean in (math.radians(35), math.radians(50), math.radians(20)):
        for flip in (0.0, math.pi):
            ang = math.atan2(u[1], u[0]) + flip
            R = hand_rot(ang, -lean if flip == 0.0 else lean)  # the approach leans outwards: the wrist is nearer the base than the fingertips
            ap = R[:, 0].numpy().astype(np.float64)
            z = TZ + tip_z - ap[2] * calib.TIP + 0.011 * abs(math.sin(lean))
            poses = [(np.r_[start, z + 0.06], R), (np.r_[start, z], R), (np.r_[end, z], R), (np.r_[end, z + 0.06], R)]
            sol = arms.solve_many(a, poses, ctx.q[a])
            if all(ok for _, ok in sol) and max(float((sol[i + 1][0] - sol[i][0]).abs().max()) for i in range(3)) < 1.2:
                plan = (R, poses, [q for q, _ in sol])
                break
        if plan is not None:
            break
    if plan is None:
        ctx.note("pen: out of reach, also for drawing it nearer", round(dist, 3))
        return False
    R, poses, qs = plan
    ctx.note("pen drawn nearer", {"from": np.round(st.centre, 3).tolist(), "by": round(pull, 3)})
    yield from ctx.run({a: safe_joint_move(arms, a, ctx.q[a], qs[0], 0.0, via=ctx.shell.q_wide[a], v=0.13, tol=0.02, cap=70, what="to_rake")}, "to_rake")
    yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], poses[0][0], poses[1][0], R, 0.0, qs[1], v=0.012, lim=0.08, v_end=0.005, end_len=0.02, cap=30, what="rake_down")}, "rake_down")
    yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], poses[1][0], poses[2][0], R, 0.0, qs[2], v=0.010, lim=0.06, cap=40, what="rake")}, "rake")
    yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], poses[2][0], poses[3][0], R, 0.0, qs[3], v=0.015, lim=0.08, cap=20, what="rake_up")}, "rake_up")
    return True


def _bring_near(ctx, sh, a, st, plan, others_pts):
    """A lying pen held as it was taken (hand leaning far over): carry it nearer the robot without turning it, put it down flat on a
    free piece of table within easy reach, let go. -> the Stick where it lies now (its measured shape moved with the hand), or None
    (no such place: it is still in the hand)."""
    arms = ctx.arms
    R = plan.R
    R_up = hand_rot(plan.g.ang, 0.0)  # the same closing axis, the hand straight down
    g0 = np.asarray(plan.pos[:2], dtype=np.float64)
    q_now = ctx.q[a]
    keep = []
    if sh.box is not None:  # away from the container, where it stands or is held, and from where it will be held
        keep = [(np.asarray(sh.box.centre, dtype=np.float64), sh.box.r_out + 0.12), (_comfort(1 - a), sh.box.r_out + 0.12)]
    choice = None
    for y_t in (-0.05, -0.02, -0.09, 0.01):
        for dx in (0.0, 0.05, -0.05, 0.10, -0.10):
            delta = np.array([dx, y_t - g0[1]])
            if delta[1] > -0.04:  # not nearer
                continue
            P = (st.pts if len(st.pts) else st.centre[None]) + delta
            if not all(_in_workspace(q) for q in (P.min(0), P.max(0))):
                continue
            if len(others_pts) and float(np.min(np.linalg.norm(P[:, None] - others_pts[None, ::4], axis=-1))) < 0.04:
                continue
            if any(float(np.min(np.linalg.norm(P - c, axis=1))) < r for c, r in keep):
                continue
            up = np.r_[g0 + delta, plan.lift[2]]
            dn = np.r_[g0 + delta, plan.pos[2] + 0.004]
            sol = arms.solve_many(a, [(up, R), (dn, R)], q_now)
            if sol[0][1] and sol[1][1] and float((sol[1][0] - sol[0][0]).abs().max()) < 1.0:
                choice = (delta, up, dn, sol[0][0], sol[1][0], R, False)
                break
            # the leaning hand does not reach there: with the hand turned upright on the way (the pen then hangs askew by the lean:
            # one end low), put down from as low as that end allows; where it lies then is looked at again before it is taken
            sink = (0.5 * st.length + abs(float(plan.g.info.get("off", 0.03)))) * abs(math.sin(plan.tilt))
            up2 = np.r_[g0 + delta, max(plan.lift[2], plan.pos[2] + sink + 0.03)]
            dn2 = np.r_[g0 + delta, plan.pos[2] + sink + 0.006]
            sol = arms.solve_many(a, [(up2, R_up), (dn2, R_up)], q_now)
            if sol[0][1] and sol[1][1] and float((sol[1][0] - sol[0][0]).abs().max()) < 1.0:
                choice = (delta, up2, dn2, sol[0][0], sol[1][0], R_up, True)
                break
        if choice is not None:
            break
    if choice is None:
        ctx.note("pen: no nearer place to bring it to")
        return None
    delta, up, dn, q_up, q_dn, R, rough = choice
    ctx.note("pen brought nearer", {"by": np.round(delta, 3).tolist(), "lean_deg": round(math.degrees(plan.tilt), 0), "hand_upright": rough})
    p, _ = _fk(ctx, a)

    def dropped():
        return "dropped" if float(ctx.grip[a]) < 0.004 else None

    _, R_now = _fk(ctx, a)
    m = Line(arms, a, ctx.q[a], p, up, R_now, 0.0, v=0.016, R1=R.numpy().astype(np.float64) if rough else None, lim=0.05, cap=70, what="bring_near")
    if not m.ok:
        m = JointMove(q_up, 0.0, v=0.05, tol=0.02, cap=80, what="bring_near_joint")
    why = yield from ctx.run({a: m}, "bring_near", until=dropped)
    if not why:
        yield from ctx.run({a: line_or_move(arms, a, ctx.q[a], up, dn, R, 0.0, q_dn, v=0.010, lim=0.05, v_end=0.005, end_len=0.02, cap=30, what="lay_down")}, "lay_down")
    yield from ctx.run({a: Grip(None, G.open_cmd(plan.g.half), min_t=3, cap=10, ramp=0.25, what="let_go")}, "let_go")
    p, Rn = _fk(ctx, a)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.06]), Rn, 1.0, 0.014, cap=12, what="up")}, "up")
    if why:
        return None
    st2 = H.Stick(st.centre + delta, st.d.copy(), st.length, st.width, st.height, st.conf, (st.pts + delta) if len(st.pts) else st.pts, st.score, dict(st.info))
    st2.info.pop("need_look", None)
    st2.info.pop("border", None)
    if rough:
        st2.info["need_look"] = True
    return st2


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
