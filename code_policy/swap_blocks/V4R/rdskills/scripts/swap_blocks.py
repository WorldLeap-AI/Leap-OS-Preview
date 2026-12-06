"""'Swap the two blocks using the empty mat, pressing the button after each move.' (task: swap_blocks; helpers in _swap_blocks_lib.py)

Memory: the two blocks look the same, and after the first or the second move the table looks like a fresh start (one empty mat, two
blocks): what has been done can only come from memory. So the whole plan is fixed from the first look (which block goes first, where
each block must end) and the only progress state is a counter of finished move + press cycles; the stage is never read back from an
image. Each block's believed pose is updated from where it was put (or from a new look after a miss or a drop).

  start: A on PA, B on PB, mat E empty
  move 1: A PA -> E, press      move 2: B PB -> PA, press      move 3: A E -> PB, press; then the check (skills.work_until_done):
  the head camera sees a block on each of the two mats they must end on and the third mat empty -> both arms back to where they
  started

First look: the head image (SAM 3 for the blocks, the button and the mats; mats are circles fitted to their outlines), then both wrist
cameras look at the whole group at once from the two sides, and every thing is measured from the head + wrist masks (visual hull).
Each move is carried by the arm that works comfortably at both of its ends (IK conditioning); a move no arm does comfortably (one
side to the other) goes through a free spot on the table both arms reach: one hand puts the block down there, the other looks where
it lies and takes it on. The arm that made a placement presses the button right after, and only once the block was still in its hand
at the mat (a press before a placement, or a fourth press, cannot be undone). Nothing about the mats, blocks or button is known in advance.
"""

import dataclasses
import math
import os

import numpy as np

from .. import calib, grasp as G, objects as O, skills as S
from ..ground import script
from ..motion import safe_joint_move, skeleton_clearance
from . import _swap_blocks_lib as H
from . import _swap_blocks_rl as RL

TZ = calib.TABLE_Z
LIFT = float(os.environ.get("SWAP_LIFT", 0.06))  # [src:hand-set] straight up after the grasp
CLEAR = float(os.environ.get("SWAP_CLEAR", 0.035 if not int(os.environ.get("SWAP_FAST", 0)) else 0.022))  # carried block's bottom above the highest thing on the table
GAP = float(os.environ.get("SWAP_GAP", 0.004))  # let go with the block's bottom this far above the surface
TRIES = int(os.environ.get("SWAP_TRIES", 3))
TOPLOOK = bool(int(os.environ.get("SWAP_TOPLOOK", 0)))  # look from straight above before each grasp (held-out: no better, ~17 steps a grasp)
REGRIPS = int(os.environ.get("SWAP_REGRIPS", 0))  # let off and squeeze again when held across the edges (held-out: it made holds worse)
LOW = float(os.environ.get("SWAP_LOW", 0.0))  # >0: fingertips this far above the surface the block stands on (0: from the grasp search)
TILTS = tuple(math.radians(v) for v in (0.0, 12.0, -12.0))  # near-vertical hands only: no sideways approach over the button
AWAY = 0.15  # the other hand at least this far (horizontally) from where a hand is going
OVERLAP = bool(int(os.environ.get("SWAP_OVERLAP", 1)))  # the other hand starts its leg while this one presses
STRONG = float(os.environ.get("SWAP_STRONG", 1.3))  # block + cube consensus score of a real block on a re-look
# extra finger opening beyond what the grasp search plans: 0. Opening wider (block width / 2 + 16 mm) made held blocks drop out in
# transit far more often on held-out s101 (0.39-reading holds lost 12 of 26 against 3 of 24 without it)
OPEN_MARGIN = float(os.environ.get("SWAP_OPEN_MARGIN", 0.0))
PICK = os.environ.get("SWAP_PICK", "flat")  # "flat": demo-style grasp after a top look; "lib": skills.pick on the hull (V1R); "grab"
PERP = float(os.environ.get("SWAP_PERP", 0.0))  # grasp cost per |cos(closing axis, carry direction)|
FAST = bool(int(os.environ.get("SWAP_FAST", 0)))  # shorter holds: quicker carries (the grip sags every control step)  # "lib": skills.pick on the hull estimate; "grab": the top look's box + _swap_blocks_lib.grab


def _cands(est, surface=0.0, carry_dir=None):
    """Top grasps across the block (the grasp search on its perceived shape), hand nearly vertical. surface: height of what it stands
    on above the table (its hull starts at the table). carry_dir: heading (rad) of the carry that follows; a closing axis across it is
    preferred (the fingers' squeeze force sags at the start of every control step, and the block then turns between the pads under
    the carry's push along the closing axis: held-out, closing axis within 30 deg of the carry lost 26%, beyond 60 deg 18%)."""
    cands = [g for g in G.candidates(est) if not g.side] or G.candidates(est)
    for g in cands:
        if carry_dir is not None and PERP > 0 and not g.side:
            g.cost += PERP * abs(math.cos(g.ang - carry_dir))
        g.tilts = TILTS
        if OPEN_MARGIN > 0:
            g.half = min(0.5 * calib.OPEN_GAP - 0.002, max(g.half, 0.5 * g.cw + OPEN_MARGIN))
        if LOW > 0 and not g.side:
            g.zt = surface + LOW
            g.pos = np.array([g.pos[0], g.pos[1], est.table_z + g.zt + calib.TIP])
    return cands


def _moved(est, xy, dz=0.0):
    """The block's estimate moved rigidly so that its centre is at xy (it was carried without turning in the hand)."""
    e = dataclasses.replace(est)
    P = est.points.copy()
    P[:, 0] += xy[0] - est.centre[0]
    P[:, 1] += xy[1] - est.centre[1]
    P[:, 2] += dz
    e.points, e.centre = P, (float(xy[0]), float(xy[1]))
    e.views = []
    return e


class _Fixed:
    """What the first look fixed for the whole episode (plain attributes)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _found_of(spot, prompt):
    return S.Found(spot.score, spot.mask, prompt, np.array([spot.xy[0], spot.xy[1], TZ]))  # [src:calib] a mat lies on the table


def first_look(ctx, noun, spot, button):
    """The first look, the measurements and the plan (the memory). -> what they fixed, for the whole episode."""
    P, M, B = H.block_prompts(noun), H.mat_prompts(spot), H.button_prompts(button)
    # ---- first look: the head image as the arms are (they are measured out of it by the robot model); if that does not show
    # everything, the arms go up and back and it looks again
    world = yield from H.survey(ctx, P, M, B)
    if world is None:
        yield from S.observe_pose(ctx)
        world = yield from H.survey(ctx, P, M, B)
    nap = 8  # [src:hand-set] the first look found too little: look again after 8 steps, then 16, 32 ... (at most 200), never giving up
    while world is None:
        ctx.note("survey failed", ctx.result.get("fail"))
        yield from ctx.steps(nap)
        nap = min(2 * nap, 200)
        world = yield from H.survey(ctx, P, M, B)
    ctx.result.pop("fail", None)
    yield from S.scene(ctx)  # coarse shapes of everything (monocular depth): obstacles, and cone heights for the wrist association
    btn = world.button

    # ---- measure: both wrist cameras look at the whole group at once, every thing from head + wrist masks
    items = [world.blocks[0], world.blocks[1], btn, _found_of(world.empty, M[0])]
    xy = np.array([f.xy[:2] for f in items])
    c = xy.mean(0)
    span = float(np.max(np.hypot(*(xy - c).T)))
    target = np.array([c[0], c[1], TZ])  # [src:calib] the wrist cameras aim at the group's middle on the table plane
    d = min(0.45, max(0.30, 0.24 + 1.2 * span))
    obst, _ = S.obstacles_except(ctx, None)
    plans = {}
    for a in (0, 1):
        plans[a] = yield from ctx.call(H.group_look_plan, ctx.rig, a, target, ctx.q[a].clone(), d, obst, pool="cpu")
    if plans[0] is not None and plans[1] is not None and skeleton_clearance(ctx.arms, plans[0]["q"], plans[1]["q"]) < 0.08:
        plans[1] = None  # too close together: one arm looks
    ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], p["q"], 1.0, via=ctx.shell.q_wide[a], v=0.13, tol=0.015, cap=45, what="group_look")
          for a, p in plans.items() if p is not None}
    ctx.note("group look", {a: None if p is None else (p["dist"], p["elev"], p["azim"]) for a, p in plans.items()}, "d", round(d, 3))
    yield from ctx.run(ms, "group_look")
    yield from ctx.steps(2)
    ests = yield from S.estimate_all(ctx, items, prompts=[P, P, B, M], use_wrists=True)
    for f, e in zip(items, ests):
        if ctx.shell.hook:
            ctx.shell.hook("estimate", ctx, {"est": e, "found": f})
    for k in (0, 1):  # a block no wrist image showed whole: its own look
        if ests[k].info.get("n_views", 1) < 2 or not ests[k].ok:
            e = yield from S.inspect(ctx, world.blocks[k], P, looks=("low",))
            if e is not None and e.ok:
                ests[k] = e
    best = ests[2]
    if best.info.get("n_views", 1) < 2:
        e = yield from S.inspect(ctx, btn, B, looks=("low",))
        if e is not None and e.ok:
            best = e
    btn_xy, btn_top = np.array(best.centre), float(best.top)
    if not ests[3].ok or ests[3].info.get("n_views", 1) < 2:  # the empty mat's height not seen from two views: its own low look
        e = yield from S.inspect(ctx, items[3], M, looks=("low",))
        if e is not None and e.ok:
            ests[3] = e
    # [src:measured] the mats' height (their top above the table) from the empty mat's estimate; [src:hand-set] read as at most
    #   15 mm (a mat is flat; a taller reading is the hull's error). Never assumed (V3R fell back on 6 mm)
    mat_h = float(np.clip(ests[3].height, 0.0, 0.015)) if ests[3].ok else 0.0
    ctx.note("mats refitted", H.refit(ctx.head, world, TZ + mat_h))
    ctx.note("measured", {"blocks": [(np.round(e.centre, 4).tolist(), round(e.height, 4), np.round(e.size, 4).tolist(), e.info.get("n_views")) for e in ests[:2]],
                          "button": (np.round(btn_xy, 4).tolist(), round(btn_top, 4), best.info.get("n_views")), "mat_h": round(mat_h, 4),
                          "empty": (np.round(world.empty.xy, 4).tolist(), np.round(ests[3].centre, 4).tolist())})

    # ---- the plan (memory): where each block must end, which arm carries each leg
    starts = [np.array(e.centre) for e in ests[:2]]
    targets = []
    for k in (0, 1):
        sp = world.on[k]
        targets.append(np.array(sp.xy) if sp is not None and sp.fit == "circle" and np.hypot(*(sp.xy - starts[k])) < 0.03 else starts[k])
    empty_xy = np.array(world.empty.xy)
    avoid = [(starts[k], 0.5 * math.hypot(*ests[k].size)) for k in (0, 1)] + [(s.xy, s.r) for s in world.spots] + [(btn_xy, 0.5 * max(best.size))]
    z_work = TZ + 0.05
    moves, pinfo = yield from ctx.call(H.plan_swap, ctx.arms, starts, targets, empty_xy, avoid, z_work, (btn_xy,), pool="cpu")
    ctx.note("plan", pinfo, "targets", [np.round(t, 4).tolist() for t in targets], "empty", np.round(empty_xy, 4).tolist())
    ctx.mem.update(belief=list(ests[:2]), on_table=[False, False], moves=moves)
    top_all = max([float(e.top) for e in ests[:2]] + [btn_top])
    return _Fixed(
        P=P, M=M, B=B, world=world, btn=btn, btn_xy=btn_xy, btn_top=btn_top, mat_h=mat_h, avoid=avoid, z_work=z_work, moves=moves, starts=starts,
        sizes=[np.asarray(e.size[:2], dtype=np.float64) for e in ests[:2]],
        targets=targets, empty_xy=empty_xy,
        carry_bottom=top_all + CLEAR,  # bottom reference of the carried block (its hull starts at the table)
        z_safe=btn_top + 0.09,  # TCP height above which a hand can move freely near the button
        other={k: world.blocks[1 - k].mask | btn.mask for k in (0, 1)})


def clear_arm(ctx, W, o):
    """The hand not working goes up and back (out of the way and of the head camera's view)."""
    if float((ctx.q[o] - ctx.shell.q_wide[o]).abs().max()) > 0.05:
        yield from H.rise_to(ctx, o, W.z_safe)
        yield from S.retreat(ctx, o)


def work_leg(ctx, W, blk, leg):
    """One arm takes the block from where it is believed to be to leg.xy. -> 'placed' | 'dropped' | 'nograsp'."""
    P, mat_h, carry_bottom = W.P, W.mat_h, W.carry_bottom
    a = leg.arm
    est = ctx.mem["belief"][blk]
    yield from S.wait_until(ctx, lambda: S.other_far(ctx, a, est.centre, AWAY), max_steps=150)
    surf = 0.0 if leg.to == "relay" else mat_h  # the surface it goes on, above the table
    src = 0.0 if ctx.mem["on_table"][blk] else mat_h  # the surface it stands on now (its hull is measured from the table)
    rel = TZ + surf - src + GAP
    ref = np.array(est.centre)

    def reach(pos):  # where the hand must also get to with this grasp: over the target and down to letting go
        off = pos[:2] - ref
        return [np.r_[leg.xy + off, carry_bottom + pos[2] - TZ], np.r_[leg.xy + off, rel + pos[2] - TZ]]

    own = est.info.get("top") is not None and est.info.get("placed_by_us")  # a block we put down ourselves: its pose is known
    # this carry's correction, decided once before it starts from what the script itself knows (see _swap_blocks_rl); a development
    # tool may add to it (ctx.mem['act_dev'], never set in an evaluation)
    info = {"arm": a, "to": leg.to, "own": bool(own), "dist": float(np.hypot(*(np.asarray(leg.xy) - ref))), "t": ctx.t}
    ctx.mem["act"] = dict(RL.before(info), **(ctx.mem.get("act_dev") or {}))
    look = (TOPLOOK or PICK == "flat") and (not own or bool(H.act_of(ctx, "look", 0)))
    box, tinfo = (yield from H.top_measure(ctx, a, est, P)) if look else (None, {})  # footprint from above
    if box is not None:
        est = box
        ref = np.array(est.centre)
    width = float(est.size[1]) if box is not None else None
    cdir = math.atan2(leg.xy[1] - est.centre[1], leg.xy[0] - est.centre[0])
    flat = None
    if PICK == "flat" and est.info.get("top") is not None:
        face = math.radians(est.info["top"][4])
        # how high the fingertips stand is set from the support's measured height (it is known only to a few mm); src_max caps it,
        # so that an over-read support does not put the pads high on the block (holds taken high come loose on the way)
        src_g = src if H.act_of(ctx, "src_max") is None else min(src, float(H.act_of(ctx, "src_max")))
        z_grasp = TZ + src_g + H.FLAT_TIP + float(H.act_of(ctx, "tip", 0.0)) + calib.TIP
        flat = yield from ctx.call(H.plan_flat_grasp, ctx.arms, a, ctx.q[a].clone(), np.array(est.centre), face, z_grasp,
                                   carry_bottom + (z_grasp - TZ), rel + (z_grasp - TZ), leg.xy, lead=float(H.act_of(ctx, "lead", 0.0)),
                                   perp=float(H.act_of(ctx, "perp", 0.0)), pool="cpu")
        ctx.note("flat plan", None if flat is None else {"yaw_deg": round(math.degrees(flat["yaw"]), 1), "turn_deg": round(math.degrees(flat["dyaw"])),
                                                          "cost": round(flat["cost"], 3)})
    cands = None if flat is not None else (yield from ctx.call(_cands, est, src, cdir, pool="cpu"))
    if flat is not None:
        held, why = yield from H.grab_flat(ctx, a, est, flat, width=float(est.info["top"][3]))
    elif PICK in ("lib", "flat"):
        fast = {"v_lift": 0.014, "lim_held": 0.07} if FAST else {}
        held = yield from S.pick(ctx, est, arm=a, only_arm=True, lift=LIFT, retries=1, cands=cands, other_mask=W.other[blk], reach=reach, pre_d=0.05,
                                 relook=P, regrasp=lambda e: _cands(e, src, cdir), **fast)
        why = "held" if held is not None else "nograsp"
    else:
        held, why = yield from H.grab(ctx, a, est, cands, lift=0.02, reach=reach, other_mask=W.other[blk], width=width, regrips=REGRIPS)
    if held is None:
        if why == "missed" and box is not None:
            ctx.mem["belief"][blk] = est  # it was seen there just now
        return "nograsp"
    yield from S.wait_until(ctx, lambda: S.other_far(ctx, a, leg.xy, AWAY), max_steps=60)
    loose = width is not None and calib.gap_of_reading(held.reading) > width + H.EDGE  # held across its edges (only noted)
    kw = {"v": 0.016, "v_down": 0.016, "lim": 0.07} if FAST else {}
    rel_up = 0.0
    if flat is not None:
        # brisk and smooth like the demos (bell-shaped, peak ~2 cm and ~0.11 rad per step): the grip sags at the start of every
        # control step, so the fewer steps the block hangs between the fingers the better
        kw = {"v": 0.013, "v_down": 0.012, "lim": 0.12, "eased_up": True, "dyaw": flat["dyaw"], "hold_cmd": H.CLOSE_TO}
        one_sided = calib.gap_of_reading(held.reading) > float(est.info["top"][3]) + H.EDGE
        if one_sided:  # still on its edges: V1R's gentler pace
            kw.update(v=0.012, lim=0.05, eased_up=False)
        # the correction's second part, from the gripper reading after the close (how the block sits between the fingers)
        info.update(reading=float(held.reading), width=float(est.info["top"][3]), one_sided=bool(one_sided))
        ctx.mem["act"] = dict(ctx.mem["act"], **RL.after_close(info), **(ctx.mem.get("act_dev") or {}))
        for k in ("v", "v_up", "v_down", "lim", "lim_up", "dwell"):
            if H.act_of(ctx, k) is not None:
                kw[k] = H.act_of(ctx, k)
        for k, name in (("ease", "eased_carry"), ("ease_up", "eased_up")):
            if H.act_of(ctx, k) is not None:
                kw[name] = bool(H.act_of(ctx, k))
        rel_up = float(H.act_of(ctx, "rel_up", 0.0))
    cb = carry_bottom if flat is None else flat["z_carry"] - (flat["poses"][1][2] - TZ)  # the planned (reachable) carry height
    res, reading = yield from H.place(ctx, held, leg.xy, cb, rel + rel_up, ref_xy=np.array(held.est.centre), **kw)
    ctx.note("leg", {"block": blk, "arm": a, "to": leg.to, "xy": np.round(leg.xy, 4).tolist(), "res": res, "reading": round(reading, 3), "loose": loose, "t": ctx.t,
                     "reading0": round(float(held.reading), 3), "act": dict(ctx.mem.get("act") or {})})
    if res != "placed":
        return res
    moved = _moved(held.est, leg.xy)
    moved.info = dict(moved.info, placed_by_us=flat is not None)  # a flat hold carries it without turning: its pose is known
    ctx.mem["belief"][blk] = moved
    ctx.mem["last_arm"] = a
    ctx.mem["on_table"][blk] = leg.to == "relay"
    return "placed"


def do_leg(ctx, W, blk, leg):
    out = yield from ctx.parallel(clear_arm(ctx, W, 1 - leg.arm), work_leg(ctx, W, blk, leg))
    return out[1]


def relook(ctx, W, blk):
    """After a miss or a drop: both hands out of the head camera's view, the blocks seen again; the block of this move is the one
    that is not where the other (untouched) block is believed to be, nearest where this one was."""
    P, btn, btn_xy = W.P, W.btn, W.btn_xy
    for a in (0, 1):
        yield from H.rise_to(ctx, a, W.z_safe)
    yield from S.observe_pose(ctx)
    found = yield from S.see(ctx, P, consensus=True, threshold=0.25)
    # a block scores ~1.8 under block + cube; the button ~1.0 and a bare mat ~0.4 (held-out s101): only strong ones, not the button
    found = [f for f in found if f.score >= STRONG and H._iou(f.mask, btn.mask) < 0.3 and np.hypot(*(f.xy[:2] - btn_xy)) > 0.035]
    oth = np.array(ctx.mem["belief"][1 - blk].centre)
    me = np.array(ctx.mem["belief"][blk].centre)
    cands = [f for f in found if np.hypot(*(f.xy[:2] - oth)) > 0.025]
    ctx.note("relook seen", [(round(f.score, 2), np.round(f.xy[:2], 3).tolist()) for f in found])
    if not cands:
        ctx.note("relook: block not found")
        return False
    f = min(cands, key=lambda f: np.hypot(*(f.xy[:2] - me)))
    ests = yield from S.estimate_all(ctx, [f], prompts=[P])  # coarse (head cone at the monocular height); the top look before the grasp makes it exact
    est = ests[0] if ests and ests[0].ok else _moved(ctx.mem["belief"][blk], f.xy[:2])
    if est.height < 0.6 * ctx.mem["belief"][blk].height:
        est = _moved(ctx.mem["belief"][blk], np.array(est.centre))  # flat: keep the block's own measured height
    est.info = dict(est.info, placed_by_us=False)  # it fell: look at it from above again before the next grasp
    ctx.note("relook", blk, np.round(me, 3).tolist(), "->", [round(est.centre[0], 3), round(est.centre[1], 3)], round(est.height, 3))
    ctx.mem["belief"][blk] = est
    ctx.mem["on_table"][blk] = True  # off its mat now (fallen): let go a little higher (safe on a mat too)
    return True


def press_now(ctx, W, arm, n):
    """The press owed for move n (1-based), with the hand that made the move."""
    info = yield from H.press(ctx, arm, W.btn_xy, W.btn_top)
    ctx.result["presses"] = ctx.result.get("presses", 0) + (1 if info.get("ok") else 0)
    ctx.result[f"press{n}_t"] = ctx.t
    if not info.get("ok"):
        ctx.result["fail"] = f"press {n}"
    return info


def press_then_clear(ctx, W, arm, n):
    info = yield from press_now(ctx, W, arm, n)
    yield from clear_arm(ctx, W, arm)
    return info


@script(r"swap the (?:two )?(?P<noun>[a-z]+?)s? using the empty (?P<spot>[a-z]+),? pressing the (?P<button>[a-z]+) after each move")
def swap_using_empty(ctx, noun, spot, button):
    ctx.result.update(moves=0, presses=0)
    W = yield from first_look(ctx, noun, spot, button)
    moves, avoid, z_work, btn_xy = W.moves, W.avoid, W.z_work, W.btn_xy

    # ---- run the plan: move, press; the counter is the only progress state. The press for a move is made by the hand that made the
    # move; when the next leg is the other hand's, that hand starts it meanwhile (it waits until the pressing hand is clear of its block)
    owed = None  # (arm, move number) of the press not made yet
    for mi, mv in enumerate(moves):
        legs = list(mv.legs)
        fails = 0
        while legs:
            leg = legs[0]
            if owed is not None and (owed[0] == leg.arm or not OVERLAP):
                yield from press_now(ctx, W, *owed)
                owed = None
            if owed is not None:
                out = yield from ctx.parallel(press_then_clear(ctx, W, *owed), work_leg(ctx, W, mv.block, leg))
                owed, res = None, out[1]
            else:
                res = yield from do_leg(ctx, W, mv.block, leg)
            if "fail" in ctx.result:
                break
            if res == "placed":
                legs.pop(0)
                continue
            fails += 1
            ctx.note("move", mi, "leg failed", res, "fails", fails)
            if fails >= TRIES:
                ctx.result["fail"] = f"move {mi}: {res} x{fails}"
                break
            ok = yield from relook(ctx, W, mv.block)
            if not ok:
                ctx.result["fail"] = f"move {mi}: lost the block"
                break
            cur = np.array(ctx.mem["belief"][mv.block].centre)
            if np.hypot(*(cur - mv.dst_xy)) < 0.012:  # it fell where it had to go
                legs = []
                break
            new, linfo = yield from ctx.call(H.legs_for, ctx.arms, cur, mv.dst_xy, z_work,
                                             lambda s, d: H.free_spot(ctx.arms, avoid, 0.5 * (np.asarray(s) + np.asarray(d)), z_work, ends=(s, d),
                                                                      keep_off=(btn_xy,))[0], pool="cpu")
            ctx.note("replanned legs", linfo)
            legs = new
        if "fail" in ctx.result:
            break
        ctx.result["moves"] = mi + 1
        owed = (ctx.mem.get("last_arm", 0), mi + 1)
    if owed is not None and "fail" not in ctx.result:
        yield from press_now(ctx, W, *owed)
    ctx.result["done_t"] = ctx.t
    for a in (0, 1):
        yield from H.rise_to(ctx, a, W.z_safe)

    def check(c):
        """Done = every move of the plan made and pressed for (memory: the two blocks look the same and the end looks like the start)
        and the head camera sees a block standing on each of the two mats they must end on and none on the third. From where the
        hands are when the head camera sees those mats (robot model), else with both hands out of its view."""
        if c.result.get("moves", 0) < len(moves) or "fail" in c.result:
            return False, ("plan", c.result.get("fail"))
        spots = [np.asarray(t, dtype=np.float64) for t in W.targets] + [np.asarray(W.empty_xy, dtype=np.float64)]
        ok, share = S.head_sees(c, np.array([np.r_[x, TZ + W.mat_h] for x in spots]))
        if not ok:
            c.note("check: head view blocked", round(share, 2))
            yield from S.observe_pose(c)
        found = yield from S.see(c, W.P, consensus=True, threshold=0.25)
        found = [f for f in found if f.score >= STRONG and H._iou(f.mask, W.btn.mask) < 0.3 and np.hypot(*(f.xy[:2] - W.btn_xy)) > 0.035]
        # [src:measured] a block stands on a mat when its centre (head mask, on the table plane) is within the mat's measured radius,
        #   or half the block's measured footprint diagonal when the mat was not fitted as a circle
        r_blk = 0.5 * float(np.hypot(*W.sizes[0]))
        tol = [max(r_blk, float(sp.r)) if sp is not None and sp.fit == "circle" else r_blk for sp in W.world.on] + [r_blk]
        near = [[f for f in found if np.hypot(*(f.xy[:2] - x)) < t] for x, t in zip(spots, tol)]
        c.note("check: blocks", [(round(f.score, 2), np.round(f.xy[:2], 3).tolist()) for f in found], "on targets", [len(n) for n in near[:2]], "on empty", len(near[2]))
        if near[0] and near[1] and not near[2]:
            return True, None
        return False, ("off", [len(n) for n in near])

    def repair(c, what):  # a press made can never be taken back: nothing is redone here; the next check looks again
        c.note("check: not done", what)
        return False

    yield from S.work_until_done(ctx, check, repair)
