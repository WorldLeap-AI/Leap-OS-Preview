"""'Pick up the <tool> and strike all <instrument> keys from left to right.' (written for: "Pick up the mallet and strike all
xylophone keys from left to right.")

1. Look: both hands out of the head camera's view; SAM 3 on the head image finds the instrument and the tool; the coarse scene look
   gives the other things' shapes (for clearance).
2. The instrument: the library's multi-view estimate (a low wrist look for the height, a top-down one for the outline). Its keys are
   the vividly coloured slabs side by side on its top, cut apart at the gaps and colour changes along the row (_play_Xylophone_see);
   positions from the top-down view, heights from the hull over each key; ordered left to right (env x grows to the robot's right).
3. The tool: the same multi-view estimate; a mallet is a ball on a straight handle: the ball's centre and radius, the handle's
   direction and its balance point (centre of mass of a ball and a rod of uniform density) are read off the hull and the top view.
4. Pick it up: the fingers close across the handle at the balance point, the hand straight down or leaning about its closing axis
   (kept while it is held, so the tool stays level); of the grasps both arms can make, the one from which the holding arm then
   reaches the most keys in order. The gripper reading says whether the handle is between the fingers; a miss is retried.
5. Strike every key from left to right: the head swings down from well above the key onto its top face (it touches it), and rises
   clear again before it moves over the next key. If the episode still runs after the last key, the row is struck again.
Inputs: head and wrist RGB, joints, the instruction, robot / camera / table calibration, SAM 3. No asset, mesh or layout fact."""

from __future__ import annotations

import math
import os

import numpy as np

from .. import calib, skills as S
from ..ground import phrase_prompts, script
from ..motion import Grip, Hold, JointMove, Line, Path, safe_joint_move
from . import _play_Xylophone_see as SEE
from . import _play_Xylophone_strike as STR

TZ = calib.TABLE_Z
PRESS = float(os.environ.get("RDSK_XY_PRESS", "0.002"))  # the head goes this far into the key's top: it really touches the key
HOVER = float(os.environ.get("RDSK_XY_HOVER", "0.065"))  # between strikes the head's bottom is this far above the key (a swing, not a nudge)
OPEN_HALF = 0.0225  # fingers' half opening on the way down to the handle
MISS = 0.012  # gripper reading below this after closing: nothing between the fingers (a 7-8 mm handle reads ~0.04)
PASSES = 3  # rows struck at most (another pass only while the episode still runs)


def _dev(ctx, event, payload):
    if ctx.shell.hook:  # development records only (truth beside the estimate); never changes behaviour
        ctx.shell.hook(event, ctx, payload)


def _views(est):
    top = next((v for v in (est.views or []) if v.name == "top"), None)
    return top, (est.info.get("images") or {}).get("top")


@script(r"pick up the (?P<tool>.+?) and strike all (?:the )?(?P<inst>.+?) keys from left to right")
def strike_keys_left_to_right(ctx, tool, inst):
    tool_p, inst_p = phrase_prompts(tool), phrase_prompts(inst)
    yield from S.observe_pose(ctx)
    head_rgb = ctx.rgb("cam_head").copy()
    fi = yield from S.see(ctx, inst_p, threshold=0.08, max_area=150000)
    ft = yield from S.see(ctx, tool_p, threshold=0.08)
    yield from S.scene(ctx)
    if not fi or not ft:
        ctx.result["fail"] = "instrument or tool not found"
        yield from S.hold(ctx)
    inst_f = fi[0]
    tool_f = next((f for f in ft if (f.mask & inst_f.mask).sum() < 0.3 * f.mask.sum()), None)
    if tool_f is None:
        ctx.result["fail"] = "tool not found apart from the instrument"
        yield from S.hold(ctx)

    # the instrument and its keys
    est_i = yield from S.inspect(ctx, inst_f, inst_p, looks=("low", "top"), keep_images=True)
    if est_i is None or not est_i.ok:
        ctx.result["fail"] = "no instrument estimate"
        yield from S.hold(ctx)
    top_v, top_rgb = _views(est_i)
    keys, kinfo = yield from ctx.call(SEE.keys_job, est_i, ctx.head, head_rgb, inst_f.mask, top_v, top_rgb, pool="cpu")
    ctx.note("keys", kinfo, [k.brief() + [k.src, k.info.get("hull_top")] for k in keys])
    ctx.result["keys"] = len(keys)
    if top_rgb is not None:
        _dev(ctx, "look", {"rgb": top_rgb, "cam": top_v.cam, "view": top_v, "kind": "keys_top", "arm": -1})
    if len(keys) < 2:
        ctx.result["fail"] = "keys not found"
        yield from S.hold(ctx)

    # the tool
    est_t = yield from S.inspect(ctx, tool_f, tool_p, looks=("low", "top"), keep_images=True)
    if est_t is None or not est_t.ok:
        ctx.result["fail"] = "no tool estimate"
        yield from S.hold(ctx)
    top_t, top_t_rgb = _views(est_t)
    st, sinfo = yield from ctx.call(SEE.striker_job, est_t, top_t, top_t_rgb, pool="cpu")
    ctx.note("striker", sinfo)
    if st is None:
        ctx.result["fail"] = "tool shape not read"
        yield from S.hold(ctx)
    _dev(ctx, "pose", {"c": st.head, "what": "head"})

    def targets_for(st_):
        out = []
        for k in keys:
            top = k.info.get("hull_top") or k.top
            top = max(float(top), float(k.top) - 0.004)  # the hull over a key's face; never far below the instrument's measured top
            # the key's middle first; if the arm cannot get there, points of its face nearer the robot (still well on the key)
            # (a key sounds when struck between its nodes, where the pins hold it: never further out than ~0.18 of its length from the
            # middle, the nodes being ~0.28 out)
            spots = [k.centre - f * k.length * k.along for f in (0.0, 0.1, 0.18)]
            out.append((spots, top + st_.r_head - PRESS, top + st_.r_head + HOVER))
        return out

    targets = targets_for(st)
    obst, _ = S.obstacles_except(ctx, tool_f.mask)

    # pick it up (the grasp from which the holding arm reaches the most keys)
    held, tries = None, 0
    tried_arms = []
    while held is None and tries < 3:
        tries += 1
        order = (0, 1) if st.head[0] < 0 else (1, 0)
        best = None
        for a in order:  # (after a miss the same arm may try again: the tool has been measured again)
            gp = yield from ctx.call(STR.plan_grasp, ctx.arms, a, ctx.q[a].clone(), st, targets, OPEN_HALF, obstacles=obst, pool="cpu")
            if gp is not None and (best is None or gp["n"] > best["n"]):
                best = gp
            if best is not None and best["n"] >= len(targets):
                break
        if best is None:
            ctx.note("no grasp", tries)
            ctx.result["fail"] = "no grasp"
            break
        a = best["hold"].arm
        ctx.note("grasp plan", best["info"])
        oc = calib.open_cmd(OPEN_HALF)
        ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], best["q_pre"], oc, via=ctx.shell.q_wide[a], v=0.13, tol=0.02, cap=70, what="to_pre", obstacles=obst,
                                 obstacle_margin=0.01)}
        o = 1 - a
        if float((ctx.q[o] - ctx.shell.q_wide[o]).abs().max()) > 0.05:
            ms[o] = JointMove(ctx.shell.q_wide[o], 1.0, v=0.13, tol=0.03, cap=60, what="park")
        yield from ctx.run(ms, "to_pre")
        yield from ctx.run({a: Path(best["down"], oc, settle_tol=0.008, cap=8, what="down")}, "down")
        yield from ctx.run({a: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
        yield from ctx.run({a: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
        r = float(ctx.grip[a])
        if r < MISS:
            ctx.note("grasp: missed", round(r, 3))
            tried_arms.append(a)
            p, R = ctx.arms.fk(a, ctx.q[a])
            p = p.numpy().astype(np.float64)
            yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
            yield from ctx.run({a: Line(ctx.arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.06]), R, 1.0, 0.015, cap=12, what="up")}, "up")
            # the miss may have moved the tool: measure it again before the next try
            yield from S.retreat(ctx, a)
            ft2 = yield from S.see(ctx, tool_p, threshold=0.08)
            ft2 = [f for f in ft2 if (f.mask & inst_f.mask).sum() < 0.3 * f.mask.sum()]
            if not ft2:
                break
            tool_f = ft2[0]
            est_t = yield from S.inspect(ctx, tool_f, tool_p, looks=("low", "top"), keep_images=True)
            if est_t is None or not est_t.ok:
                break
            top_t, top_t_rgb = _views(est_t)
            st2, sinfo = yield from ctx.call(SEE.striker_job, est_t, top_t, top_t_rgb, pool="cpu")
            ctx.note("striker again", sinfo)
            if st2 is not None:
                st = st2
                targets = targets_for(st)
            continue
        ctx.note("grasp: holding", round(r, 3))
        yield from ctx.run({a: Path(best["up"], 0.0, settle_tol=0.02, cap=6, what="lift")}, "lift")
        held = best
    if held is None:
        ctx.result["fail"] = ctx.result.get("fail", "grasp")
        yield from S.hold(ctx)
    a, ih = held["hold"].arm, held["ih"]
    ctx.result["arm"] = a
    _dev(ctx, "all", {"tag": "lifted"})
    # how the tool sits in the pinch after the lift, from the hand's own wrist camera (the camera is fixed to the hand, so where the
    # ball shows in its image depends only on how the tool sits in the fingers; behind the ball is the table here, unlike over the
    # keys, one of which has the ball's colour). A two-finger pinch on a round handle is a hinge: a tool held off its balance point
    # can swing about it. In held-out truth it did not (the ball's height after the lift matched the rigid hold within ~1 mm, the
    # strikes touched the keys), so this is a guard: only a clear turn (> 2.5 deg) changes the hold, and it stands for the row.
    ih = yield from _measure(ctx, a, ih, st.lab, "lifted")

    # strike the keys from left to right (again while the episode runs)
    for p_ in range(PASSES):
        prev, done = (None, None), 0
        for j, tgt in enumerate(targets):
            plan = yield from ctx.call(STR.plan_go, ctx.arms, a, ctx.q[a].clone(), ih, tgt, prev, first=(j == 0), pool="cpu")
            if plan is None:
                ctx.note("key out of reach", j)
                ctx.result["reach"] = f"{j}/{len(targets)}"
                break
            yield from ctx.run({a: Path(plan["go"], 0.0, settle_tol=0.04, cap=2, what=f"over{j}")}, f"over{j}")
            down, ok = yield from ctx.call(STR.plan_down, ctx.arms, a, ctx.q[a].clone(), ih, plan["xy"], plan["zs"], plan["R"], pool="cpu")
            yield from ctx.run({a: Path(down, 0.0, settle_tol=0.03, cap=2, what=f"strike{j}")}, f"strike{j}")
            _dev(ctx, "all", {"tag": f"strike{j}"})
            # (the head stops on the key while the hand goes on by PRESS; in held-out truth the next strikes still touched, so the
            # hold is not changed here)
            prev = (plan["psi"], plan["beta"])
            done += 1
            ctx.note("struck", j, {"spot": plan["spot"], "how": plan.get("how"), "psi": round(math.degrees(plan["psi"])), "beta": round(math.degrees(plan["beta"])),
                                   "elev": round(math.degrees(ih.elev(plan["psi"], plan["beta"])), 1), "turned": round(math.degrees(ih.turned), 1)})
        ctx.result["passes"] = p_ + 1
        ctx.result["struck"] = done
        if float(ctx.grip[a]) < 0.5 * MISS:
            ctx.note("tool lost", round(float(ctx.grip[a]), 3))
            ctx.result["fail"] = "tool lost"
            break
        if done == 0:
            break
        # still running: rise clear before the next pass
        p, R = ctx.arms.fk(a, ctx.q[a])
        p = p.numpy().astype(np.float64)
        yield from ctx.run({a: Line(ctx.arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, HOVER]), R, 0.0, 0.016, cap=10, what="rise")}, "rise")
    yield from S.hold(ctx)


def _measure(ctx, a, ih, lab, tag):
    """The tool's pose in the hand from the hand's own wrist camera (no motion). -> the InHand to use from now on."""
    if lab is None:
        return ih
    yield from ctx.steps(1)
    p, R = ctx.arms.fk(a, ctx.q[a])
    ih2, info = yield from ctx.call(STR.measure_job, ih, R.numpy(), p.numpy(), ctx.wrist_cam(a), ctx.rgb(calib.WRIST_NAMES[a]).copy(), lab,
                                    S.wrist_self_mask(ctx, a), pool="cpu")
    ctx.note("in hand", tag, info)
    if tag == "lifted" and ctx.shell.hook and info.get("seen"):
        _dev(ctx, "look", {"rgb": ctx.rgb(calib.WRIST_NAMES[a]).copy(), "cam": ctx.wrist_cam(a), "view": None, "kind": "inhand", "arm": a})
    return ih2
