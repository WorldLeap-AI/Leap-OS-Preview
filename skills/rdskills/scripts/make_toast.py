"""'Pick up two slices of bread, place them into the toaster, and press the lever down.'

1. Both hands up and back; the head camera gives the box-like things on the table. Which of them is the toaster is settled by
   looking at them from straight above with a wrist camera: the one with two long openings in a top well over the table.
   The same look gives the slots; a second look from a little aside gives the top's height (where the openings of both looks fall
   together); two close looks at the end facing the robot give the lever's knob in 3-D.
2. The bread: a close look from straight above the row of standing slices; the height of their tops by touch (closed fingers down
   onto a top edge until the arm is held up), once. An end slice is taken by the middle of its top edge: at the pre-grasp pose the
   wrist camera, which sits in the hand's middle plane, shows how far the slice is off that plane, and the hand lines up on it.
   Lifted straight out, carried hanging (it centres itself under the fingers), lowered into a slot with its plane along the slot,
   let go with the fingertips just over the rim. A slice that will not go in goes back into the rack. When no single hand reaches
   both rack and toaster, the slice is turned level and handed to the other hand, as the human demonstrations do.
   Up to three tries per slot (the row's other end if a take fails); the second slice from the end the first came from.
3. The lever is pressed down with closed fingers, from above and outside, until it stops; both hands go back to where they started.
Everything comes from the instruction, the images, the joints, the gripper reading and the robot model
(see _make_toast_see.py, _make_toast_top.py, _make_toast_move.py).
"""

import numpy as np

from .. import calib, skills as S
from ..ground import script
from . import _make_toast_move as MV
from . import _make_toast_see as SE


def press_lever(ctx, toaster):
    """The lever with the hand on the toaster's side (the other one if that hand cannot reach it)."""
    lever = toaster.lever
    for arm in (toaster.arm, 1 - toaster.arm):
        pl = yield from ctx.call(MV.plan_press, ctx.arms, arm, lever, ctx.q[arm], 0.0, MV.PRESS_PHI, pool="cpu")
        if pl is None:
            ctx.note("no press plan for this hand", arm)
            continue
        went = yield from MV.press(ctx, arm, lever)
        ctx.result["press"] = round(went, 4)
        yield from S.retreat(ctx, arm)
        return went
    ctx.result["press"] = "out of reach"
    return 0.0


T_LAST_SLICE = 1020  # no new slice is started after this step (of 1400)


def one_slice(ctx, toaster, slot, k):
    """One slice from the rack into `slot`. -> 'placed' | 'put back' (it would not go in; it stands in the rack again) | 'dropped' |
    'none' (no slice to be had) | 'retry' (the take failed; the row's other end, or the other hand, may do)."""
    got = yield from SE.find_slices(ctx, toaster, slot)
    if got:
        sl0, arm0, free0 = got[0]
        ok = yield from ctx.call(MV.plan_pick, ctx.arms, arm0, sl0, ctx.q[arm0], free0, pool="cpu")
        if ok is None:  # the measured slice is out of this hand's reach after all: look again from the other hand's side
            ctx.note("measured slice out of reach", arm0)
            got = yield from SE.find_slices(ctx, toaster, slot, arm_pref=1 - arm0, exclude_arm=arm0)
    if not got:
        ctx.note("no slice found", k)
        return "none"
    sl, arm, free = got[0]
    handover = sl.info.get("mode") == "handover"
    plan = yield from ctx.call(MV.plan_pick, ctx.arms, arm, sl, ctx.q[arm], free, pool="cpu")
    if plan is None:
        ctx.note("no pick plan", arm, np.round(sl.c, 3).tolist())
        ctx.mem.setdefault("mt_bad_free", []).append(np.asarray(free, dtype=np.float64))
        yield from S.retreat(ctx, arm)
        return "retry"
    half_h = plan.hang + MV.TCP_BELOW_TOP  # half the slice's (estimated) height
    bottom = 2.0 * plan.hang + MV.TCP_BELOW_TOP + 0.005  # the slice's lowest point under the TCP (its middle hangs `hang` under it)
    if not handover:
        pl = yield from ctx.call(MV.plan_place, ctx.arms, arm, slot, plan.hang, bottom, plan.q_pre, pool="cpu")
        if pl is None:  # this hand could take the slice but not put it into the slot: do not take it (a dropped slice spoils the rest)
            ctx.note("no place plan for this hand", arm)
            yield from S.retreat(ctx, arm)
            return "none"
    else:  # both ends of the handover must be possible before the slice leaves the rack (it hangs as it stood: the pick's rotation)
        toward = np.array([1.0, 0.0, 0.0]) if arm == 0 else np.array([-1.0, 0.0, 0.0])
        pg = yield from ctx.call(MV.plan_give, ctx.arms, arm, plan.R.cpu().numpy(), plan.hang, plan.q_pre, toward, pool="cpu")
        pt = yield from ctx.call(MV.plan_take, ctx.arms, 1 - arm, half_h, ctx.shell.q_wide[1 - arm], toward, slot,
                                 2.0 * (half_h - MV.TAKE_IN) + 0.02, pool="cpu")
        if pg is None or pt is None:
            ctx.note("no handover plan before taking", pg is None, pt is None)
            yield from S.retreat(ctx, arm)
            return "none"
    ctx.note("pick", arm, round(plan.phi), np.round(sl.c, 3).tolist(), round(sl.width, 3), round(sl.top, 3), "handover" if handover else "")
    yield from MV.to_pre_grasp(ctx, plan)
    for _ in range(2):  # line the hand up on the slice as the wrist camera sees it from here (twice if it was far off)
        shift = yield from SE.edge_offset(ctx, plan, sl)
        if shift is None or float(np.linalg.norm(shift)) < 0.001:
            break
        yield from MV.nudge_pre(ctx, plan, shift)
        if float(np.linalg.norm(shift)) < 0.004:
            break
    held = yield from MV.take(ctx, plan)
    if not held:
        ctx.note("pick failed", arm)
        ctx.mem.pop("mt_slice_free", None)
        ctx.mem.setdefault("mt_bad_free", []).append(np.asarray(free, dtype=np.float64))  # the next try takes the row's other end
        yield from S.retreat(ctx, arm)
        return "retry"
    ctx.mem["mt_slice_free"] = np.asarray(free, dtype=np.float64)  # the second slice from the same end: its neighbour is gone
    hang = plan.hang
    if handover:
        got_hang = yield from MV.hand_over(ctx, arm, half_h, plan.hang, slot)
        if got_hang is None:
            ctx.note("handover failed")
            yield from S.retreat(ctx, 1 - arm)
            if float(ctx.grip[arm]) > MV.EMPTY:  # still in the giving hand: back into the rack (let go anywhere else it falls flat)
                yield from MV.put_back(ctx, plan)
                yield from S.retreat(ctx, arm)
                return "put back"
            yield from S.retreat(ctx, arm)
            return "dropped"
        yield from S.retreat(ctx, arm)
        arm, hang = 1 - arm, got_hang
        bottom = hang + half_h + 0.01
    centre = 0.5 * (toaster.slots[0].c[:2] + toaster.slots[1].c[:2])  # over the top's middle the slice is shown to the head camera
    res = yield from MV.carry_and_insert(ctx, arm, slot, hang, bottom, centre, SE.held_slice, ctx.head.pos[:2])
    ctx.note("insert", k, res)
    out = "placed"
    if res == "lost":
        out = "dropped"
    elif res != "placed":
        if not handover:  # back where it came from: a slice let go anywhere else falls flat and spoils the score
            yield from MV.put_back(ctx, plan)
            out = "put back"
        else:
            yield from S.release(ctx, arm)
            out = "dropped"
    yield from S.retreat(ctx, arm)
    return out


@script(r"pick up two slices of bread.*toaster.*press the lever")
def bread_into_toaster(ctx):
    yield from S.observe_pose(ctx)
    toaster = yield from SE.find_toaster(ctx)
    if toaster is None:
        ctx.result["fail"] = "no toaster"
        yield from S.finish(ctx)
        return
    ctx.result["slots"] = len(toaster.slots)
    # fill the slot farther from the hand on the toaster's side first: that hand then never passes over a slice already standing in the other
    rb = calib.ARM_BASE_POS[toaster.arm]
    slots = sorted(toaster.slots, key=lambda s: -float(np.hypot(s.c[0] - rb[0], s.c[1] - rb[1])))
    placed = 0
    for k, slot in enumerate(slots[:2]):
        for attempt in range(3):
            if ctx.t > T_LAST_SLICE:  # what is left is for the lever and the way home
                ctx.note("no time for another slice", k)
                break
            res = yield from one_slice(ctx, toaster, slot, k)
            if res == "placed":
                placed += 1
            if res in ("placed", "put back", "dropped") or (res == "none" and attempt >= 1):
                break
    ctx.result["placed"] = placed
    if toaster.lever is not None:
        yield from press_lever(ctx, toaster)
    else:
        ctx.result["press"] = "no lever"
    yield from S.finish(ctx)
