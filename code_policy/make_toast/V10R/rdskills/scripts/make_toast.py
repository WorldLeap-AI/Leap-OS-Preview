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
3. The lever is pressed down with closed fingers, from above and outside, until it stops.
4. Then the script's own check (skills.work_until_done): two wrist views resolve different slices in the two slot mouths
   and the lever was pressed; what is missing is done again; then both hands go back to where they started and it keeps
   looking from there.
Everything comes from the instruction, the images, the joints, the gripper reading and the robot model
(see _make_toast_see.py, _make_toast_top.py, _make_toast_move.py).
"""

import math

import numpy as np
import torch

from .. import calib, flat, skills as S, two_hands as TH
from ..ground import script
from ..motion import Grip, Hold, JointMove
from . import _make_toast_move as MV
from . import _make_toast_seat as SV
from . import _make_toast_see as SE


def lever_parking(arms, arm, q, plan, options, slots, housing):
    """Choose where the opposite wrist can stay during this approach and stroke."""
    other = 1-arm
    R, _, touch, above, _ = plan
    contact, ok = arms.follow(arm, torch.as_tensor(touch, dtype=torch.float32), R, above, iters=40)
    bottom, ok_down = arms.follow(arm, torch.as_tensor(touch-MV.PRESS_PLAN*MV.Z, dtype=torch.float32), R, contact, iters=40)
    if not ok or not ok_down:
        return None
    # [src:hand-set] Use the same ten joint-space samples per leg as the slot view planner.
    path = flat.line_samples(q[arm], above, 10) + flat.line_samples(above, contact, 10) + flat.line_samples(contact, bottom, 10)
    for parked in options:
        if TH.path_gap(arms, arm, path, [parked]) < TH.MARGIN:
            continue
        if torch.equal(q[other], parked) or SV.route_clear(arms, other, q, [parked], slots, housing):
            return parked
    return None


def clear_lever_camera(ctx, toaster, arm, plan):
    other = 1-arm
    observer, earlier = ctx.mem["mt_last_lever_view"]
    options = [ctx.q[other]]
    # [src:common-sense] Only an empty wrist can leave its observation position.
    if min(float(ctx.tg[other]), float(ctx.grip[other])) >= .3:
        if observer == other:
            options.append(earlier)
        options.extend([ctx.shell.q_wide[other], ctx.q_start[other]])
    slots = [SV.slot_geometry(s) for s in toaster.slots]
    housing = (toaster.box, toaster.top)
    target = yield from ctx.call(lever_parking, ctx.arms, arm, ctx.q.clone(), plan, options, slots, housing, pool="cpu")
    if target is None:
        ctx.note("no clear route past lever camera", arm)
        return False
    if torch.equal(ctx.q[other], target):
        return True
    why = yield from ctx.run({other: JointMove(target, 1., what="clear lever camera")}, "clear lever camera")
    if why:
        return False
    # Check the actual settled position against the same stroke before moving the press hand.
    parked = yield from ctx.call(lever_parking, ctx.arms, arm, ctx.q.clone(), plan, [ctx.q[other]], slots, housing, pool="cpu")
    return parked is not None


def press_lever(ctx, toaster):
    """The lever with the hand on the toaster's side (the other one if that hand cannot reach it)."""
    lever = toaster.lever
    for arm in (toaster.arm, 1 - toaster.arm):
        pl = yield from ctx.call(MV.plan_press, ctx.arms, arm, lever, ctx.q[arm], 0.0, MV.PRESS_PHI, pool="cpu")
        if pl is None:
            ctx.note("no press plan for this hand", arm)
            continue
        if "mt_last_lever_view" in ctx.mem:
            def prepare(c, pressing, plan):
                return (yield from clear_lever_camera(c, toaster, pressing, plan))
            went = yield from MV.press(ctx, arm, lever, prepare=prepare)
            if went is None:
                continue
        else:
            went = yield from MV.press(ctx, arm, lever)
        ctx.result["press"] = round(went, 4)
        yield from S.retreat(ctx, arm)
        return went
    ctx.result["press"] = "out of reach"
    return 0.0


# [src:rl] which way round the hand takes a slice, by the close top look's strip width (SE.STRIP_LEAN_MM): take restarts from 141 saved
# second-slice starts of development seed 300 (runs/tk1, 827 takes, outcome = the slice picked): strips under ~10 mm (the slice leans
# back onto its neighbour) were picked 65/93 with the closing axis towards the free side against 63/158 away; strips of 18-22 mm 136/136
# away against 6/83 towards.
LEAN_AXIS = 1
WIDE_AXIS = -1
# (runs/tk2, 909 restarted takes of the narrow-strip starts: shifting the hand 2 / 4 / 6 mm further towards the free side only lowered
# the share picked, 74 -> 64 / 45 / 25 % with the closing axis towards the free side: no extra shift)


def take_axis(sl):
    """Which way round the hand should take this slice (plan_pick's axis_pref). From above, a slice that leans away from the
    camera over the row shows some of its face (a wide strip in the close top look); one that leans back towards its neighbour
    shows only its top edge (a narrow strip). Which finger should meet it first follows the lean."""
    w = (sl.info or {}).get("strip_mm")
    if w is None:
        return 0
    return LEAN_AXIS if float(w) < SE.STRIP_LEAN_MM else WIDE_AXIS


def one_slice(ctx, toaster, slot, k, second=None, arm_pref=1):
    """One slice from the rack into `slot`. -> 'placed' | 'put back' (it would not go in; it stands in the rack again) | 'dropped' |
    'none' (no slice to be had) | 'retry' (the take failed; the row's other end, or the other hand, may do).
    second: optional next slot and index for an overlapping rack approach after this slice seats."""
    delivery = ctx.mem.get("mt_held_delivery")
    if delivery is not None:
        destination, carrier, hang, bottom = delivery
        if destination != k:
            return "holding"
        if float(ctx.grip[carrier]) < MV.EMPTY:
            ctx.mem.pop("mt_held_delivery")
            return "dropped"
        # Clear space with the empty hand; the carrier stays closed. Re-measure before insertion.
        yield from S.retreat(ctx, 1-carrier)
        centre = np.mean([s.c[:2] for s in toaster.slots], axis=0)
        result = yield from MV.carry_and_insert(ctx, carrier, slot, hang, bottom, centre,
                                                 SE.held_slice, ctx.head.pos[:2], after_transfer=True)
        if result in ("placed", "lost"):
            ctx.mem.pop("mt_held_delivery")
            yield from S.retreat(ctx, carrier)
            return "placed" if result == "placed" else "dropped"
        return "holding"
    pending = ctx.mem.pop("mt_waiting_slice", None)
    if pending is not None:
        pending_k, prepared = pending
        sl, arm, free, plan, handover, half_h, bottom = prepared
        if pending_k == k and float(ctx.grip[arm]) >= MV.EMPTY:
            ctx.note("using slice already lifted by rack hand", k, arm)
            return (yield from after_take(ctx, toaster, slot, k, arm, plan, handover, half_h, bottom, second))
        if float(ctx.grip[arm]) >= MV.EMPTY:
            yield from MV.put_back(ctx, plan)
        yield from S.retreat(ctx, arm)
    blocked_arm = ctx.mem.pop("mt_other_approach",None)
    if blocked_arm is None:
        got = yield from SE.find_slices(ctx,toaster,slot,arm_pref=arm_pref)
    else:
        got = yield from SE.find_slices(ctx,toaster,slot,arm_pref=1-blocked_arm,exclude_arm=blocked_arm)
        if not got:
            got = yield from SE.find_slices(ctx,toaster,slot,arm_pref=arm_pref)
    if got:
        sl0, arm0, free0 = got[0]
        ok = yield from ctx.call(MV.plan_pick, ctx.arms, arm0, sl0, ctx.q[arm0], free0, pool="cpu")
        if ok is None:  # the measured slice is out of this hand's reach after all: look again from the other hand's side
            ctx.note("measured slice out of reach", arm0)
            got = yield from SE.find_slices(ctx, toaster, slot, arm_pref=1 - arm0, exclude_arm=arm0)
    if not got:
        ctx.note("no slice found", k)
        return "none"
    prepared = yield from prepare_take(ctx, slot, k, *got[0])
    if isinstance(prepared, str):
        return prepared
    return (yield from from_take(ctx, toaster, slot, k, *prepared, second=second))


def rack_clearance(arms, qs, home, plan):
    """Check the empty hand against the planned approach, descent, and extraction.
    Select a nearby resting pose that clears both the rack hand and its own transit."""
    arm, other = plan.arm, 1 - plan.arm
    active = flat.line_samples(qs[arm], plan.q_pre)
    def sample_track(q, begin, end):
        # [src:hand-set] Sample the Cartesian motion at fingertip-length intervals.
        count = max(1, int(math.ceil(np.linalg.norm(end-begin) / calib.TIP)))
        for fraction in np.linspace(0., 1., count+1)[1:]:
            goal = begin + fraction * (end-begin)
            q_next, ok = arms.follow(arm, torch.as_tensor(goal,dtype=torch.float32), plan.R, q)
            if not ok:
                break
            active.append(q_next)
            q = q_next
        return q
    qg = sample_track(plan.q_pre, plan.p_pre, plan.p_grasp)
    sample_track(qg, plan.p_grasp, plan.p_lift)
    q_short = sample_track(qg, plan.p_grasp, plan.p_short)
    sample_track(q_short, plan.p_short, plan.p_pull)
    def gap(park):
        return TH.path_gap(arms, arm, active, [park])
    current = gap(qs[other])
    # [src:hand-set] Use the existing 75 mm concurrent movement allowance when possible.
    preferred = PARALLEL_MARGIN
    if current >= preferred:
        return None, current, current
    options = [(current, 0., None)]
    for fraction in (0., .25, -.25, .5, -.5, .75, -.75):
        # [src:model] Open space beside a shoulder is reached by yawing the empty hand
        # from its own observed home posture within the X5's first joint limits.
        park = home.clone()
        bound = arms.q_hi[0] if fraction > 0 else arms.q_lo[0]
        park[0] += abs(fraction) * (bound-park[0])
        path = flat.line_samples(qs[other], park)
        if not bool(arms.clear(other, torch.stack(path)).all()):
            continue
        room = gap(park)
        transit = TH.path_gap(arms,other,path,[qs[arm]])
        if transit < TH.MARGIN and transit < flat.arms_gap(arms,*qs) - TH.LEAD_SLACK:
            continue
        options.append((room, float((park-qs[other]).abs().max()), park))
    ample = [v for v in options if v[0] >= preferred]
    room, _, park = min(ample,key=lambda v:v[1]) if ample else max(options,key=lambda v:v[0])
    return park, current, room


def clear_grasp_route(ctx, plan):
    arm, other = plan.arm, 1 - plan.arm
    park, before, room = yield from ctx.call(rack_clearance, ctx.arms, ctx.q, ctx.q_start[other], plan, pool="cpu")
    ctx.note("rack approach clearance", arm, round(before,3), round(room,3), park is not None)
    if room < PARALLEL_MARGIN:
        return False
    if park is not None:
        empty = CheckedHand(ctx,TH.Pair(),other)
        move = JointMove(park, float(ctx.tg[other]), what="clear rack hand")
        try:
            yield from empty.run({other:move}, "clear rack hand")
        except NoRoom:
            return False
        _, measured, _ = yield from ctx.call(rack_clearance, ctx.arms, ctx.q, ctx.q_start[other], plan, pool="cpu")
        if measured < PARALLEL_MARGIN:
            return False
    return True


def prepare_take(ctx, slot, k, sl, arm, free, concurrent=False):
    """Line up on a measured edge after checking the entire route to the slot."""
    handover = sl.info.get("mode") == "handover"
    pref = take_axis(sl)
    ctx.note("take axis", pref, (sl.info or {}).get("strip_mm"))
    plan = yield from ctx.call(MV.plan_pick, ctx.arms, arm, sl, ctx.q[arm], free, axis_pref=pref, pool="cpu")
    if plan is None:
        ctx.note("no pick plan", arm, np.round(sl.c, 3).tolist())
        ctx.mem.setdefault("mt_bad_free", []).append(np.asarray(free, dtype=np.float64))
        yield from S.retreat(ctx, arm)
        return "retry"
    half_h = plan.hang + MV.TCP_BELOW_TOP  # half the slice's (estimated) height
    bottom = 2.0 * plan.hang + MV.TCP_BELOW_TOP + 0.005  # the slice's lowest point under the TCP (its middle hangs `hang` under it)
    ctx.mem.pop("mt_take_phi%d" % arm, None)
    ctx.mem.pop("mt_take_R%d" % arm, None)
    if not handover:
        plan2, pl = yield from ctx.call(MV.plan_pick_place, ctx.arms, arm, sl, ctx.q[arm], free, slot, pref, pool="cpu")
        if plan2 is not None:  # the take whose lean the insert can repeat (the slice keeps its turn in the pinch)
            plan = plan2
            half_h = plan.hang + MV.TCP_BELOW_TOP
            bottom = 2.0 * plan.hang + MV.TCP_BELOW_TOP + 0.005
            ctx.mem["mt_take_phi%d" % arm] = float(plan.phi)
        if pl is None:
            ctx.note("direct insert out of reach: plan transfer", arm)
            handover = True
    if handover:
        toward = np.array([1.0, 0.0, 0.0]) if arm == 0 else np.array([-1.0, 0.0, 0.0])
        pg = yield from ctx.call(MV.plan_give, ctx.arms, arm, plan.R.cpu().numpy(), plan.hang, plan.q_pre, toward, pool="cpu")
        pt = yield from ctx.call(MV.plan_take, ctx.arms, 1 - arm, half_h, ctx.shell.q_wide[1 - arm], toward, slot,
                                 2.0 * (half_h - MV.TAKE_IN) + 0.02, pool="cpu")
        if pg is None or pt is None:
            ctx.note("no handover plan before taking", pg is None, pt is None)
            yield from S.retreat(ctx, arm)
            return "none"
    if concurrent:
        # The toaster hand is occupied. Only take a route already clear of that hand.
        _, room, _ = yield from ctx.call(rack_clearance, ctx.arms, ctx.q, ctx.q_start[1-arm], plan, pool="cpu")
        if room < PARALLEL_MARGIN:
            return "retry"
    elif not (yield from clear_grasp_route(ctx,plan)):
        ctx.note("rack approach: remeasure from the other hand", arm)
        ctx.mem["mt_other_approach"] = arm
        ctx.mem.pop("mt_slice_free", None)
        return "retry"
    ctx.note("pick", arm, round(plan.phi), np.round(sl.c, 3).tolist(), round(sl.width, 3), round(sl.top, 3), "handover" if handover else "")
    yield from MV.to_pre_grasp(ctx, plan)
    for _ in range(2):  # line the hand up on the slice as the wrist camera sees it from here (twice if it was far off)
        shift = yield from SE.edge_offset(ctx, plan, sl)
        if shift is None or float(np.linalg.norm(shift)) < 0.001:
            break
        yield from MV.nudge_pre(ctx, plan, shift)
        if float(np.linalg.norm(shift)) < 0.004:
            break
    return sl, arm, free, plan, handover, half_h, bottom


def from_take(ctx, toaster, slot, k, sl, arm, free, plan, handover, half_h, bottom, second=None):
    """From the aligned pre-grasp to the slot."""
    MV.dev(ctx, "pre_take", k=k, arm=arm, handover=bool(handover), far=bool(sl.info.get("far")))
    gap = {"min": flat.arms_gap(ctx.arms, *ctx.q)}
    held = yield from _gap_watch(ctx, MV.take(ctx, plan), gap)
    ctx.note("take minimum clearance", arm, round(gap["min"],3))
    # (no second round with the hand the other way round here: development seed 301 whole episodes (c7), it took the slice 14 times
    # in 49 at ~100 steps and failed 35 times at ~180-230 steps before the usual back-off and new look: more time lost than won)
    if not held:
        ctx.note("pick failed", arm)
        ctx.mem.pop("mt_slice_free", None)
        ctx.mem.pop("mt_slice_top", None)
        ctx.mem.pop("mt_measured_edges", None)
        ctx.mem.setdefault("mt_bad_free", []).append(np.asarray(free, dtype=np.float64))  # the next try takes the row's other end
        yield from MV.clear_failed_take(ctx, plan, sl.top)
        MV.dev(ctx, "slice_end", out="retry", k=k, handover=handover)
        return "retry"
    ctx.mem["mt_slice_free"] = np.asarray(free, dtype=np.float64)  # the second slice from the same end: its neighbour is gone
    if not handover:  # the hand's turn at the grasp: how the slice sits in the pinch (MV.carry_and_insert puts it in so)
        ctx.mem["mt_take_R%d" % arm] = plan.R.cpu().numpy().astype(np.float64).tolist()
    return (yield from after_take(ctx, toaster, slot, k, arm, plan, handover, half_h, bottom, second))


def withdraw_after_release(ctx, arm):
    """Move the empty hand off the mouth after the other script has stopped."""
    other = 1 - arm
    def try_goal(hand, target):
        checker = CheckedHand(ctx, TH.Pair(), hand)
        move = JointMove(target, 1., what="clear after release")
        try:
            yield from checker.run({hand:move}, "clear after release")
        except NoRoom:
            return False
        # [src:hand-set] Same observed-joint tolerance as the library's parked test.
        return float((ctx.q[hand] - target).abs().max()) <= .06
    for target in (ctx.shell.q_wide[arm], ctx.q_start[arm]):
        if (yield from try_goal(arm, target)):
            return True
    if float(ctx.tg[other]) >= .3 and float(ctx.grip[other]) >= .3:
        if (yield from try_goal(other, ctx.q_start[other])):
            return (yield from try_goal(arm, ctx.shell.q_wide[arm]))
    return False


def after_take(ctx, toaster, slot, k, arm, plan, handover, half_h, bottom, second):
    """Transfer when needed. After seating the first slice, prepare the next grasp across the table."""
    hang = plan.hang
    if handover:
        MV.dev(ctx, "ho_start", k=k, arm=arm)
        got_hang = yield from MV.hand_over(ctx, arm, half_h, plan.hang, slot, look=SE.held_slice)
        if got_hang is None:
            ctx.note("handover failed")
            yield from S.retreat(ctx, 1 - arm)
            if float(ctx.grip[arm]) > MV.EMPTY:  # still in the giving hand: back into the rack (let go anywhere else it falls flat)
                yield from MV.put_back(ctx, plan)
                yield from S.retreat(ctx, arm)
                MV.dev(ctx, "slice_end", out="put back", k=k, handover=handover, why="handover")
                return "put back"
            yield from S.retreat(ctx, arm)
            MV.dev(ctx, "slice_end", out="dropped", k=k, handover=handover, why="handover")
            return "dropped"
        taker = 1 - arm
        toward = np.array([1.0 if taker else -1.0, 0.0, 0.0])  # [src:model] Giving direction between the arm bases.
        ctx.mem["mt_transfer_outline%d" % taker] = yield from SE.transferred_slice(ctx, taker, toward)
        yield from S.retreat(ctx, arm)
        arm, hang = taker, got_hang
        bottom = hang + half_h + 0.01
    centre = 0.5 * (toaster.slots[0].c[:2] + toaster.slots[1].c[:2])
    row = ctx.mem.get("mt_row")
    across = second is not None and row is not None and arm == toaster.arm and (
        (1 if arm == 1 else -1) * (centre[0] - row[0][0]) > TH.D_ARM)
    def insert(h):
        return (yield from MV.carry_and_insert(h, arm, slot, hang, bottom, centre, SE.held_slice, h.head.pos[:2], after_transfer=handover))
    if across:
        res = yield from insert_and_look(ctx, arm, insert, toaster, second, previous_transfer=handover)
    else:
        res = yield from insert(ctx)
    ctx.note("insert", k, res)
    out = "placed"
    if res == "lost":
        out = "dropped"
    elif res in ("placed needs retreat", "released unverified"):
        cleared = yield from withdraw_after_release(ctx, arm)
        if not cleared:
            ctx.mem["mt_pending_withdrawal"] = arm
        if res == "released unverified" or not cleared:
            ctx.mem.setdefault("mt_unverified_seats", set()).add(k)
            out = "unverified"
    elif res != "placed":
        if not handover:  # back where it came from: a slice let go anywhere else falls flat
            yield from MV.put_back(ctx, plan)
            out = "put back"
        else:
            # Keep this transferred slice closed in the receiving hand for a measured serial retry.
            ctx.mem["mt_held_delivery"] = (k, arm, hang, bottom)
            out = "holding"

    if out != "holding" and res not in ("placed needs retreat", "released unverified") and not (across and res == "placed"):
        yield from S.retreat(ctx, arm)
    MV.dev(ctx, "slice_end", out=out, k=k, handover=handover, why=res)
    return out


# ------------------------------------------------------------------------------------------------ two hands at once (MAIN_RULINGS 31)
# Each hand runs its own part as a sub-script (two_hands.hand: every move of that hand goes through two_hands.go, which starts it
# only when the two arms' paths stay at least two_hands.MARGIN apart step for step, and otherwise waits or parks the empty hand).
PARALLEL_MARGIN = .075  # [src:hand-set] Extra path clearance for tracking error during overlapping moves.


class NoRoom(Exception):
    """The checked motion never started."""


class CheckedHand:
    def __init__(self, ctx, pair, arm):
        self.ctx, self._pr, self.arm = ctx, pair, arm
        self.hand = TH.hand(ctx, pair, arm)

    def __getattr__(self, name):
        return getattr(self.hand, name)

    def run(self, motions, name=None, until=None):
        if set(motions) != {self.arm}:
            self.ctx.note("declined cross-hand command", self.arm, name)
            raise NoRoom(motions, name, until)
        m = motions[self.arm]
        if isinstance(m, (Grip, Hold)):
            return (yield from self.hand.run(motions, name, until))
        # [src:hand-set] Keep 75 mm of predicted clearance to allow for servo lag. A
        # blocked approach is replanned after 32 local waiting steps. Explicit retreats
        # are checked here too; suppress the generic automatic park while waiting.
        why = yield from TH.go(self.ctx, self._pr, self.arm, m, name, until=until,
                               margin=PARALLEL_MARGIN, max_wait=32, holding=True)
        if why == "no room":
            if until is not None:
                S._s1.end_guard(self.ctx, self.arm)
            raise NoRoom(motions, name, until)
        return why


def _gap_watch(ctx, gen, rec):
    """gen passed through (ctx.parallel only calls next() on it), keeping the smallest distance between the two arms' body models
    (flat.arms_gap) seen at its control steps in rec['min'] (noted afterwards)."""
    while True:
        rec["min"] = min(rec["min"], flat.arms_gap(ctx.arms, ctx.q[0], ctx.q[1]))
        try:
            v = next(gen)
        except StopIteration as e:
            return e.value
        except NoRoom as exc:
            return exc
        yield v


def _both(ctx, pr, gens, what):
    """two_hands.both on {arm: sub-script} -> [arm 0's result, arm 1's result]; the arms' smallest distance, the waits and give-ups
    noted."""
    entering = flat.arms_gap(ctx.arms, *ctx.q)
    gap = {"min": entering}
    r = yield from TH.both(ctx, pr, _gap_watch(ctx, gens[0], gap), _gap_watch(ctx, gens[1], gap))
    info = {"min_gap": round(gap["min"], 3), "entry_gap": round(entering,3), "waited": dict(pr.waited), "no_room": dict(pr.no_room)}
    ctx.note("two hands:", what, info)
    MV.dev(ctx, "two", what=what, **info)
    return r


# [src:hand-set] Expand the projected top footprint by .03 m when filtering other objects.
def _on_box(xy, box, pad=0.03):
    """Whether the level point xy lies on the toaster's top outline (find_toaster's box), with a pad."""
    if box is None:
        return False
    bc, yaw, lo, sh = box
    v = np.asarray(xy, dtype=np.float64)[:2] - np.asarray(bc, dtype=np.float64)[:2]
    a = abs(float(v[0] * math.cos(yaw) + v[1] * math.sin(yaw)))
    c = abs(float(-v[0] * math.sin(yaw) + v[1] * math.cos(yaw)))
    return a < 0.5 * lo + pad and c < 0.5 * sh + pad


def row_view(ctx, arm, c0, z_guess):
    # [src:hand-set] Near-wrist pose search heights and lateral offsets for seeing the rack.
    plan = yield from ctx.call(ctx.rig.plan_top_look, arm, np.array([c0[0], c0[1], z_guess]), ctx.q[arm], (0.18, 0.21, 0.15, 0.24, 0.13),
                               SE.TOP_LOOK_OFFS, pool="cpu")
    if plan is None:
        ctx.note("two hands: no top look at the row", arm)
        return None
    rgb, cam = yield from SE._look(ctx, arm, plan, "look_bread_top")
    sm = S.wrist_self_mask(ctx, arm)
    return {"c0": np.asarray(c0, dtype=np.float64).copy(), "z_top": None, "rgb": rgb, "cam": cam, "sm": sm}


def bread_prelook(ctx, arm, row):
    """The start, the bread hand (opening): find_slices' close look from straight above the row and the touch on a top edge, while the
    other hand looks at the toaster. -> dict(c0, z_top (None if the touch gave nothing sane), rgb, cam, sm) or None."""
    c0, d, z_guess = row
    view = yield from row_view(ctx, arm, c0, z_guess)
    if view is None:
        return None
    rgb, cam, sm = view["rgb"], view["cam"], view["sm"]
    # [src:hand-set] Search within .12 m of the measured row centre, as in find_slices.
    strips = yield from ctx.call(SE.slices_job, cam, rgb, z_guess, c0, 0.12, SE.BREAD_PROMPTS, sm)
    if not strips:
        yield from S.retreat(ctx, arm)
        return None
    out = view
    st = min(strips, key=lambda q: float(np.linalg.norm(np.asarray(q["top"]) - c0)))
    zt = yield from SE.row_height_from_views(ctx, arm, c0, d, z_guess, cam, strips)
    if zt is None:
        zt = yield from MV.touch_top(ctx, arm, st["top"], st["n"], st["u"], z_guess)
    yield from S.retreat(ctx, arm)
    # [src:hand-set] Same height plausibility bands as the serial rack observation.
    if zt is not None and z_guess - 0.03 < zt < z_guess + 0.07 and SE.TZ + 0.04 < zt < SE.TZ + 0.30:  # find_slices' rule
        out["z_top"] = float(zt)
    return out


def opening(ctx, cands):
    """The start with both hands: the hand on the first toaster candidate's side gives the toaster (find_toaster's looks, that hand
    only) while the other hand takes the close look down at the row of slices and touches their tops (find_slices then uses both).
    The head looked at both from where the hands started (toaster_cands; bread_row). -> Toaster or None (find_toaster as before)."""
    xy0, mask0 = cands[0][2], cands[0][1].mask
    t_arm = 1 if xy0[0] > 0 else 0
    b_arm = 1 - t_arm
    row = yield from SE.bread_row(ctx, mask0)
    if row is None:
        return None
    pr = TH.Pair()
    gens = {t_arm: SE.find_toaster(CheckedHand(ctx, pr, t_arm), cands, arms=(t_arm,)), b_arm: bread_prelook(CheckedHand(ctx, pr, b_arm), b_arm, row)}
    r = yield from _both(ctx, pr, gens, "opening")
    toaster, pre = r[t_arm], r[b_arm]
    if isinstance(toaster, NoRoom):
        toaster = None
    if isinstance(pre, NoRoom):
        pre = None
    if toaster is not None and pre is not None and not _on_box(pre["c0"], toaster.box):
        ctx.mem["mt_pre_look"] = pre
        if pre["z_top"] is not None and pr.no_room[b_arm] == 0:
            ctx.mem["mt_slice_top"] = pre["z_top"]
            ctx.note("slice tops measured", round(pre["z_top"], 4), "guess was", round(float(row[2]), 4), "(the other hand, at the start)")
    return toaster


class InsertingHand(CheckedHand):
    """The hand carrying the first slice has priority. A refused motion has not started."""
    def __init__(self, ctx, pair, arm, state):
        super().__init__(ctx, pair, arm)
        self.state = state

    def run(self, motions, name=None, until=None):
        # let_go is an in-place gripper command. The other hand also checks the
        # returned gripper reading before entering the rack during this motion.
        if name == "let_go":
            self.state["opening_first"] = True
        try:
            why = yield from super().run(motions, name, until)
        except NoRoom:
            self.state["clear"] = True
            while not self.state["secondary_finished"]:
                yield from self.ctx.steps(1)
            if not self.state["parked"] and not self.state["released"]:
                raise
            why = yield from super().run(motions, name, until)
        if name == "carry_joints":
            self.state["above_toaster"] = True
        if name == "let_go":
            self.state["released"] = True
            self.state["opening_first"] = False
        return why


class RackHand(CheckedHand):
    """Keep each rack move checked. A refused move can resume after the other hand clears."""
    def __init__(self, ctx, pair, arm, state):
        super().__init__(ctx, pair, arm)
        self.state = state

    def run(self, motions, name=None, until=None):
        if name == "close" and self.state["picking"]:
            while not (self.state["released"] or self.state["first_done"] or self.state["clear"]):
                yield from self.ctx.steps(1)
            if not self.state["released"] or not (float(self.ctx.grip[1-self.arm]) > MV.LOOSE):
                raise NoRoom(motions, name, until)
            MV.dev(self.ctx, "parallel_close_start", arm=self.arm)
        if not self.state["clear"]:
            try:
                return (yield from super().run(motions, name, until))
            except NoRoom:
                pass
        if not self.state["picking"]:
            raise NoRoom(motions, name, until)
        # The calling generator preserves its exact position. No action has run on refusal.
        self.state["paused"] = True
        while not self.state["serial"]:
            yield
        return (yield from super().run(motions, name, until))


def insert_and_look(ctx, arm, insert, toaster, next_slot, previous_transfer=False):
    other = 1 - arm
    slot, k = next_slot
    pair = TH.Pair()
    state = dict(above_toaster=False, clear=False, secondary_finished=False, parked=False,
                 first_done=False, opening_first=False, released=False, picking=False, paused=False, serial=False)
    primary = InsertingHand(ctx, pair, arm, state)
    secondary = RackHand(ctx, pair, other, state)
    parking_hand = CheckedHand(ctx, pair, other)

    def first():
        res = None
        try:
            res = yield from insert(primary)
            if res == "placed":
                yield from S.retreat(primary, arm)
        except NoRoom:
            if res == "placed":
                res = "placed needs retreat"
            else:
                res = "released unverified" if state["released"] else "blocked" if float(ctx.grip[arm]) >= MV.EMPTY else "lost"
            ctx.note("first hand: path still blocked", arm, res)
        finally:
            state["first_done"] = True
        return res

    def secondary_work():
        view = prepared = None
        try:
            while not (state["above_toaster"] or state["first_done"] or state["clear"]):
                yield from ctx.steps(1)
            row, height = ctx.mem.get("mt_row"), ctx.mem.get("mt_slice_top")
            if state["above_toaster"] and not state["first_done"] and not state["clear"] and row is not None and height is not None:
                view = yield from row_view(secondary, other, row[0], height)
                if view is not None and not state["clear"]:
                    ctx.mem["mt_pre_look"] = view
                    # This rack hand may already have supplied the first slice by transfer.
                    # Consider its own route to the other slot, including another transfer if needed.
                    options = yield from SE.find_slices(secondary, toaster, slot, arm_pref=other, available_arm=other,
                                                        exclude_arm=arm if previous_transfer else None)
                    ctx.mem.pop("mt_pre_look", None)
                    if options and not state["clear"]:
                        prepared = yield from prepare_take(secondary, slot, k, *options[0], concurrent=True)
            if isinstance(prepared, tuple):
                # An opening wider than the existing loose-pinch bound
                # permits the separate rack hand to descend with its fingers open.
                def may_descend():
                    return (state["released"] or state["opening_first"]) and float(ctx.grip[arm]) > MV.LOOSE
                while not (may_descend() or state["first_done"] or state["clear"]):
                    yield from ctx.steps(1)
                if may_descend() and not state["clear"]:
                    sl, rack_arm, free, plan, handover, half_h, bottom = prepared
                    state["picking"] = True
                    ctx.note("second hand begins rack take", k, rack_arm, state["first_done"])
                    MV.dev(ctx, "parallel_take_start", k=k, arm=rack_arm, handover=handover)
                    action = MV.take(secondary, plan)
                    while True:
                        try:
                            step = next(action)
                        except StopIteration as done:
                            return view, prepared, bool(done.value), None
                        if state["paused"]:
                            return view, prepared, False, action
                        yield step
        except NoRoom:
            if state["picking"] and (not state["released"] or not (float(ctx.grip[arm]) > MV.LOOSE)):
                # The rack hand may be partway down with an open pinch. Raise it
                # clear of the measured row before a lateral retreat.
                try:
                    yield from MV.clear_failed_take(parking_hand, plan, sl.top)
                    state["parked"] = TH.parked(ctx, other)
                    return None, None, False, None
                except NoRoom:
                    return None, None, False, None
        try:
            if not TH.parked(ctx, other):
                yield from S.retreat(parking_hand, other)
            state["parked"] = TH.parked(ctx, other)
        except NoRoom:
            try:
                yield from S.go_home(parking_hand, arms=(other,))
                state["parked"] = float((ctx.q[other]-ctx.q_start[other]).abs().max()) < .06  # [src:hand-set] TH.parked tolerance.
            except NoRoom:
                state["parked"] = False
        return view if state["parked"] else None, None, False, None

    def second():
        try:
            return (yield from secondary_work())
        finally:
            state["secondary_finished"] = True

    results = yield from _both(ctx, pair, {arm:first(), other:second()}, "insert and take at rack")
    res = results[arm]
    view, prepared, held, pending = results[other]
    if prepared is None:
        if res == "placed" and view is not None:
            ctx.mem["mt_pre_look"] = view
        return res
    sl, rack_arm, free, plan, handover, half_h, bottom = prepared
    if pending is not None:
        # Only the already released first hand may now be parked to clear the rack route.
        if state["released"] and (yield from clear_grasp_route(ctx, plan)):
            state.update(serial=True, clear=False)
            try:
                held = yield from pending
            except NoRoom:
                held = False
        pending.close()
    if held and float(ctx.grip[other]) >= MV.EMPTY:
        if res == "placed":
            ctx.mem["mt_slice_free"] = np.asarray(free, dtype=np.float64)
            if not handover:
                ctx.mem["mt_take_R%d" % other] = plan.R.cpu().numpy().astype(np.float64).tolist()
            ctx.mem["mt_waiting_slice"] = (k, prepared)
        else:
            yield from MV.put_back(ctx, plan)
            yield from S.retreat(ctx, other)
    else:
        for key in ("mt_slice_free", "mt_slice_top", "mt_measured_edges"):
            ctx.mem.pop(key,None)
        ctx.mem.setdefault("mt_bad_free", []).append(np.asarray(free, dtype=np.float64))
        # A suspended closed pinch can still contain its slice. Return it over the rack.
        if pending is not None and float(ctx.tg[other]) < MV.EMPTY and float(ctx.grip[other]) >= MV.EMPTY:
            yield from MV.put_back(ctx, plan)
            yield from S.retreat(ctx, other)
        else:
            yield from MV.clear_failed_take(ctx, plan, sl.top)
    MV.dev(ctx, "parallel_take_end", k=k, arm=other, held=bool(ctx.mem.get("mt_waiting_slice")), paused=state["paused"])
    return res


@script(r"pick up two slices of bread.*toaster.*press the lever")
def bread_into_toaster(ctx):
    W = {"toaster": None, "slots": [], "placed": {}, "views_tried": set(), "confirmed": False, "view_reset": False, "view_attempts": 0}

    def fill(ctx, k):
        """Fill slot k and prepare the other slot when the work areas are separate."""
        T, slot = W["toaster"], W["slots"][k]
        pending_arm = ctx.mem.get("mt_pending_withdrawal")
        if pending_arm is not None:
            if not (yield from withdraw_after_release(ctx, pending_arm)):
                return False
            ctx.mem.pop("mt_pending_withdrawal")
        if W["placed"].get(k):
            return True
        # A rejected withdrawal is inspected after the hand has moved away.
        # One view cannot resolve a deeply hidden slice. Defer contact in that case.
        uncertain = ctx.mem.get("mt_unverified_seats", set())
        if k in uncertain:
            states = yield from SV.inspect(ctx, T, W["slots"], W["views_tried"], SE.BREAD_PROMPTS)
            ctx.note("check released slice", k, states)
            if states[k] == "occupied":
                W["placed"][k] = True
                uncertain.remove(k)
                ctx.result["placed"] = sum(bool(v) for v in W["placed"].values())
                return True
            if states[k] != "empty":
                return False
            uncertain.remove(k)
        arm_pref = ctx.mem.get("mt_next_arm", 1)
        for _ in range(3):
            o = 1 - k
            second = None
            if len(W["slots"]) == 2 and not W["placed"].get(o) and o not in uncertain:
                second = (W["slots"][o], o)
            # Every attempt may have moved a slice in either mouth.
            W["confirmed"] = W["view_reset"] = False
            W["views_tried"].clear()
            W["view_attempts"] = 0
            res = yield from one_slice(ctx, T, slot, k, second, arm_pref)
            if res == "placed":
                W["placed"][k] = True
                ctx.mem.pop("mt_next_arm", None)
                break
            if res in ("unverified", "holding"):
                break
            arm_pref = 1 - arm_pref
            ctx.mem["mt_next_arm"] = arm_pref  # Try the other approach to this slot.
            if res in ("put back", "dropped"):
                ctx.mem.pop("mt_slice_free", None)
        ctx.result["placed"] = sum(1 for v in W["placed"].values() if v)
        return bool(W["placed"].get(k))

    def press(ctx):
        toaster = W["toaster"]
        went = yield from press_lever(ctx, toaster)
        # A provisional one-view point is tied to the assumed housing plane.
        # After every attempted approach stops shallow, look from a different
        # wrist rather than repeating the same contact on that plane.
        if (not ctx.mem.get("mt_pressed") and isinstance(ctx.result.get("press"), (int, float))
                and went < MV.PRESS_GOOD and toaster.lever.info.get("how") == "one look on the end's plane"):
            W["need_stereo_lever"] = True
            toaster.lever = None
            ctx.note("remeasure shallow one-view contact")

    def first(ctx):
        """Find the toaster, fill both slots (V4R's order), press the lever. -> False if there is no toaster."""
        yield from S.observe_pose(ctx)
        cands = yield from SE.toaster_cands(ctx)
        toaster = (yield from opening(ctx, cands)) if cands else None
        if toaster is None:  # (the toaster hand alone found none: every hand, as before)
            toaster = yield from SE.find_toaster(ctx, cands)
        if toaster is None:
            ctx.result["fail"] = "no toaster"
            return False
        ctx.result.pop("fail", None)
        ctx.result["slots"] = len(toaster.slots)
        # fill the slot farther from the hand on the toaster's side first: that hand then never passes over a slice already standing in the other
        rb = calib.ARM_BASE_POS[toaster.arm]
        W["toaster"] = toaster
        W["slots"] = sorted(toaster.slots, key=lambda s: -float(np.hypot(s.c[0] - rb[0], s.c[1] - rb[1])))[:2]
        for k in range(len(W["slots"])):
            yield from fill(ctx, k)
            if ctx.mem.get("mt_held_delivery"):
                break  # Keep the hand closed while the current delivery is being recovered.
        return True  # the lever comes after the check (both slots filled)

    def check(ctx):
        """Confirm different slice instances in the two measured mouths before pressing."""
        T = W["toaster"]
        if T is None:
            return False, ("start", [], [])
        if T.lever is not None and ctx.mem.get("mt_pressed"):
            return True, None
        px = [None] * len(W["slots"])
        if S.head_sees(ctx, np.array([q.c for q in W["slots"]]))[0]:  # a look only from where the hands are (it decides nothing)
            px = yield from SE.slots_seen(ctx, W["slots"])
        seen = [p is not None and p >= SE.SEEN_PX for p in px]
        ctx.note("check: slots", {"placed": {k: bool(v) for k, v in W["placed"].items()}, "seen_px": px, "pressed": bool(ctx.mem.get("mt_pressed"))})
        todo = [k for k in range(len(W["slots"])) if not W["placed"].get(k)]
        if todo:
            delivery = ctx.mem.get("mt_held_delivery")
            if delivery is not None:
                todo = [delivery[0]]
            return False, ("slots", todo, seen)
        if not W["confirmed"]:
            if W["view_attempts"] >= 2:
                if not W["view_reset"] and not S.at_home(ctx):
                    return False, ("new view", [], seen)
                return None, None
            W["view_attempts"] += 1
            states = yield from SV.inspect(ctx, T, W["slots"], W["views_tried"], SE.BREAD_PROMPTS)
            ctx.note("inspected both slot mouths", states)
            empty = [k for k, state in enumerate(states) if state == "empty"]
            if empty:
                for k in empty:
                    W["placed"].pop(k, None)
                    ctx.mem.get("mt_unverified_seats", set()).discard(k)
                ctx.result["placed"] = sum(bool(v) for v in W["placed"].values())
                return False, ("slots", empty, seen)
            W["confirmed"] = all(state == "occupied" for state in states)
            if not W["confirmed"]:
                return None, None
        if T.lever is None:
            return False, ("find lever", [], seen)
        return False, ("lever", [], seen)

    def repair(ctx, what):
        """No toaster yet: start again. A slot without its slice: fill it. Then the lever. -> False when nothing could be done (the
        hands then go home first)."""
        kind, todo, seen = what
        if kind == "start":
            ok = yield from first(ctx)
            return ok if ok else (yield from idle(ctx))
        if kind == "new view":
            W["view_reset"] = True
            W["view_attempts"] = 0
            yield from S.go_home(ctx)
            return True
        if kind == "find lever":
            T = W["toaster"]
            for arm in (1 - T.arm, T.arm):
                earlier = ctx.q[arm].clone()
                lever = yield from SE.measure_lever(ctx, arm, T.box, T.top, verify_face=bool(W.get("need_stereo_lever")))
                if lever is not None:
                    if W.get("need_stereo_lever") and lever.info.get("how") == "one look on the end's plane":
                        ctx.note("still one view of shallow contact", arm)
                        continue
                    T.lever = lever
                    ctx.mem["mt_last_lever_view"] = (arm, earlier)
                    W.pop("need_stereo_lever", None)
                    return True
            return (yield from idle(ctx))
        if kind == "lever":
            yield from press(ctx)
            return True if ctx.mem.get("mt_pressed") else (yield from idle(ctx))
        did = False
        for k in todo:
            got = yield from fill(ctx, k)
            did = did or got
            if ctx.mem.get("mt_held_delivery"):
                break
        return did if did else (yield from idle(ctx))

    def idle(ctx):
        """Nothing could be done now: the hands go home (the next look is from there)."""
        if ctx.mem.get("mt_held_delivery") or ctx.mem.get("mt_pending_withdrawal") is not None:
            return False
        if not S.at_home(ctx):
            yield from S.go_home(ctx)
        return False

    yield from first(ctx)
    yield from S.work_until_done(ctx, check, repair)
