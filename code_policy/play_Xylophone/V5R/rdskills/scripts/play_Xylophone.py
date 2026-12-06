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
   during pickup. The wrist takes a braced posture for striking; prefer a grasp from which the holding arm
   reaches the most keys in order. The gripper reading says whether the handle is between the fingers; a miss is retried.
5. Strike every key from left to right: the head swings down from well above the key onto its top face (it touches it), and rises
   clear again before it moves over the next key.
6. The end (skills.work_until_done): the script's own record says whether every key has been struck in order - a key counts when
   its downward swing was planned and run to its end with the tool still between the fingers (the gripper reading after it). If so,
   the hand takes the tool to its start pose and lets go there, away from the instrument, and the script keeps checking; if a key
   could not be struck (out of reach, the tool slipped out), the row is struck again from that key on (a lost tool is looked for and
   taken again first; nothing found or measured: look again later).
Inputs: head and wrist RGB, joints, the instruction, robot / camera / table calibration, SAM 3. No asset, mesh or layout fact."""

from __future__ import annotations

import math

import numpy as np

from .. import calib, skills as S
from ..ground import phrase_prompts, script
from ..motion import Grip, Hold, JointMove, Line, Path, safe_joint_move
from . import _play_Xylophone_see as SEE
from . import _play_Xylophone_strike as STR

TZ = calib.TABLE_Z
PRESS = 0.006  # [src:rl] Follow-through below the observed face, selected in whole-row trials.
HOVER = 0.065  # [src:hand-set] Existing approach clearance above the observed key.
OPEN_HALF = 0.0225  # [src:hand-set] Fingers' half opening on the way down to the handle
MISS = 0.012  # [src:measured] Closed-gripper reading distinguishing an empty pinch in pickup trials.


def resumed_keys(old_keys, old_marks, new_keys):
    """Carry the completed left-to-right prefix across an unambiguous new observation."""
    result = [False] * len(new_keys)
    if old_keys is None or old_marks is None or len(old_keys) != len(new_keys):
        return result
    for j,(old,new,done) in enumerate(zip(old_keys,new_keys,old_marks)):
        # [src:common-sense] Both centres must describe the same visible face.
        delta = np.linalg.norm(np.asarray(old.centre) - new.centre)
        if not done or delta >= min(old.width,new.width)/2:
            break
        result[j] = True
    return result


def _views(est):
    top = next((v for v in (est.views or []) if v.name == "top"), None)
    return top, (est.info.get("images") or {}).get("top")


@script(r"pick up the (?P<tool>.+?) and strike all (?:the )?(?P<inst>.+?) keys from left to right")
def strike_keys_left_to_right(ctx, tool, inst):
    tool_p, inst_p = phrase_prompts(tool), phrase_prompts(inst)
    # what the script knows and has done: the keys (left to right), which have been struck in a run from the left, the hold on the tool
    R = ctx.mem.setdefault("xylophone", {"keys": None, "struck": [], "held": None, "ih": None, "st": None, "tool_f": None, "inst_f": None,
                                         "targets": None, "obst": None})

    def targets_for(st_):
        out = []
        for k in R["keys"]:
            top = k.info.get("hull_top") or k.top
            top = max(float(top), float(k.top) - 0.004)  # the hull over a key's face; never far below the instrument's measured top
            # the key's middle first; if the arm cannot get there, points of its face nearer the robot (still well on the key)
            # (a key sounds when struck between its nodes, where the pins hold it: never further out than ~0.18 of its length from the
            # middle, the nodes being ~0.28 out)
            spots = [k.centre - f * k.length * k.along for f in (0.0, 0.1, 0.18)]
            out.append((spots, top + st_.r_head - PRESS, top + st_.r_head + HOVER))
        return out

    def look(ctx):
        """Find the instrument and the tool, its keys left to right and the tool's shape. -> False when something was not found."""
        yield from S.observe_pose(ctx)
        head_rgb = ctx.rgb("cam_head").copy()
        fi = yield from S.see(ctx, inst_p, threshold=0.08, max_area=150000)
        ft = yield from S.see(ctx, tool_p, threshold=0.08)
        yield from S.scene(ctx)
        if not fi or not ft:
            ctx.result["fail"] = "instrument or tool not found"
            return False
        inst_f = fi[0]
        tool_f = next((f for f in ft if (f.mask & inst_f.mask).sum() < 0.3 * f.mask.sum()), None)
        if tool_f is None and R.get("refresh"):
            # [src:common-sense] A dropped mallet can lie over the instrument;
            # verify the detector's tool proposal in the wrist views below.
            tool_f = ft[0]
        if tool_f is None:
            ctx.result["fail"] = "tool not found apart from the instrument"
            return False

        # the instrument and its keys
        same = False
        if R.get("refresh") and R.get("row_image") is not None and R["keys"]:
            same, points = yield from ctx.call(SEE.same_instrument, R["row_image"], R["row_mask"], head_rgb, inst_f.mask, pool="cpu")
            ctx.note("stationary row", bool(same), points)
        if same:
            keys = R["keys"]
        else:
            est_i = yield from S.inspect(ctx, inst_f, inst_p, looks=("low", "top"), keep_images=True)
            if est_i is None or not est_i.ok:
                ctx.result["fail"] = "no instrument estimate"
                return False
            top_v, top_rgb = _views(est_i)
            keys, kinfo = yield from ctx.call(SEE.keys_job, est_i, ctx.head, head_rgb, inst_f.mask, top_v, top_rgb, pool="cpu")
            ctx.note("keys", kinfo, [k.brief() + [k.src, k.info.get("hull_top")] for k in keys])
            surface = yield from ctx.call(STR.visible_instrument_surface, est_i.points, keys, pool="cpu")
            R.update(row_image=head_rgb, row_mask=inst_f.mask.copy(), instrument_surface=surface)
        ctx.result["keys"] = len(keys)
        if len(keys) < 2:
            ctx.result["fail"] = "keys not found"
            return False

        # the tool
        est_t = yield from S.inspect(ctx, tool_f, tool_p, looks=("low", "top"), keep_images=True, arm=R.get("tool_eye"))
        if est_t is None or not est_t.ok:
            ctx.result["fail"] = "no tool estimate"
            return False
        top_t, top_t_rgb = _views(est_t)
        eye = (calib.WRIST_NAMES.index(top_t.cam.name) if top_t is not None and top_t.cam.name in calib.WRIST_NAMES
               else (R.get("tool_eye") if R.get("tool_eye") is not None else int(float(tool_f.xy[0])>0)))
        st, sinfo = yield from ctx.call(SEE.striker_job, est_t, top_t, top_t_rgb, pool="cpu")
        ctx.note("striker", sinfo)
        reference = R.get("observed_tool") if R.get("refresh") else None
        if st is None or st.lab is None or not STR.grip_points(st) or not SEE.same_head_colour(reference,st):
            # A clipped view can leave a round part without an observable grasping segment.
            other = 1-eye
            est_t2 = yield from S.inspect(ctx, tool_f, tool_p, looks=("low", "top"), keep_images=True, arm=other)
            if est_t2 is not None and est_t2.ok:
                top_t, top_t_rgb = _views(est_t2)
                other_st, other_info = yield from ctx.call(SEE.striker_job, est_t2, top_t, top_t_rgb, pool="cpu")
                ctx.note("striker from the other hand", other_info)
                if other_st is not None and SEE.same_head_colour(reference,other_st) and (st is None or STR.grip_points(other_st)):
                    st = other_st
                    eye = other
        R["observing_eye"] = eye
        if st is None or not SEE.same_head_colour(reference,st):
            R["tool_eye"] = 1-eye
            ctx.result["fail"] = "tool shape not read"
            return False
        if st.lab is not None and R.get("observed_tool") is None:
            R["observed_tool"] = st
        marks = resumed_keys(R["keys"], R["struck"], keys)
        if R.get("refresh"):
            ctx.note("recovered prefix", sum(marks))
        R.update(keys=keys, struck=marks, inst_f=inst_f, tool_f=tool_f, st=st, held=None, ih=None, refresh=False)
        R["targets"] = targets_for(st)
        R["obst"], _ = S.obstacles_except(ctx, tool_f.mask)
        return True

    def take(ctx):
        """Pick the tool up (the grasp from which the holding arm reaches the most keys); then how it sits in the pinch, from the
        hand's own wrist camera. -> False when no grasp held it."""
        st, targets, obst, tool_f, inst_f = R["st"], R["targets"], R["obst"], R["tool_f"], R["inst_f"]
        held, tries = None, 0
        tried_arms = []
        while held is None and tries < 3:
            tries += 1
            order = (0, 1) if st.head[0] < 0 else (1, 0)
            if R.get("prefer_arm") is not None:
                other = R["prefer_arm"]
                order = (other, 1-other)
            best = None
            for a in order:  # (after a miss the same arm may try again: the tool has been measured again)
                gp = yield from ctx.call(STR.plan_grasp, ctx.arms, a, ctx.q[a].clone(), st, targets, OPEN_HALF, obstacles=obst, pool="cpu")
                if gp is not None and (best is None or STR.pickup_rank(gp) < STR.pickup_rank(best)):
                    best = gp
                if best is not None and STR.preferred_pickup(best, len(targets)):
                    break
            if best is None:
                ctx.note("no grasp", tries)
                ctx.result["fail"] = "no grasp"
                # [src:common-sense] Reobserve the handle when the current estimate admits no pickup.
                R.update(refresh=True, tool_eye=1-R["observing_eye"])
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
                p, Rh = ctx.arms.fk(a, ctx.q[a])
                p = p.numpy().astype(np.float64)
                yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
                yield from ctx.run({a: Line(ctx.arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.06]), Rh, 1.0, 0.015, cap=12, what="up")}, "up")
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
                    R.update(st=st, targets=targets, tool_f=tool_f)
                continue
            ctx.note("grasp: holding", round(r, 3))
            yield from ctx.run({a: Path(best["up"], 0.0, settle_tol=0.02, cap=6, what="lift")}, "lift")
            held = best
        if held is None:
            ctx.result["fail"] = ctx.result.get("fail", "grasp")
            return False
        a, ih = held["hold"].arm, held["ih"]
        ctx.result["arm"] = a
        # Measure the position of the ball in the grasp before carrying it over the keyboard.
        ih = yield from _measure(ctx, a, ih, st.lab, "lifted")
        R.update(held=held, ih=ih, tool_eye=None, free_lag=None, protect_camera=False, swung=False, retry_key=None, previous_wrist=None)
        return True

    def strike_row(ctx, j0):
        """Strike the keys from j0 on, left to right; each one struck is recorded. -> the number struck (the row stops at a key out of
        reach or when the tool is no longer between the fingers)."""
        a, ih, targets = R["held"]["hold"].arm, R["ih"], R["targets"]
        ih = STR.brace_for_stroke(ih, ctx.arms, float(ctx.grip[a]))
        for j in range(j0, len(R["struck"])):  # a key is struck again only with every key right of it
            R["struck"][j] = False
        prev, done = (None, None), 0
        for j in range(j0, len(targets)):
            tgt = targets[j]
            retrying = R.get("retry_key") == j
            if retrying:
                spots,z_low,z_high = tgt
                # [src:common-sense] Reapproach from the other half of the same observed key.
                tgt = ([tuple(2*np.asarray(spots[0])-np.asarray(x)) for x in reversed(spots)], z_low, z_high)
            plan = yield from ctx.call(STR.plan_go, ctx.arms, a, ctx.q[a].clone(), ih, tgt, prev, first=(j == j0),
                                       keys=R["keys"] if R["protect_camera"] else (), surface=R.get("instrument_surface"), pool="cpu")
            if plan is None:
                R["blocked_key"] = j
                ctx.note("key out of reach", j)
                ctx.result["reach"] = f"{j}/{len(targets)}"
                break
            yield from ctx.run({a: Path(plan["go"], 0.0, settle_tol=0.04, cap=2, what=f"over{j}")}, f"over{j}")
            key = R["keys"][j]
            anchor = ih
            aligned = False
            for correction in range(3):  # [src:hand-set] Allow two small visual corrections at clearance.
                p_hover, rot_hover = ctx.arms.fk(a, ctx.q[a])
                views = [(ctx.wrist_cam(h), ctx.rgb(calib.WRIST_NAMES[h]).copy(), S.wrist_self_mask(ctx,h)) for h in (a, 1-a)]
                views.append((ctx.head, ctx.rgb(calib.CAM_NAMES[0]).copy(), None))
                ih, observed = yield from ctx.call(STR.tracked_circle, anchor, rot_hover.numpy(), p_hover.numpy(), views, R["st"].lab, not R["swung"], R.get("previous_wrist"), pool="cpu")
                R["ih"] = ih
                head = p_hover.numpy() + rot_hover.numpy() @ ih.b
                delta = np.asarray(plan["xy"]) - head[:2]
                aligned = np.linalg.norm(delta) < key.width / 4  # [src:common-sense] Keep the head over the central part of the visible key.
                ctx.note("head at hover", j, observed, round(float(np.linalg.norm(delta)), 4), bool(aligned))
                if aligned or correction == 2:  # [src:hand-set] Last check after the two alignment moves.
                    break
                target = ih.tcp((*plan["xy"], plan["zh"]), plan["R"])
                align, usable = yield from ctx.call(STR.line_traj, ctx.arms, a, ctx.q[a].clone(), p_hover.numpy(), target,
                                                     rot_hover, plan["R"], pool="cpu")
                if not usable:
                    break
                yield from ctx.run({a: Path(align, 0.0, what="align key")}, "align key")
            if not aligned:
                R["blocked_key"] = j
                break
            stroke, ok = yield from ctx.call(STR.plan_stroke, ctx.arms, a, ctx.q[a].clone(), ih, plan["xy"], plan["zs"], plan["R"], pool="cpu")
            if not ok or not stroke:
                R["blocked_key"] = j
                break
            R["swung"] = True
            progress, lag = 0, None
            def measure_reversal():
                nonlocal progress, lag
                progress += 1
                # [src:model] The symmetric out-and-back path reverses after its descending half.
                if progress == len(stroke)//2:
                    p_actual, rot_actual = ctx.arms.fk(a, ctx.q[a])
                    head_actual = p_actual.numpy() + rot_actual.numpy() @ ih.b
                    lag = max(0., head_actual[2] - plan["zs"])
            yield from ctx.run({a: Path(stroke, 0.0, cap=0, what=f"strike{j}")}, f"strike{j}", until=measure_reversal)
            protected_before = R["protect_camera"]
            if lag is not None:
                free_lag = R["free_lag"]
                if free_lag is None:
                    R["free_lag"] = lag
                else:
                    # [src:hand-set] Allow ordinary variation in FK height at reversal relative to the best stroke in this grasp.
                    if lag > max(1.6*free_lag, .45*ih.r):
                        R["protect_camera"] = True
                    R["free_lag"] = min(free_lag, lag)
            R["previous_wrist"] = ctx.rgb(calib.WRIST_NAMES[a]).copy()
            # [src:common-sense] Reverse immediately at the bottom and finish at the hover before moving sideways.
            prev = (plan["psi"], plan["beta"])
            held_now = float(ctx.grip[a]) >= 0.5 * MISS
            # [src:hand-set] A shortfall in joint-FK height larger than the observed ball radius calls for another approach.
            if lag is not None and lag > 1.25*ih.r and not protected_before and held_now:
                R["protect_camera"] = True
                ctx.note("short reversal", j)
                R["blocked_key"] = j
                break
            R["retry_key"] = None
            R["struck"][j] = bool(ok) and held_now  # the swing ran to its end with the tool between the fingers
            done += 1
            ctx.note("struck", j, {"spot": plan["spot"], "how": plan.get("how"), "psi": round(math.degrees(plan["psi"])), "beta": round(math.degrees(plan["beta"])),
                                   "elev": round(math.degrees(ih.elev(plan["psi"], plan["beta"])), 1), "turned": round(math.degrees(ih.turned), 1),
                                   "down_ok": bool(ok), "held": held_now})
            if not held_now:
                break
        ctx.result["struck"] = sum(R["struck"])
        if float(ctx.grip[a]) < 0.5 * MISS:
            ctx.note("tool lost", round(float(ctx.grip[a]), 3))
            ctx.result["fail"] = "tool lost"
        return done

    def check(ctx):
        """Done when every key has been struck in a run from the left and the tool is still held (the gripper reading)."""
        if R["keys"] is None or R.get("refresh"):
            return False, {"stage": "look"}
        if R["held"] is None or float(ctx.grip[R["held"]["hold"].arm]) < 0.5 * MISS:
            return False, {"stage": "grasp"}
        j = next((k for k, ok in enumerate(R["struck"]) if not ok), None)
        return j is None, {"stage": "strike", "from": j}

    def repair(ctx, what):
        if what["stage"] == "look":
            ok = yield from look(ctx)
            if not ok:
                return False
        if what["stage"] in ("look", "grasp"):
            if R["held"] is not None and float(ctx.grip[R["held"]["hold"].arm]) < 0.5 * MISS:  # lost: open, out of the way, find it again
                a = R["held"]["hold"].arm
                yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
                yield from S.retreat(ctx, a)
                R.update(held=None, refresh=True)
                ok = yield from look(ctx)
                if not ok:
                    return False
            ok = yield from take(ctx)
            if not ok:
                return False
        j = next((k for k, ok in enumerate(R["struck"]) if not ok), None)
        if j is None:
            return True
        R["blocked_key"] = None
        n = yield from strike_row(ctx, j)
        blocked = R["blocked_key"]
        if blocked is None:
            return n > 0
        if R.get("retry_key") != blocked:
            R.update(retry_key=blocked, protect_camera=True)
            ctx.note("reapproach key", blocked)
        else:
            # [src:common-sense] After both approaches fail, return the tool away
            # from the keys and acquire it again with the opposite arm first.
            a = R["held"]["hold"].arm
            yield from home(ctx)
            R.update(held=None, ih=None, refresh=True, retry_key=None, prefer_arm=1-a)
            ctx.note("change grasp", blocked, 1-a)
        return True

    def home(ctx):
        """The reset: the tool stays in the hand on the way to the start pose and is let go there, away from the instrument."""
        if R["held"] is not None:
            a = R["held"]["hold"].arm
            yield from S.go_home(ctx, arms=(a,), grip=0.0)
            yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="let_go")}, "let_go")
        yield from S.go_home(ctx)

    yield from S.work_until_done(ctx, check, repair, home=home)


def _measure(ctx, a, ih, lab, tag):
    """The tool's pose in the hand from the hand's own wrist camera (no motion). -> the InHand to use from now on."""
    if lab is None:
        return ih
    yield from ctx.steps(1)
    p, R = ctx.arms.fk(a, ctx.q[a])
    ih2, info = yield from ctx.call(STR.measure_job, ih, R.numpy(), p.numpy(), ctx.wrist_cam(a), ctx.rgb(calib.WRIST_NAMES[a]).copy(), lab,
                                    S.wrist_self_mask(ctx, a), pool="cpu")
    ctx.note("in hand", tag, info)
    cam = ctx.wrist_cam(a)
    ih2 = STR.calibrate_disc(ih2, R.numpy(), p.numpy(), cam, info)
    centre = p.numpy() + R.numpy() @ ih2.b
    _, _, depth = cam.project(centre)
    if not info.get("seen") or not np.isfinite(depth) or depth <= 0:
        return ih2
    # [src:measured] Before carrying the tool, its segmented disc has an unobstructed background in the holding wrist.
    circle = (*info["uv"], info["r_px"])
    if not np.isfinite(circle).all() or circle[2] <= 0:
        return ih2
    arc = yield from ctx.call(STR.shaft_circle, ctx.rgb(calib.WRIST_NAMES[a]).copy(), lab, circle[2], circle[:2], pool="cpu")
    if arc is not None and abs(arc[1]-circle[1]) < circle[2]/3 and .75 < arc[2]/circle[2] < 1.3:
        # [src:hand-set] Calibrate the opposed arcs only when their size and vertical centre agree with the pickup disc.
        bias = ih2.b - R.numpy().T @ (cam.backproject(depth,arc[0],arc[1])-p.numpy())
        ih2 = STR.replace(ih2, info={**ih2.info, "arc_reference": (arc[2], arc[2]*depth, bias, arc[0])})
    u, v, radius = circle
    bias = ih2.b - R.numpy().T @ (cam.backproject(depth, u, v) - p.numpy())
    ih2 = STR.replace(ih2, info={**ih2.info, "circle_reference": (radius, radius * depth, bias, u)})
    return ih2
