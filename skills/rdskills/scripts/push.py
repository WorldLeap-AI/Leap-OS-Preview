"""'Push the <object> to align it precisely with the <target>.': push a flat thing across the table until its outline lies on the
target outline. The object is measured with a low and a top wrist look (height, outline, colour), the target with a top look; the motion
that lays one outline on the other comes from shape registration (planar.register). Then strokes (push.choose / plan_stroke): turn it
so that a flat side faces away from the target, push it straight there with two fingers on that side, turn it to its final heading,
looking again from close after every stroke; both hands go home."""

import math
import os

import numpy as np

from .. import calib, planar as PL, push as PU, skills as S
from ..ground import colour_words, phrase_prompts, script

TZ = calib.TABLE_Z
BACK = float(os.environ.get("RDSK_PUSH_BACK", "0.09"))  # the waypoint behind the target, on the target's axis (push.choose `back`)
REACH_X, REACH_Y = 0.52, (-0.36, 0.25)  # the part of the table the hands can work on (robot geometry), for candidate targets
# Caged strokes (push.cage_site / plan_cage): the open fingers astride a narrow part of the object, a turn, a carry and a turn in one
# contact, the way the official human demos push (the hand stays on the T). 0: only the lift-and-look strokes of the first version.
CAGE = os.environ.get("RDSK_PUSH_CAGE", "1") == "1"
CAGE_FAR, CAGE_TURN = 0.03, math.radians(15.0)  # a caged stroke while the object is further than this from its place or turned more
# A caged stroke can end with a straight carry of this length along the final heading (to square the object against both fingers).
# Off by default: held-out (27 strokes with 4 cm) the object then ended 21-28 mm too far along that heading, whatever the turn before.
CAGE_RUN = float(os.environ.get("RDSK_PUSH_RUN", "0"))
CAGE_GAP0 = 0.002  # the fingers come down this far behind the shoulders they push on
# In a caged turn the object follows the hand late: by the play of its neck between the fingers (cage_site 'lag') and, measured
# on held-out strokes that ended with a turn of 72-180 deg (12 strokes), 4-10 deg more. The last turn of a stroke is made that much longer.
CAGE_LAG_MORE = math.radians(6.0)


def _rnd(d):
    return {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v)) for k, v in d.items()}


def _locate(ctx, arm, pred_c, pred_th, yaw_look, template, prompts, h, lab, area):
    """Where the object is now: a close wrist look where it should be, registered to its template; if it is not found well there, the
    hand backs off, the head camera finds it again and the arm on its side looks. -> registration (template -> now) or None."""
    T = None
    seen, info = yield from S.plane_look(ctx, arm, pred_c, yaw_look, prompts, h, lab_ref=lab, area_ref=area)
    if seen is not None:
        T = yield from ctx.call(PL.register, template, seen, pred_th, math.radians(60.0), pool="cpu")
    ctx.note("look", info, None if T is None else {"iou": round(T["iou"], 3), "c": np.round(T["centre"], 4).tolist(), "th": round(math.degrees(T["theta"]), 1)})
    if T is not None and T["iou"] >= 0.6:
        return T
    yield from S.retreat(ctx, arm)
    again = yield from S.see(ctx, prompts, threshold=0.2)
    if not again:
        return T if T is not None and T["iou"] >= 0.4 else None
    if lab is not None:  # only things of the object's own colour (its target can have the same shape)
        rgb = ctx.rgb("cam_head")
        same = [f for f in again if (lambda q: q is not None and S.lab_dist(q, lab) < S.SAME_COLOUR)(S.lab_of(rgb, f.mask))]
        if not same:
            return T if T is not None and T["iou"] >= 0.6 else None
        again = same
    near = min(again, key=lambda f: np.linalg.norm(np.nanmedian(ctx.head.mask_points_on_plane(f.mask, TZ + 0.5 * h), 0)[:2] - pred_c) - 0.05 * f.score)
    pc = np.nanmedian(ctx.head.mask_points_on_plane(near.mask, TZ + 0.5 * h), 0)[:2]
    arm_l = 1 if pc[0] > 0 else 0
    best = T
    for a in (arm_l, 1 - arm_l):
        seen, info = yield from S.plane_look(ctx, a, pc, 0.0, prompts, h, lab_ref=lab, area_ref=area)
        if seen is None:
            continue
        T2 = yield from ctx.call(PL.register, template, seen, pool="cpu")  # any yaw
        ctx.note("relook", info, None if T2 is None else {"iou": round(T2["iou"], 3), "c": np.round(T2["centre"], 4).tolist(), "th": round(math.degrees(T2["theta"]), 1)})
        if T2 is not None and (best is None or T2["iou"] > best["iou"]):
            best = T2
        if best is not None and best["iou"] >= 0.6:
            break
    return best if best is not None and best["iou"] >= 0.4 else None


@script(r"push the (?P<obj>.+?) to (?:align it|match)(?: precisely| exactly)? with the (?P<target>.+?)\.?$")
def push_to_target(ctx, obj, target):
    p_obj, p_tgt = phrase_prompts(obj)[:1], [target] + [" ".join(target.split()[1:])] * (len(target.split()) > 2)
    yield from S.observe_pose(ctx)
    f_obj = yield from S.see(ctx, p_obj, threshold=0.2)
    yield from S.scene(ctx)
    if not f_obj:
        ctx.result["fail"] = "object not found"
        yield from S.hold(ctx)
    # The object and its target can look alike (same outline), and the detector's score does not say which is which. The phrases'
    # colour words decide first: a thing of the colour the instruction gives the target is not the object, if there is another one.
    cw_o, cw_t = colour_words(obj), [w for w in colour_words(target) if w not in colour_words(obj)]
    in_reach = lambda f: abs(f.xy[0]) < REACH_X and REACH_Y[0] < f.xy[1] < REACH_Y[1]
    cand = [f for f in f_obj if in_reach(f) and f.score >= 0.3 * f_obj[0].score] or f_obj[:1]
    first = {id(f) for w in cw_o for f in S.by_colour(cand, w)}
    last = set() if cw_o else {id(f) for w in cw_t for f in S.by_colour(cand, w)}
    cand = [f for f in cand if id(f) in first] + [f for f in cand if id(f) not in first and id(f) not in last] + [f for f in cand if id(f) in last]
    if id(cand[0]) != id(f_obj[0]):
        ctx.note("object by colour", cand[0].info.get("colour"), "not", f_obj[0].info.get("colour"))
    blk = cand[0]

    def targets(blk):
        found = yield from S.see(ctx, p_tgt + p_obj, threshold=0.1)
        found = [f for f in found if (f.mask & blk.mask).sum() < 0.3 * f.mask.sum() and 0.3 * blk.mask.sum() < f.mask.sum() < 4 * blk.mask.sum() and in_reach(f)]
        hit = {id(f) for w in colour_words(target) for f in S.by_colour(found, w)}  # the target's own colour word first
        return [f for f in found if id(f) in hit] + [f for f in found if id(f) not in hit]

    f_tgt = yield from targets(blk)
    if not f_tgt and not CAGE:
        ctx.result["fail"] = "target not found"
        yield from S.hold(ctx)
    # the object: height, outline and colour (low + top looks); if the first target candidate is on the other arm's side, that arm
    # looks at it at the same time
    a_blk = 1 if blk.xy[0] > 0 else 0
    e_first = None
    if f_tgt and (1 if f_tgt[0].xy[0] > 0 else 0) != a_blk and abs(f_tgt[0].xy[0] - blk.xy[0]) > 0.25:
        est, e_first = yield from ctx.parallel(S.inspect(ctx, blk, p_obj, looks=("low", "top"), v=0.18, arm=a_blk, only_arm=True),
                                               S.inspect(ctx, f_tgt[0], p_tgt + p_obj, looks=("top",), guess_height=0.004, v=0.18, arm=1 - a_blk, only_arm=True))
    else:
        est = yield from S.inspect(ctx, blk, p_obj, looks=("low", "top"), v=0.18)
    if est is not None and est.ok and (est.height_seen < 0.5 or est.height < 0.006) and len(cand) > 1:
        # No view from the side saw it stand above the table: it is flat, or the low look missed it. Something flat cannot be pushed
        # (it is more likely the target). If the other look-alike does stand above the table, that one is the object.
        est2 = yield from S.inspect(ctx, cand[1], p_obj, looks=("low", "top"), v=0.18)
        ctx.note("first choice has no height; the other one", None if est2 is None else {"ok": bool(est2.ok), "seen": est2.height_seen, "h": round(est2.height, 4)})
        if est2 is not None and est2.ok and est2.height_seen >= 0.5 and est2.height >= 0.008:
            blk, est, e_first = cand[1], est2, None
            f_tgt = yield from targets(blk)
            if not f_tgt and not CAGE:
                ctx.result["fail"] = "target not found"
                yield from S.hold(ctx)
    if est is None or not est.ok:
        ctx.result["fail"] = "no estimate"
        yield from S.hold(ctx)
    if est.height_seen < 0.5:
        # the height is still a guess (the low look did not find it), and the outline and every later close look are laid out at that
        # height: one more low look from other sides before any pushing
        est3 = yield from S.inspect(ctx, blk, p_obj, looks=("low", "top"), v=0.18, azims=(60.0, -30.0, 90.0))
        ctx.note("height looked for again", None if est3 is None else {"ok": bool(est3.ok), "seen": est3.height_seen, "h": round(est3.height, 4)})
        if est3 is not None and est3.ok and est3.height_seen >= 0.5:
            est = est3
    h = est.height
    views = [(v.cam, v.mask, v.unknown) for v in est.views if v.name in ("head", "top")]
    template = PL.footprint(views, h, np.array(est.centre), span=0.24)
    looks = [k for k in est.info.get("looks", []) if k.get("lab")]
    lab = next((k["lab"] for k in looks if k.get("kind") == "top"), looks[-1]["lab"] if looks else None)
    area = template.area
    T_tc = {"theta": 0.0, "t": np.zeros(2), "c": template.centroid(), "iou": 1.0, "centre": template.centroid()}
    strokes = 0

    def match(f_tgt, e_first):
        """The target: a flat outline on the table (top look), the candidate whose shape matches the object's best."""
        pad, T_tp = None, None
        for k, cand in enumerate(f_tgt[:3]):
            if k == 0 and e_first is not None:
                e_p = e_first
            else:
                e_p = yield from S.inspect(ctx, cand, p_tgt + p_obj, looks=("top",), guess_height=0.004, v=0.18)
            vw = [(v.cam, v.mask, v.unknown) for v in (e_p.views if e_p is not None else []) if v.name in ("head", "top")]
            if len(vw) < 2:
                continue
            centre = np.nanmedian(ctx.head.mask_points_on_plane(cand.mask, TZ), 0)[:2]
            r = PL.footprint(vw, 0.0, centre, span=0.24)
            T = yield from ctx.call(PL.register, template, r, pool="cpu")
            ctx.note("target candidate", np.round(centre, 3).tolist(), None if T is None else round(T["iou"], 3))
            if T is not None and (T_tp is None or T["iou"] > T_tp["iou"]):
                pad, T_tp = r, T
            if T_tp is not None and T_tp["iou"] > 0.75:
                break
        return pad, T_tp

    def uncover():
        """No target in sight, or nothing shaped like the object: it may be lying on its target. Carry it a hand's width aside
        (caged), find it again, then look for the target with the hands out of the head camera's view."""
        c = template.centroid()
        site = yield from ctx.call(PU.cage_site, template, pool="cpu")
        if site is None:
            return None, []
        a_v, far = math.atan2(site["v"][1], site["v"][0]), 0.13
        opts = []
        for k in range(12):
            a = a_v + k * math.pi / 6.0
            e = c + far * np.array([math.cos(a), math.sin(a)])
            if abs(e[0]) < 0.42 and -0.31 < e[1] < 0.02:
                opts.append((abs(PL.wrap(a - a_v)), PL.wrap(a - a_v)))
        stroke, t1 = None, 0.0
        for _, t1 in sorted(opts)[:5]:
            stroke = yield from ctx.call(PU.plan_cage, ctx.arms, ctx.q.clone(), site, c, t1, far, 0.0, (1, 0) if c[0] > 0 else (0, 1), pool="cpu")
            if stroke is not None:
                break
        ctx.note("uncover", None if stroke is None else {"turn1": round(math.degrees(t1), 1), "carry": far, "arm": stroke.arm})
        if stroke is None:
            return None, []
        yield from S.run_stroke(ctx, stroke)
        v1 = np.array([[math.cos(t1), -math.sin(t1)], [math.sin(t1), math.cos(t1)]]) @ np.asarray(site["v"])
        T_new = yield from _locate(ctx, stroke.arm, c + v1 * (far - 0.002), t1, stroke.yaw, template, p_obj, h, lab, area)
        if T_new is None:
            return None, []
        yield from S.observe_pose(ctx)
        found = yield from S.see(ctx, p_tgt + p_obj, threshold=0.1)
        c_now, rgb, keep = PL.move_raster(template, T_new).centroid(), ctx.rgb("cam_head"), []
        for f in found:
            q = S.lab_of(rgb, f.mask)
            if not in_reach(f) or float(np.linalg.norm(np.asarray(f.xy)[:2] - c_now)) < 0.04 or (lab is not None and q is not None and S.lab_dist(q, lab) < S.SAME_COLOUR):
                continue  # out of reach, or the object itself
            if 0.3 * blk.mask.sum() < f.mask.sum() < 4 * blk.mask.sum():
                keep.append(f)
        hit = {id(f) for w in colour_words(target) for f in S.by_colour(keep, w)}
        return T_new, [f for f in keep if id(f) in hit] + [f for f in keep if id(f) not in hit]

    pad, T_tp = yield from match(f_tgt, e_first)
    if CAGE and (T_tp is None or T_tp["iou"] < 0.45):
        T_new, f_tgt2 = yield from uncover()
        if T_new is not None:
            T_tc, strokes = T_new, 1
            if f_tgt2:
                f_tgt = f_tgt2
                pad, T_tp = yield from match(f_tgt, None)
    if T_tp is None or T_tp["iou"] < 0.45:
        ctx.result["fail"] = "target not found" if not f_tgt else "target shape not matched"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    ctx.note("goal", {"dtheta_deg": round(math.degrees(T_tp["theta"]), 1), "t": np.round(T_tp["t"], 4).tolist(), "iou": round(T_tp["iou"], 3), "h": round(h, 4),
                      "area_cm2": round(area * 1e4, 1), "lab": lab})
    ctx.note("sides", [(round(e.length, 3), round(e.s_c, 2), round(e.solid, 2), round(PU._fork(e)[1], 3)) for e in PL.hull_edges(template)[0]])
    last_why, blind, dead = None, 0, []
    # short pushes stick and slip (see push.choose), or go too far when the finger was already at the object: what the last nudge
    # fell short by (or overshot by) is added to (taken off) the next one
    nudge_bias, nudges = 0.0, 0
    cage_dead, caged = 0, 0
    while strokes < 14 and ctx.t < 550:
        cur = PL.move_raster(template, T_tc)
        goal = yield from ctx.call(PL.register, cur, pad, PL.wrap(T_tp["theta"] - T_tc["theta"]), math.radians(12.0), pool="cpu")
        if goal is None:
            break
        c = cur.centroid()
        dth_g = PL.wrap(goal["theta"])
        cg, sg = math.cos(goal["theta"]), math.sin(goal["theta"])
        p_t = np.array([[cg, -sg], [sg, cg]]) @ (c - goal["c"]) + goal["c"] + goal["t"]  # where the centroid should end
        dist_g = float(np.linalg.norm(p_t - c))
        if CAGE and cage_dead < 2 and caged < 6 and (dist_g > CAGE_FAR or abs(dth_g) > CAGE_TURN):
            site = yield from ctx.call(PU.cage_site, cur, pool="cpu")
            stroke, plan = None, None
            if site is not None:
                # turn it in place until its push direction points at its place, carry it there, turn it to its final heading
                # (with CAGE_RUN > 0: to a waypoint that far behind its place on its final axis, then the last stretch straight)
                order = (1, 0) if c[0] > 0 else (0, 1)
                v0 = np.asarray(site["v"])
                v_t = np.array([[cg, -sg], [sg, cg]]) @ v0
                to = p_t - (CAGE_RUN + CAGE_GAP0) * v_t - c if CAGE_RUN > 0 else p_t - c
                d1 = float(np.linalg.norm(to))
                t1 = PL.wrap(math.atan2(to[1], to[0]) - math.atan2(v0[1], v0[0])) if d1 > 0.012 else 0.0
                d1 = d1 + (0.0 if CAGE_RUN > 0 else CAGE_GAP0) if d1 > 0.012 else 0.0
                late = 0.0 if CAGE_RUN > 0 else site["lag"] + CAGE_LAG_MORE
                opts = []
                for a1 in (t1,) + ((t1 - math.copysign(2.0 * math.pi, t1),) if abs(t1) > 0.5 * math.pi else ()):
                    a2 = PL.wrap(dth_g - a1)
                    for b2 in (a2,) + ((a2 - math.copysign(2.0 * math.pi, a2),) if abs(a2) > 0.5 * math.pi else ()):
                        opts.append((abs(a1) + abs(b2), a1, b2))
                opts.sort(key=lambda o: o[0])
                tries = [(a1, d1, b2 + math.copysign(late, b2) if abs(b2) > math.radians(2.0) else 0.0, CAGE_RUN, True) for _, a1, b2 in opts[:3]]
                tries += [(opts[0][1], k * d1, 0.0, 0.0, False) for k in (0.75, 0.55, 0.4, 0.25) if k * d1 > 0.03]
                tries += [(opts[-1][1], k * d1, 0.0, 0.0, False) for k in (0.55, 0.3) if len(opts) > 1 and k * d1 > 0.03]
                for a1, carry, a2, run, whole in tries:
                    stroke = yield from ctx.call(PU.plan_cage, ctx.arms, ctx.q.clone(), site, c, a1, carry, a2, order, carry2=run, pool="cpu")
                    if stroke is not None:
                        plan = (a1, carry, a2, run, whole)
                        break
            ctx.note("cage", None if site is None else {"p": np.round(site["p"], 4).tolist(), "gap": site["gap"], "neck": round(site["neck"], 4), "lag_deg": round(math.degrees(site["lag"]), 1)},
                     {"left_mm": round(1000 * dist_g, 1), "left_deg": round(math.degrees(dth_g), 1)},
                     None if plan is None else {"turn1": round(math.degrees(plan[0]), 1), "carry": round(plan[1], 4), "turn2": round(math.degrees(plan[2]), 1), "run": plan[3], "whole": plan[4]})
            if stroke is not None and ctx.t + stroke.info["steps"] + 45 > 600:
                ctx.note("no time left for this stroke", stroke.info["steps"])
                break
            if stroke is None:
                cage_dead += 1
            else:
                a1, carry, a2, run, whole = plan
                if ctx.shell.hook:  # development: the true pose beside the estimate
                    ctx.shell.hook("pose", ctx, {"c": c, "theta": T_tc["theta"]})
                strokes += 1
                caged += 1
                last_why = "cage"
                ctx.note("stroke", strokes, stroke.kind, "arm", stroke.arm, "amount", round(float(carry), 4), stroke.info)
                yield from S.run_stroke(ctx, stroke)
                v1 = np.array([[math.cos(a1), -math.sin(a1)], [math.sin(a1), math.cos(a1)]]) @ v0
                if whole:  # the whole way: it should now lie on its place
                    pred_c, pred_th, v_end = p_t, T_tc["theta"] + dth_g, v_t
                else:
                    pred_c, pred_th, v_end = c + v1 * max(carry - CAGE_GAP0, 0.0), T_tc["theta"] + a1, v1
                T_new = yield from _locate(ctx, stroke.arm, pred_c, pred_th, stroke.yaw, template, p_obj, h, lab, area)
                if T_new is None:
                    ctx.result["fail"] = "lost the object"
                    break
                moved = float(np.linalg.norm(T_new["centre"] - T_tc["centre"]))
                turned = abs(PL.wrap(T_new["theta"] - T_tc["theta"]))
                ctx.note("caged", {"moved_mm": round(1000 * moved, 1), "turned_deg": round(math.degrees(PL.wrap(T_new["theta"] - T_tc["theta"])), 1),
                                   "off_mm": round(1000 * float(np.linalg.norm(T_new["centre"] - pred_c)), 1),
                                   "off_deg": round(math.degrees(PL.wrap(T_new["theta"] - pred_th)), 1),
                                   "along_mm": round(1000 * float((T_new["centre"] - pred_c) @ v_end), 1),
                                   "left_mm": round(1000 * float((T_new["centre"] - pred_c) @ np.array([-v_end[1], v_end[0]])), 1),
                                   "turn2_deg": round(math.degrees(a2), 1), "whole": bool(whole)})
                if moved < 0.004 and turned < math.radians(3.0):
                    cage_dead += 1
                T_tc = T_new
                continue
        approaching = last_why in ("aim at target", "turn at waypoint", "final push", "final turn", "final turn (other corner)", "nudge")
        nxt, stroke, avoid = None, None, list(dead[-2:])  # not again what has just done nothing
        for _ in range(3):  # if the chosen stroke cannot be reached, a shorter one, then another kind
            nxt = PU.choose(cur, goal, approaching=approaching, avoid=tuple(avoid), back=BACK)
            if nxt is None:
                break
            order = (1, 0) if c[0] > 0 else (0, 1)
            if nxt["why"] == "nudge":
                if nudges >= (3 if CAGE else 4):
                    nxt = None
                    break
                nxt["asked"] = nxt["amount"]
                nxt["amount"] = max(0.003, nxt["amount"] + nudge_bias)
            amount = nxt["amount"]
            for _k in range(5):
                stroke = yield from ctx.call(PU.plan_stroke, ctx.arms, ctx.q.clone(), nxt["kind"], nxt["contact"], nxt["direction"], amount, nxt["gap"], nxt["centre"], order,
                                             curve=nxt.get("curve", 0.0) * (amount / nxt["amount"]), travel=nxt.get("travel"),
                                             step=0.012 if nxt["why"] == "carry" else 0.009, pool="cpu")
                if stroke is not None:
                    break
                amount *= 0.7
                if abs(amount) < (0.012 if nxt["kind"] == "translate" else math.radians(6)):
                    break
            if stroke is not None:
                break
            avoid.append((nxt["why"], nxt["kind"]))
        ctx.note("pose", {"c": np.round(cur.centroid(), 4).tolist(), "left_mm": round(1000 * float(np.linalg.norm(goal["t"])), 1), "left_deg": round(math.degrees(goal["theta"]), 1)},
                 None if nxt is None else _rnd(nxt))
        if ctx.shell.hook:  # development: lets the eval harness log the true pose beside this estimate
            ctx.shell.hook("pose", ctx, {"c": cur.centroid(), "theta": T_tc["theta"]})
        if nxt is None:
            ctx.result["aligned"] = bool(float(np.linalg.norm(goal["t"])) < 0.006 and abs(goal["theta"]) < math.radians(6.0))
            break
        if stroke is None:
            ctx.note("no reachable stroke")
            ctx.result["fail"] = "stroke out of reach"
            break
        if ctx.t + stroke.info["steps"] + 45 > 600:
            ctx.note("no time left for this stroke", stroke.info["steps"])
            break
        strokes += 1
        last_why = nxt["why"]
        ctx.note("stroke", strokes, stroke.kind, "arm", stroke.arm, "amount", round(float(stroke.amount), 4), stroke.info)
        yield from S.run_stroke(ctx, stroke)
        # where the shape should be now (push: the arc's chord; turn: the measured turn model)
        if stroke.kind == "translate" and nxt.get("travel") is not None:
            pred_c, pred_th, yaw_look = c + stroke.amount * np.asarray(nxt["travel"]), T_tc["theta"], stroke.yaw
        elif stroke.kind == "translate":
            curve = nxt.get("curve", 0.0) * (stroke.amount / nxt["amount"])
            half = 0.5 * curve  # the chord of the arc points half the turn off the first heading
            ch, sh = math.cos(half), math.sin(half)
            chord = stroke.amount * (math.sin(half) / half if abs(half) > 1e-4 else 1.0)
            pred_c = c + chord * (np.array([[ch, -sh], [sh, ch]]) @ stroke.direction)
            pred_th, yaw_look = T_tc["theta"] + curve, stroke.yaw + curve
        else:
            pred_c = c + PU.turn_shift(stroke.direction, stroke.amount)
            pred_th = T_tc["theta"] + math.copysign(max(abs(stroke.amount) * PU.TURN_GAIN - PU.TURN_DEAD, 0.0), stroke.amount)
            yaw_look = stroke.yaw + stroke.amount
        # a turn that leaves more than 45 deg still to turn is followed by the next turn without a look (once): the model is good
        # enough to start the next turn, and a look comes before anything is pushed
        left_after = abs(nxt["amount"]) - abs(stroke.amount) if stroke.kind == "turn" else 0.0
        if stroke.kind == "turn" and left_after > math.radians(45.0) and blind == 0:
            blind = 1
            d = pred_c - c
            T_tc = {"theta": pred_th, "t": T_tc["t"] + d, "c": T_tc["c"], "iou": T_tc["iou"], "centre": T_tc["centre"] + d}
            ctx.note("no look after this turn (model)", {"c": np.round(pred_c, 4).tolist(), "th": round(math.degrees(pred_th), 1)})
            continue
        blind = 0
        T_new = yield from _locate(ctx, stroke.arm, pred_c, pred_th, yaw_look, template, p_obj, h, lab, area)
        if T_new is None:
            ctx.result["fail"] = "lost the object"
            break
        # a stroke that left the object where it was (the pusher did not reach it) is not chosen again right away
        moved = float(np.linalg.norm(T_new["centre"] - T_tc["centre"]))
        turned = abs(PL.wrap(T_new["theta"] - T_tc["theta"]))
        if nxt["why"] == "nudge":
            nudges += 1
            went = float((T_new["centre"] - T_tc["centre"]) @ np.asarray(nxt["direction"]))
            nudge_bias = float(np.clip(nudge_bias + (nxt["asked"] - went), -0.03, 0.006 if CAGE else 0.012))
            ctx.note("nudge", {"asked_mm": round(1000 * nxt["asked"], 1), "went_mm": round(1000 * went, 1), "bias_mm": round(1000 * nudge_bias, 1)})
        elif moved < 0.002 and turned < math.radians(2.0):
            dead.append((nxt["why"], nxt["kind"]))
            ctx.note("stroke had no effect", nxt["why"])
        else:
            dead.clear()
        T_tc = T_new
    ctx.result["strokes"] = strokes
    yield from S.go_home(ctx)
    yield from S.hold(ctx)
