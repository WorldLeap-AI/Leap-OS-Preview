"""'Place the A on the B, put the C on the D, place the E on the F, and push the G into the H.' (organize_table): a tidy-up list read
from the instruction. Every 'place/put <thing> on <target>' clause is a pick-and-place onto a target seen on the table; the
'push <thing> into <target>' clause is a push with the open fingers (no grasp) until the thing covers the target's outline. Nothing
here knows the scene: the things, the targets, their sizes and places come from the head image, wrist looks and the robot model.

1. Look: both hands out of the head camera's view; SAM 3 on all the instruction's nouns at once, one mask per noun
   (_organize_table_see.py); the coarse shape of everything (monocular depth) for arm clearance.
2. Who does what: a place job goes to the arm on its target's side. The tallest thing (a standing figure, much taller than the
   others) is moved last, after the push: it is the easiest to knock over and the hardest to put down, and where it stands on its
   target it would be in the way of the pushed thing. The other place jobs run on both arms at once (ctx.parallel); the middle of
   the table is a station one arm holds at a time.
3. A place job: measure the thing with wrist looks (inspect); the target: a flat one (mat, plate) by its outline in the head image, a
   raised one (furniture) by its top surface (monocular 3D heights of its pixels); a spot on it; a grasp from which the place pose
   is reachable (plan_pick reach); carry, lower until the thing meets the target (lower_until_contact), open, back off along the
   fingers. A low elongated thing is turned on the way so that it lies square to the table's edges (tidy; the official human
   demonstration puts the mouse down pointing forward).
4. The push: the thing must come to cover the target's outline; it is pushed only as far as needed in each direction, by the fork
   of the open fingertips on its flat side, then looked at again and pushed once more if it is still short.
5. Both hands open and back where they started.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .. import calib, grasp as G, objects as O, skills as S
from ..cameras import robot_mask
from ..ground import script
from ..hull import View
from ..motion import safe_joint_move
from . import _organize_table_move as MV
from . import _organize_table_see as SEE

TZ = calib.TABLE_Z
VERB = r"(?:place|put|set|move)"
CLAUSE = VERB + r" the [a-z ]+? on(?:to)? (?:top of )?the [a-z ]+?"
MID = 0.13  # |x| below this is the middle of the table: one arm there at a time
TALL = 0.085  # a thing at least this tall (coarse look) and clearly the tallest is a standing figure: moved last (held-out s101: the
# monocular heights of the figures 0.09-0.15, of the next tallest thing 0.05-0.07)
STEPS = 1000  # what the script plans to be done within (both hands home)
JOB_MIN = 190  # a place job takes about this many control steps: a new one starts only if it can end with time to go home
HOME = 60
WRIST_OVER = 0.085  # a wrist-look height of a raised target more than this above its monocular height is not believed
DRIFT_DEG = 22.0  # the steepest line (from straight ahead) a forward push drifts sideways on


class Job:
    def __init__(self, i, thing, target):
        self.i, self.thing, self.target = i, thing, target
        self.found = self.tfound = None
        self.arm, self.tall, self.done, self.why, self.tried = None, False, False, None, False
        self.h0 = None


def _found(c):
    s, m, p, xy = c
    return S.Found(float(s), m, p, np.asarray(xy, dtype=np.float64))


def look(ctx, things, solid=False):
    """One head image, SAM 3 on every noun. things: [(key, phrase)] -> {key: [candidates]}. solid: the coarse look (skills.scene) was
    taken just before from the same image: the things to pick up (keys 'o..') must stand up from the table in its depth map."""
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    depth = ctx.mem.get("depth_head") if solid else None
    out, info = yield from ctx.call(SEE.look_job, ctx.head, rgb, rm, things, 30, 90000, depth, tuple(k for k, _ in things if k.startswith("o")))
    ctx.note("look", info)
    if ctx.shell.hook:  # development records (the image and the chosen masks); never changes behaviour
        ctx.shell.hook("see", ctx, {"rgb": rgb, "found": [_found(v[0]) for v in out.values() if v], "prompts": [p for _, p in things]})
    return out


def _target(ctx, job, seen):
    """job.tfound / job.arm from a look (all phrases), unless the target is already known: targets stay where they are and the head
    camera does not move, so the first mask found for one is kept (V2R chose again at every look and changed its mind in about one
    official episode in ten). The candidate taken is the first free one (_organize_table_see.free_target)."""
    if job.tfound is not None:
        return
    t = seen.get(f"t{job.i}")
    if not t:
        return
    key = f"t{job.i}"
    taken = [SEE._fill(v[0][1]) for k, v in seen.items() if v and k != key]
    ignore = robot_mask(ctx.head, ctx.arms, ctx.q)
    for m in taken:
        ignore = ignore | m
    depth = ctx.mem.get("depth_head")

    def height_of(m):
        e = O.from_depth(ctx.head, m, depth) if depth is not None else None
        return float(e.height) if e is not None and e.ok else None

    feet = [SEE._where(ctx.head, v[0][1])[:2] for k_, v in seen.items() if v and k_.startswith("o")]
    k, notes = SEE.free_target(ctx.head, depth, t, taken, ignore, height_of, 0.25, feet)
    ctx.note("target", job.target, "taken" if k is not None else "none free", notes)
    if k is None:
        return
    job.tfound = _found(t[k])
    job.arm = 0 if float(np.nanmedian(ctx.head.mask_points_on_plane(job.tfound.mask, TZ)[:, 0])) < 0 else 1


def _mid_job(job, spot=None):
    xs = [float(job.found.xy[0])] + ([float(spot[0])] if spot is not None else [])
    return any(abs(x) < MID for x in xs)


def _enter_mid(ctx, a, max_steps=400):
    for _ in range(max_steps):
        if ctx.ws.claim(a, "mid"):
            return True
        yield
    return False


def place_job(ctx, job):
    """Pick job.thing and put it on job.target with arm job.arm (inside ctx.parallel: only that arm moves), then the arm back to the
    observation pose and the middle free again. -> success bool."""
    a = job.arm
    if _mid_job(job):
        yield from _enter_mid(ctx, a)
    ok = yield from _place(ctx, job)
    yield from S.retreat(ctx, a)
    ctx.ws.release(a, "mid")
    return ok


def _place(ctx, job):
    a = job.arm
    prompts = [p for p, _ in SEE.prompts_for(job.thing)][:3]
    # the target first (no motion): flat by its outline in the head image; raised (furniture) by its top surface
    tm = job.tfound.mask
    _, h_t = S.coarse_of(ctx, tm)
    raised = h_t is not None and h_t > 0.05
    obj_est = yield from S.inspect(ctx, job.found, prompts, looks=("low", "top"), arm=a, only_arm=True, v=0.16)
    h0 = job.h0 or 0.0
    if obj_est is not None and obj_est.ok and obj_est.height < max(0.008, 0.25 * h0):
        # a wrist mask that was not the thing carved the hull away (held-out: a figure measured 2.5 mm tall): the head cone at the
        # monocular height instead. (Only a hull far below the coarse height: V2R drew the line at half of it, and a 3.7 cm domed
        # mouse, whose hull comes out 1.8-2.3 cm tall under a monocular 3.6-6 cm, lost its good wrist estimate - centre within 2 mm -
        # for the head cone, whose grasps then closed 5-6 cm off: 4 of 4 missed mice in two held-out batches.)
        ctx.note("inspect: implausibly flat", round(obj_est.height, 4), "coarse", round(h0, 3))
        obj_est, _ = S.coarse_of(ctx, job.found.mask, margin=0.02)
    if obj_est is None or not obj_est.ok:
        job.why = "no estimate"
        return False
    turn = MV.forward_turn(obj_est)  # a low elongated thing is laid pointing forward (None: not such a thing)
    dyaw = 0.0 if turn is None else turn
    across = None if turn is None else float(obj_est.yaw)
    tall = job.tall or obj_est.height > 0.13  # the standing figure (the tallest thing), not an 8 cm clock that measures 8.6
    ref = MV.base_ref(obj_est) if tall else np.array(obj_est.centre, dtype=np.float64)
    rel = MV.footprint_rel(obj_est, ref, dyaw)
    half = float(np.abs(rel).max()) if len(rel) else 0.5 * float(max(obj_est.size))
    if raised:
        # its height from a low wrist look (the monocular height of a 23 cm cabinet ran 5-6 cm low), its top surface from the head image
        tprompts = [p for p, _ in SEE.prompts_for(job.target)]
        tprompts = [p for p in tprompts if p in SEE.PART_OF] + [p for p in tprompts if p not in SEE.PART_OF]
        h_low, seen_low = yield from look_whole(ctx, job.tfound, tprompts[:3], a)
        if h_low is not None and h_t is not None and h_low < h_t:  # less than the monocular height: not the whole thing (never seen right)
            ctx.note("place: wrist height below the monocular one", round(h_low, 3), round(h_t, 3))
            h_low = None
        if h_low is not None and h_t is not None and h_low > h_t + WRIST_OVER:
            # far above the monocular height: the wrist mask took in something behind the thing. Held-out, 104 looks at a 23 cm
            # cabinet: 93 read 0.215-0.245 (4-8 cm above the monocular one), 7 read 0.265-0.295; the thing was then let go
            # 3-6 cm above the top, at a spot off its front edge, and fell (4 of those 7). Without the wrist height it is let
            # down slowly from higher up until it touches.
            ctx.note("place: wrist height far above the monocular one", round(h_low, 3), round(h_t, 3))
            h_low = None
        top_xy, top_h = yield from ctx.call(MV.top_face, ctx.head, tm, ctx.mem.get("depth_head"), h_low, 0.05, None, pool="cpu")
        spots, sinfo = MV.spots_on_top(top_xy, min(half, 0.6 * float(max(obj_est.size))), near=calib.ARM_BASE_POS[a][:2])
        sinfo["h_low"] = None if h_low is None else round(h_low, 3)
        sinfo["seen_low"] = seen_low
        if not spots or top_h is None:
            job.why = "no top surface"
            ctx.note("place: target top not found", sinfo)
            return False
        spot = spots[0]
        surf = TZ + top_h
        if h_low is not None and seen_low:
            # let down slowly from 1.5 cm above the measured top, at most 3.5 cm below it (a tray inside is a few cm deep; V1R went
            # 7 cm down and once pushed a clock over in its tray when the contact was not felt)
            carry, release, floor = surf + 0.045, surf + 0.015, surf - 0.035
        elif h_low is not None:  # the top ran out of the wrist image: at least this tall
            carry, release, floor = surf + 0.06, surf + 0.035, surf - 0.045
        else:  # only the monocular height (it runs low): carried higher, let down slowly from higher up until it touches
            carry, release, floor = surf + 0.10, surf + 0.06, surf - 0.05
        sinfo["top_h"] = round(top_h, 3)
    else:
        _, tinfo = SEE.flat_outline(ctx.head, tm, z=TZ + 0.002)
        if not tinfo:
            job.why = "no target outline"
            return False
        spot = np.asarray(tinfo["centre"], dtype=np.float64)
        spots = [spot]
        sinfo = {"lo": np.round(tinfo["lo"], 3).tolist(), "hi": np.round(tinfo["hi"], 3).tolist()}
        if tall:  # a standing figure: not into what stands around its target (furniture, the pushed thing)
            obst, _ = S.obstacles_except(ctx, job.found.mask)
            if len(obst):
                near = obst[(np.hypot(obst[:, 0] - spot[0], obst[:, 1] - spot[1]) < 0.25) & (obst[:, 2] > TZ + 0.01) & (obst[:, 2] < TZ + obj_est.height)]
                spot, cinfo = MV.clear_spot(rel, spot, near[:, :2] if len(near) else None)
                spots = [spot]
                sinfo.update(cinfo)
        # the thing's bottom over the target: flat targets are a few mm thick at most
        carry = TZ + (0.045 if tall else 0.07)
        release, floor = TZ + 0.012, TZ - 0.004
    ctx.note("place plan", {"thing": job.thing, "target": job.target, "raised": raised, "spot": np.round(spot, 3).tolist(),
                            "dyaw_deg": round(math.degrees(dyaw), 1), "ref": np.round(ref, 3).tolist(), **sinfo})
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": np.array(obj_est.centre)})
    if _mid_job(job, spot):
        yield from _enter_mid(ctx, a)
    obst, other = S.obstacles_except(ctx, job.found.mask)
    obst = obst[obst[:, 2] > TZ + 0.012] if len(obst) else obst  # things standing up (the hand may pass low over a mat)
    obst = obst if len(obst) else None
    shoulder = np.asarray(calib.ARM_BASE_POS[a][:2], dtype=np.float64)

    def tall_grasps(e):
        """A standing figure: level from the robot's side under a wider part (the official human demonstration), then the others."""
        return MV.overhang_grasps(e, shoulder) + MV.low_grasps(e, 0.5, 0.10)

    low = float(obj_est.height) < 0.055 if obj_est.height_seen >= 0.5 else min(float(obj_est.height), job.h0 or 1.0) < 0.055
    if tall:
        cands = yield from ctx.call(tall_grasps, obj_est, pool="cpu")
    elif obj_est.height_seen < 0.5 or low:
        # a low thing (a mouse), or one whose height is a guess: the fingertips low, where it is widest (held-out: a 3.7 cm mouse
        # measured 4.8 cm was grasped above its top)
        cands = yield from ctx.call(MV.low_grasps, obj_est, 0.35, 0.0, 0.012, across, pool="cpu")
    else:
        cands = yield from ctx.call(G.candidates, obj_est, 12, pool="cpu")
    # room on both sides of the fingers: the perceived width is good to a few mm (held-out: an 8 cm alarm clock taken across its width
    # with 4 mm to spare slipped or was missed every time)
    roomy = [g for g in cands if g.half - 0.5 * g.cw >= 0.006]
    cands = roomy or cands
    passes = [cands]
    if not tall:  # and across the narrower side when there is one (V1R: 3 of 3 alarm clocks taken across 7.5 cm slipped)
        for g in cands:
            g.cost += 3.0 * max(0.0, g.cw - 0.055)
        wide_room = [g for g in cands if g.half - 0.5 * g.cw >= 0.009]  # tried first: only grasps with 9 mm to spare each side
        if wide_room and len(wide_room) < len(cands):
            passes = [wide_room, cands]
    # the way across: around what stands in the carried thing's way (V2R: a figure carried in a straight line caught the cabinet's
    # front corner and was put down in front of it)
    rel0 = MV.footprint_rel(obj_est, ref, 0.0)
    allo, _ = S.obstacles_except(ctx, job.found.mask)
    lo_z = carry - 0.005
    body = allo[(allo[:, 2] > lo_z) & (allo[:, 2] < lo_z + obj_est.height + 0.01)] if len(allo) else allo
    # a thing whose heading does not matter (not one squared to the table) may be turned on the way when no grasp reaches the place
    # otherwise: a hand leaning sideways at the pick leans forward after a quarter turn (the tray of a cabinet is out of reach of a
    # hand pointing down; the robot model says a forward lean of 45-60 deg reaches it)
    q8 = 0.5 * math.pi
    if dyaw != 0.0 or not (raised or tall):
        dyaws = [dyaw]
    elif raised:
        dyaws = [0.0, q8, -q8, 2 * q8, 0.5 * q8, -0.5 * q8]
    else:
        dyaws = [0.0, 0.5 * q8, -0.5 * q8, q8, -q8]
    def search(turns):
        """The best grasp from which the place is reached: the preferred spot first (nearer ones if none reaches it); at a spot, the
        best over the given turns."""
        best = None
        for cset in passes:
            for sp in spots:
                via, vinfo = yield from ctx.call(MV.choose_via, rel0, ref, sp, body[:, :2] if len(body) else None, pool="cpu")
                for dy in turns:
                    plan = yield from ctx.call(G.plan_pick, ctx.arms, cset, ctx.q.clone(), (a,), (), lift=0.05, cam=ctx.head, other_mask=other, obstacles=obst,
                                               reach=MV.place_reach(obj_est, ref, sp, carry, release, dy, via=via), n_cands=16, pool="cpu")
                    if plan is not None:
                        val = plan.total + 0.02 * abs(dy) / q8  # a turn in the fingers is a small risk
                        if best is None or val < best[0]:
                            best = (val, sp, dy, plan, via, vinfo, cset)
                if best is not None:
                    return best
        return None

    chosen = yield from search(dyaws)
    if chosen is None and turn is not None and abs(dyaw) > 1e-3:
        # no grasp reaches the place with the turn: put it down as it lies rather than not at all
        ctx.note("place: no grasp reaches the place with the turn", round(math.degrees(dyaw), 1))
        chosen = yield from search([0.0])
    if chosen is None:
        job.why = "no reachable grasp"
        ctx.note("place: no grasp reaches the place", [round(math.degrees(d), 0) for d in dyaws], [np.round(sp, 3).tolist() for sp in spots])
        return False
    _, spot, dyaw, plan, via, vinfo, cands = chosen
    reach = MV.place_reach(obj_est, ref, spot, carry, release, dyaw, via=via)
    ctx.note("place: grasp", {"dyaw_deg": round(math.degrees(dyaw), 1), "spot": np.round(spot, 3).tolist(), "overhang": plan.g.info.get("overhang"),
                              "gap": plan.g.info.get("gap"), "n_overhang": sum(1 for g in cands if "overhang" in g.info), **vinfo, **plan.info})
    plan.g.cost -= 10.0  # skills.pick plans again among its 8 best candidates: the chosen one first
    held = yield from S.pick(ctx, obj_est, arm=a, only_arm=True, lift=0.05, retries=1, cands=cands, other_mask=other, obstacles=obst,
                             reach=reach, relook=prompts, relook_on=("slipped",), v_move=0.16, regrasp=tall_grasps if tall else None)
    if held is None:
        job.why = "grasp"
        return False
    # heavy things slip in the fingers the longer they hang there (the grip force builds up again every control step): carried briskly
    v_carry = 0.018 if tall else 0.013
    ok = yield from MV.carry(ctx, held, spot, carry, release, ref_xy=ref, dyaw=dyaw, touch_floor=floor, via=via, v=v_carry, v_down=0.009, lim=0.07)
    if held.lost:
        job.why = "slipped"
        return False
    ctx.note("place: down", {"ik": ok, "touch": held.touch})
    yield from MV.release_back(ctx, a)
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": np.asarray(spot, dtype=np.float64)})
    return True


def look_whole(ctx, found, prompts, arm, v=0.16):
    """A low wrist look at a big thing (furniture) by `arm`, from far enough to have all of it in the image; the largest mask for its
    words there and the head mask make a visual hull. -> its height above the table (only if a view bounded the top) or None."""
    head = ctx.head
    coarse, h_mono = S.coarse_of(ctx, found.mask)
    if not coarse.ok:
        return None, False
    obst, _ = S.obstacles_except(ctx, found.mask)
    obst = obst if len(obst) else None
    P = head.mask_points_on_plane(found.mask, TZ + (0.5 * h_mono if h_mono else 0.03))
    c = np.nanmedian(P, 0)
    h_plan = min(0.24, 1.3 * h_mono + 0.02) if h_mono else 0.10
    target = np.array([c[0], c[1], TZ + min(0.11, 0.5 * h_plan)])
    d_low = max(0.26, 0.9 * h_plan + 0.14)
    plan = ctx.rig.plan_look(arm, target, ctx.q[arm], dists=(d_low + 0.06, d_low, d_low + 0.12), obstacles=obst)
    if plan is None:
        ctx.note("look_whole: no pose")
        return None, False
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], 1.0, via=ctx.shell.q_wide[arm], v=v, tol=0.015, cap=45, what="look_whole",
                                             obstacles=obst)}, "look_whole")
    yield from ctx.steps(2)
    rgb = ctx.rgb(S.WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    view, info = yield from ctx.call(SEE.whole_view_job, cam, rgb, list(prompts), coarse.points, S.wrist_self_mask(ctx, arm), target)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": view, "kind": "whole", "arm": arm})
    if view is None:
        ctx.note("look_whole: no mask", info)
        return None, False
    est = yield from ctx.call(O.from_views, [View(head, found.mask, None, dilate=1, name="head"), view], 0.005, 0.30, TZ, h_plan, pool="cpu")
    ok = est is not None and est.ok
    ctx.note("look_whole", {**info, "height": None if est is None else round(float(est.height), 4), "seen": None if est is None else est.height_seen,
                            "h_mono": None if h_mono is None else round(h_mono, 3), "dist": round(float(plan["dist"]), 3)})
    if not ok:
        return None, False
    # seen: a view bounded the top. Otherwise the top ran out of the wrist image and the hull stops at the planned height: the thing
    # is at least about that tall (the caller keeps more clearance)
    return float(est.height), bool(est.height_seen > 0.5)


def worker(ctx, a, jobs):
    """Arm a's place jobs, one after the other, while there is time for one more."""
    for job in jobs:
        if ctx.t > STEPS - HOME - JOB_MIN:
            job.why = "no time"
            break
        try:
            job.done = yield from place_job(ctx, job)
        except Exception as e:  # a failed job must not stop the others
            job.why = f"error {e!r}"
            ctx.note("job error", job.thing, repr(e))
            ctx.ws.release(a, "mid")
            yield from S.retreat(ctx, a)
        ctx.note("job", job.thing, "done" if job.done else job.why)


# ---------------------------------------------------------------------------------------------------------------- the push


def _measure_pushed(ctx, mask, prompts):
    """The pushed thing's rectangle from the head image: an upright body of its monocular height."""
    _, h = S.coarse_of(ctx, mask)
    h = 0.02 if h is None else min(max(h, 0.008), 0.06)
    _, rect = MV.body_footprint(ctx.head, mask, h)
    if rect is not None:
        rect["h"] = h
    return rect


def push_job(ctx, pushed, into, kfound, tfound, keepouts, tries=3, defer_blocked=False):
    """Push the thing (kfound) until it covers the target's outline (tfound). -> 'covered' | 'blocked' (a sideways push is needed and
    something stands in its way; only with defer_blocked, before anything was pushed) | 'failed'."""
    r_t, _ = SEE.flat_outline(ctx.head, tfound.mask, z=TZ + 0.001)
    if r_t is None:
        ctx.note("push: no target outline")
        return "failed"
    T = r_t.points()[::7]
    mask = kfound.mask
    kprompts = [p for p, _ in SEE.prompts_for(pushed)][:2]
    last = None
    for k in range(tries):
        rect = _measure_pushed(ctx, mask, kprompts)
        if rect is None:
            ctx.note("push: thing not measured")
            return "failed"
        goal, info = MV.cover_target(rect, T, keepouts)
        du, dv = info["du"], info["dv"]
        ctx.note("push: goal", {"try": k, "c": np.round(rect["c"], 3).tolist(), "hu": round(rect["hu"], 3), "hv": round(rect["hv"], 3), "h": round(rect["h"], 3),
                                "goal": np.round(goal, 3).tolist(), **info})
        if abs(dv) < 0.012 and abs(du) < 0.012:
            return "covered"
        if dv < -0.012:  # past the target away from the robot: pulling back is not a push from this side; leave it
            ctx.note("push: overshot", dv)
            if abs(du) < 0.012:
                return "failed"
        obst, _ = S.obstacles_except(ctx, mask)
        # what stands up beside the path (a pushed thing's own low parts - a mat under a keyboard - may show as separate things)
        obst = obst[obst[:, 2] > TZ + 0.035] if len(obst) else None
        st = None
        if abs(du) > 0.012:  # sideways first, while the thing is still near the robot: a hand pointing down reaches only y < ~0 there
            d = rect["u"] * (1.0 if du > 0 else -1.0)
            st, pinfo = yield from ctx.call(MV.plan_push, ctx.arms, ctx.q.clone(), rect, d, abs(du), (0, 1) if du > 0 else (1, 0), obst, 0.0, pool="cpu")
            ctx.note("push: stroke sideways", pinfo)
            if st is None:  # something stands beside that side: from the near corner instead (the hand comes from the robot's corner)
                st, pinfo = yield from ctx.call(MV.plan_corner_push, ctx.arms, ctx.q.clone(), rect, du, dv, (0, 1) if du > 0 else (1, 0), obst, pool="cpu")
                ctx.note("push: stroke corner", pinfo)
            if st is None and k == 0 and defer_blocked:
                return "blocked"
        if st is None and dv > 0.012:
            # forward, drifting sideways as far as the fork may (friction cone). V2R kept the drift to 10 deg (2-3 cm over the way to
            # the target): whenever the sideways stroke could not be planned - a thing left standing beside the pushed one - the
            # push ended 2-8 cm short sideways (held-out: every one of 7 pushed-but-not-in keyboards of 42). The fingertips grip
            # the edge well enough for a steeper line.
            st, pinfo = yield from ctx.call(MV.plan_push, ctx.arms, ctx.q.clone(), rect, rect["v"], dv, (1, 0), obst, du, 0.05, DRIFT_DEG, rect["u"], pool="cpu")
            ctx.note("push: stroke forward", pinfo)
        if st is None:
            return "failed"
        if last is not None and np.allclose(last, (round(du, 3), round(dv, 3)), atol=0.004):
            ctx.note("push: no progress")
            return "failed"
        last = (round(du, 3), round(dv, 3))
        yield from S.run_stroke(ctx, st)
        yield from S.observe_pose(ctx)
        found = yield from look(ctx, [("k", pushed)])
        if not found.get("k"):
            ctx.note("push: thing lost")
            return "failed"
        mask = found["k"][0][1]
    return "failed"


# ---------------------------------------------------------------------------------------------------------------- the script


@script(r"^(?P<places>" + CLAUSE + r"(?:, " + CLAUSE + r")*),? and push the (?P<pushed>[a-z ]+?) into the (?P<into>[a-z ]+?)\W*$")
def organize(ctx, places, pushed, into):
    pairs = re.findall(VERB + r" the ([a-z ]+?) on(?:to)? (?:top of )?the ([a-z ]+?)(?:,|$)", places, re.I)
    jobs = [Job(i, a.strip().lower(), b.strip().lower()) for i, (a, b) in enumerate(pairs)]
    pushed, into = pushed.strip().lower(), into.strip().lower()
    ctx.note("jobs", [(j.thing, j.target) for j in jobs], "push", pushed, into)
    yield from S.observe_pose(ctx)
    yield from S.scene(ctx)
    keys = [(f"o{j.i}", j.thing) for j in jobs] + [(f"t{j.i}", j.target) for j in jobs] + [("k", pushed), ("f", into)]
    seen = yield from look(ctx, keys, True)
    for j in jobs:
        o = seen.get(f"o{j.i}")
        if o:
            j.found = _found(o[0])
            _, j.h0 = S.coarse_of(ctx, j.found.mask)
        _target(ctx, j, seen)
        if j.found is None or j.tfound is None:
            j.why = "not seen" if j.found is None else "target not seen"
    seen_things = [j for j in jobs if j.found is not None]
    hs = sorted(((j.h0 or 0.0), k) for k, j in enumerate(seen_things))
    if hs and hs[-1][0] > TALL and (len(hs) < 2 or hs[-1][0] > 1.3 * hs[-2][0]):
        seen_things[hs[-1][1]].tall = True
    live = [j for j in jobs if j.found is not None and (j.tfound is not None or j.tall)]
    ctx.note("assign", [(j.thing, j.arm, None if j.h0 is None else round(j.h0, 3), j.tall, j.why) for j in jobs])
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "start"})
    # both arms at once: everything but the tallest thing
    first = {0: [j for j in live if j.arm == 0 and not j.tall], 1: [j for j in live if j.arm == 1 and not j.tall]}
    yield from ctx.parallel(worker(ctx, 0, first[0]), worker(ctx, 1, first[1]))
    def tall_jobs():
        """The tallest thing (not tried yet), after a fresh look at where it and its target are now."""
        for j in [j for j in live if j.tall and not j.tried]:
            j.tried = True
            if ctx.t > STEPS - HOME - JOB_MIN:
                j.why = "no time"
                break
            yield from S.observe_pose(ctx)
            yield from S.scene(ctx)  # fresh coarse shapes: things have moved
            now = yield from look(ctx, keys, True)  # where it is now (the hands worked near it); every phrase, so that no mask serves two
            if now.get(f"o{j.i}"):
                j.found = _found(now[f"o{j.i}"][0])
            _target(ctx, j, now)  # only if it was not seen before (it may have been hidden behind a thing that has been moved)
            if j.tfound is None:
                j.why = "target not seen"
                ctx.note("job", j.thing, j.why)
                continue
            j.why = None
            try:
                j.done = yield from place_job(ctx, j)
            except Exception as e:
                j.why = f"error {e!r}"
                ctx.note("job error", j.thing, repr(e))
            ctx.note("job", j.thing, "done" if j.done else j.why)

    def push_now(defer):
        yield from S.observe_pose(ctx)
        yield from S.scene(ctx)
        now = yield from look(ctx, [("k", pushed)])
        k0 = _found(now["k"][0]) if now.get("k") else _found(kc[0])
        keep = []
        for j in jobs:  # flat targets of the place jobs are not to be pushed onto
            if j.tfound is not None:
                r, _ = SEE.flat_outline(ctx.head, j.tfound.mask, z=TZ + 0.002)
                if r is not None and r.area < 0.08:
                    keep.append(r.points()[::5])
        try:
            st = yield from push_job(ctx, pushed, into, k0, _found(fc[0]), keep, defer_blocked=defer)
        except Exception as e:
            ctx.note("push error", repr(e))
            st = "failed"
        return st

    # the push (one arm at a time). Sideways first, while the thing is near the robot; if something stands in the way of that and
    # the tallest thing is still to be moved, that first (it is the usual blocker), then the push
    push_state = "not done"
    kc, fc = seen.get("k"), seen.get("f")
    if kc and fc and ctx.t < STEPS - HOME - 80:
        pending_tall = any(j.tall and not j.tried for j in live)
        push_state = yield from push_now(pending_tall)
        if push_state == "blocked":
            ctx.note("push: sideways path blocked; the tallest thing first")
            yield from tall_jobs()
            push_state = yield from push_now(False)
        yield from S.observe_pose(ctx)
    ctx.result["push"] = push_state
    # the tallest thing last
    yield from tall_jobs()
    # things not seen at the start (hidden behind a taller one) or dropped on the way: one more look, if a job still fits
    again = [j for j in jobs if not j.done and j.why in ("not seen", "target not seen", "slipped", "grasp", "no reachable grasp", "no top surface")]
    if again and ctx.t < STEPS - HOME - JOB_MIN:
        yield from S.observe_pose(ctx)
        yield from S.scene(ctx)
        now = yield from look(ctx, keys, True)
        for j in again:
            if ctx.t > STEPS - HOME - JOB_MIN:
                break
            o = now.get(f"o{j.i}")
            _target(ctx, j, now)
            if not o or j.tfound is None:
                continue
            j.found = _found(o[0])
            j.why = None
            try:
                j.done = yield from place_job(ctx, j)
            except Exception as e:
                j.why = f"error {e!r}"
                ctx.note("job error", j.thing, repr(e))
            ctx.note("job (again)", j.thing, "done" if j.done else j.why)
    # before ending, the pushed thing once more: a later job may have moved it, and what stood in a push's way may be gone
    if kc and fc and ctx.t < STEPS - HOME - 100:
        push_state = yield from push_now(False)
        ctx.result["push"] = push_state
        yield from S.observe_pose(ctx)
    ctx.result["placed"] = [j.thing for j in jobs if j.done]
    ctx.result["failed"] = {j.thing: j.why for j in jobs if not j.done}
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "end"})
    yield from S.go_home(ctx)
    yield from S.hold(ctx)
