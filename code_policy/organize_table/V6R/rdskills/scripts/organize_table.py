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
5. The end (skills.work_until_done, shared): the head camera judges the result (judge); a thing that is not on its target and can
   be picked up again is put there again, the pushed thing that does not cover its target is pushed again; then the head camera
   judges again. Once everything looks right both hands open and go back where they started. There is no step budget: the work
   goes on for as long as the policy is asked for actions.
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
from . import _organize_table_rl as RL
from . import _organize_table_see as SEE

TZ = calib.TABLE_Z
VERB = r"(?:place|put|set|move)"
CLAUSE = VERB + r" the [a-z ]+? on(?:to)? (?:top of )?the [a-z ]+?"
MID = 0.13  # |x| below this is the middle of the table: one arm there at a time
TALL = 0.085  # a thing at least this tall (coarse look) and clearly the tallest is a standing figure: moved last (held-out s101: the
# monocular heights of the figures 0.09-0.15, of the next tallest thing 0.05-0.07)
ARM_ROOM = 0.012  # the room (m) the arm's body must keep from what stands on the table over a low carry (_organize_table_move.path_room)
WIDE_READ = 0.5  # a level low grasp that closed this wide (gripper reading) holds a figure by its widest part: let go, another grasp
TOP_IN = 0.015  # [src:rl] a raised top (the cabinet): the first place tried is this much further in from the side facing the arm
#                 (_organize_table_move.spots_on_top). Chosen by outcome: organize_table_rl round 2 let 250 clocks go at random
#                 places on the cabinet's top and judged each by whether it stood there afterwards; 1-2.5 cm further in than V3R's
#                 place was a plateau (80 -> 85-86 % standing), 1.5 cm its middle. On a real robot check first where on the
#                 cabinet's top a clock stands (the tray's rim).
# the end's own check (judge): what counts as "on the target" in the head image
JUDGE_TOP = 0.5  # [src:measured] a thing is on a raised target when its monocular height (its top above the table, from the head
#                  image's depth) is at least this share of the target's own monocular height: a thing on the cabinet's top rises to
#                  about the cabinet's height, one beside it on the table does not (development runs: clocks on the table 0.18-0.40,
#                  on the cabinet's top 0.59-1.29; the middle of the gap)
JUDGE_UP = 0.6  # [src:measured] a standing figure judged again is still standing when its monocular height is at least this share of
#                 the height it was measured at standing at the start (lying on its side it is about half as tall or less)
JUDGE_BARE_MAX = 1.6  # [src:measured] ... and a mask there larger than this share of the stand's outline at the start is something
#                       else (development runs: stands left bare 0.82-1.41, wrong masks 2.1-3.3)
JUDGE_BARE = 0.8  # [src:measured] the figure is not on its stand when the stand shows this share of its outline area at the start or
#                   more, where it was (a figure standing on the 5 cm stand hides most of it under its base); judged so only then
SAME_PLACE = 0.015  # [src:hand-set] a thing whose last attempt found no plan (no reachable grasp, no top surface) is not tried again
#                     while it stands within this of where it stood then: the same plan search would give the same answer
JUDGE_COVER = 0.03  # [src:measured] the pushed thing covers its target when its measured rectangle covers the target's head-image
#                    outline to within this: both are measured from the head image, the frame's filled outline runs wider than the frame
#                    and the keyboard's rectangle a little (development runs: keyboards that were in their frames measured up to 2.4 cm
#                    past the outline's edge). A short push is caught before the end anyway: push_now runs once more first.
WRIST_OVER = 0.085  # a wrist-look height of a raised target more than this above its monocular height is not believed
DRIFT_DEG = 22.0  # the steepest line (from straight ahead) a forward push drifts sideways on
PROBE_TOP = True  # [src:hand-set] a raised target's top height by touch before the place is planned (_organize_table_move.probe_top)
YAW_TOL = 10.0  # [src:hand-set] the pushed thing is turned square to its target first when their long sides differ by more than this (deg)
PUSH2 = True  # [src:demo] the forward push with both hands at once, one either side of the middle (the official human demonstration)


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


def place_job(ctx, job, to_spot=None):
    """Pick job.thing and put it on job.target with arm job.arm (inside ctx.parallel: only that arm moves), then the arm back to the
    observation pose and the middle free again. to_spot: on the table there instead (uncover). -> success bool."""
    a = job.arm
    if _mid_job(job):
        yield from _enter_mid(ctx, a)
    ok = yield from _place(ctx, job, to_spot)
    yield from S.retreat(ctx, a)
    ctx.ws.release(a, "mid")
    return ok


def _place(ctx, job, to_spot=None):
    a = job.arm
    prompts = [p for p, _ in SEE.prompts_for(job.thing)][:3]
    # the target first (no motion): flat by its outline in the head image; raised (furniture) by its top surface
    tm = None if to_spot is not None else job.tfound.mask
    h_t = None if tm is None else S.coarse_of(ctx, tm)[1]
    raised = h_t is not None and h_t > 0.05
    job.raised, job.h_t = raised, h_t  # for the end's check (judge): measured here, before anything stands on the target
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
    # how the job is done (_organize_table_rl.py; all at their defaults: the script as it was)
    kind = "tall" if tall else ("raised" if raised else "flat")
    feats = {"height": round(float(obj_est.height), 4), "size": [round(float(v), 4) for v in obj_est.size], "yaw_deg": round(math.degrees(float(obj_est.yaw)), 1),
             "seen": float(obj_est.height_seen), "views": len(obj_est.views), "h0": None if job.h0 is None else round(float(job.h0), 3)}
    act, ainfo = RL.decide(kind, feats)
    ctx.note("rl", {"thing": job.thing, "kind": kind, "arm": a, "act": act, "feats": feats, **ainfo})
    # the point of the thing that is put on the target's middle: a standing figure's foot, or (refc) the middle of its outline
    ref = MV.base_ref(obj_est) if (tall and not act.get("refc")) else np.array(obj_est.centre, dtype=np.float64)
    rel = MV.footprint_rel(obj_est, ref, dyaw)
    half = float(np.abs(rel).max()) if len(rel) else 0.5 * float(max(obj_est.size))
    if raised:
        # its height from a low wrist look (the monocular height of a 23 cm cabinet ran 5-6 cm low), its top surface from the head image
        tprompts = [p for p, _ in SEE.prompts_for(job.target)]
        tprompts = [p for p in tprompts if p in SEE.PART_OF] + [p for p in tprompts if p not in SEE.PART_OF]
        h_low, seen_low = yield from look_whole(ctx, job.tfound, tprompts[:3], a)
        capped = False
        if h_low is not None and h_t is not None and h_low < h_t:  # less than the monocular height: not the whole thing (never seen right)
            ctx.note("place: wrist height below the monocular one", round(h_low, 3), round(h_t, 3))
            h_low = None
        if h_low is not None and h_t is not None and h_low > h_t + WRIST_OVER:
            # far above the monocular height: the wrist mask took in something behind the thing. Held-out, 104 looks at a 23 cm
            # cabinet: 93 read 0.215-0.245 (4-8 cm above the monocular one), 7 read 0.265-0.295; the thing was then let go
            # 3-6 cm above the top, at a spot off its front edge, and fell (4 of those 7). Without the wrist height it is let
            # down slowly from higher up until it touches.
            ctx.note("place: wrist height far above the monocular one", round(h_low, 3), round(h_t, 3))
            h_low, capped = h_t + WRIST_OVER, True  # the highest believed height; the true top is between it and the monocular one
        if PROBE_TOP and h_t is not None:  # the top's height by touch (the hull errs upwards)
            h_hi = h_low if (h_low is not None and h_low > h_t) else h_t + WRIST_OVER
            h_p, pinfo = yield from MV.probe_top(ctx, a, tm, h_hi, h_t)
            ctx.note("place: top probe", pinfo)
            if h_p is not None:
                h_low, seen_low, capped = h_p, True, False
        top_xy, top_h = yield from ctx.call(MV.top_face, ctx.head, tm, ctx.mem.get("depth_head"), h_low, 0.05, None, pool="cpu")
        if capped and top_xy is not None:
            lo_xy, _ = yield from ctx.call(MV.top_face, ctx.head, tm, ctx.mem.get("depth_head"), None, 0.05, None, pool="cpu")
            top_xy = MV.common_part(top_xy, lo_xy)
        spots, sinfo = MV.spots_on_top(top_xy, min(half, 0.6 * float(max(obj_est.size))), near=calib.ARM_BASE_POS[a][:2], extra_in=TOP_IN)
        sinfo["h_low"] = None if h_low is None else round(h_low, 3)
        sinfo["seen_low"] = seen_low
        if not spots or top_h is None:
            job.why = "no top surface"
            ctx.note("place: target top not found", sinfo)
            return False
        spot = spots[0]
        surf = TZ + top_h
        if capped:  # [src:hand-set] from 1.5 cm above the highest believed top, slowly down until it meets the top, at most to the monocular height
            carry, release, floor = surf + 0.045, surf + 0.015, TZ + h_t
        elif h_low is not None and seen_low:
            # let down slowly from 1.5 cm above the measured top, at most 3.5 cm below it (a tray inside is a few cm deep; V1R went
            # 7 cm down and once pushed a clock over in its tray when the contact was not felt)
            carry, release, floor = surf + 0.045, surf + 0.015, surf - 0.035
        elif h_low is not None:  # the top ran out of the wrist image: at least this tall
            carry, release, floor = surf + 0.06, surf + 0.035, surf - 0.045
        else:  # only the monocular height (it runs low): carried higher, let down slowly from higher up until it touches
            carry, release, floor = surf + 0.10, surf + 0.06, surf - 0.05
        sinfo["top_h"] = round(top_h, 3)
    elif to_spot is not None:  # uncover: a place on the table out of the head camera's line of sight to the target
        spot = np.asarray(to_spot, dtype=np.float64)
        spots = [spot]
        sinfo = {"to": np.round(spot, 3).tolist()}
        carry = TZ + 0.045
        release, floor = TZ + 0.012, TZ - 0.004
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
            if len(obst) and float(act.get("shift", 0.02)) > 0:
                near = obst[(np.hypot(obst[:, 0] - spot[0], obst[:, 1] - spot[1]) < 0.25) & (obst[:, 2] > TZ + 0.01) & (obst[:, 2] < TZ + obj_est.height)]
                spot, cinfo = MV.clear_spot(rel, spot, near[:, :2] if len(near) else None, max_shift=float(act.get("shift", 0.02)))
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
        return MV.along_long(MV.overhang_grasps(e, shoulder) + MV.low_grasps(e, 0.5, 0.10), e)

    if tall and not raised and act.get("walk") and to_spot is None:
        done = yield from walk_job(ctx, job, obj_est, ref, spot, act, obst, other)
        if done is not None:
            return done
        ctx.note("place: no level low grasp for a carry along the table, carried as before")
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
    if chosen is None and raised:  # [src:hand-set] a smaller margin over the raised top (the hull's height errs upwards)
        carry, release = surf + 0.025, surf + 0.010
        ctx.note("place: no grasp with the usual margin over the top: a smaller one", round(carry - surf, 3))
        chosen = yield from search(dyaws)
    if chosen is None:
        job.why = "no reachable grasp"
        ctx.note("place: no grasp reaches the place", [round(math.degrees(d), 0) for d in dyaws], [np.round(sp, 3).tolist() for sp in spots])
        return False
    _, spot, dyaw, plan, via, vinfo, cands = chosen
    reach = MV.place_reach(obj_est, ref, spot, carry, release, dyaw, via=via)
    ctx.note("place: grasp", {"dyaw_deg": round(math.degrees(dyaw), 1), "spot": np.round(spot, 3).tolist(), "overhang": plan.g.info.get("overhang"), "axis_off": plan.g.info.get("axis_off"),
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


def walk_job(ctx, job, est, ref, spot, act, obst, other):
    """Carry a standing figure to `spot` barely off the table (_organize_table_move.walk): a level low grasp with room for the arm
    over the whole way; a grasp that closed on its widest part is let go and another taken. -> True (put down at the place), False
    (job.why says why not) or None (no such grasp: nothing was done)."""
    a = job.arm
    lift = float(act.get("lift", 0.004))
    shoulder = np.asarray(calib.ARM_BASE_POS[a][:2], dtype=np.float64)
    lv = yield from ctx.call(MV.overhang_grasps, est, shoulder, min_overhang=-1.0, pool="cpu")
    lv = MV.along_long(lv, est)
    lows = sorted([g for g in lv if g.side and g.zt <= 0.5 * float(est.height)], key=lambda g: (round(g.zt / 0.02), g.cost))
    if not lows:
        return None
    rel0 = MV.footprint_rel(est, ref, 0.0)
    allo, _ = S.obstacles_except(ctx, job.found.mask)
    body = allo[allo[:, 2] > TZ + 0.004] if len(allo) else allo  # everything that stands up from the table is in a low carry's way
    arm_obst = allo[allo[:, 2] > TZ + 0.04] if len(allo) else allo
    if len(arm_obst):  # the figure's own coarse shape around its measured footprint (beyond its head-image mask) moves with the hand
        own = float(np.hypot(*(np.asarray(est.size, dtype=np.float64) * 0.5))) + 0.01  # [src:hand-set] its half diagonal + 1 cm
        arm_obst = arm_obst[np.hypot(arm_obst[:, 0] - est.centre[0], arm_obst[:, 1] - est.centre[1]) > own]
    via, vinfo = yield from ctx.call(MV.choose_via, rel0, ref, spot, body[:, :2] if len(body) else None, pool="cpu")
    tried = []
    for attempt in range(2):
        got = yield from ctx.call(MV.plan_walk, ctx.arms, lows, ctx.q.clone(), a, est, ref, spot, lift, via, ctx.head, other, obst, arm_obst, ARM_ROOM, tuple(tried), pool="cpu")
        if got is None:
            if attempt == 0:
                return None
            job.why = "grasp"
            return False
        plan, dyaw, pinfo = got
        reach = MV.place_reach(est, ref, spot, TZ + lift, TZ + lift, dyaw, lift=lift, via=via)
        ctx.note("place: grasp", {"walk": True, "dyaw_deg": round(math.degrees(dyaw), 1), "spot": np.round(spot, 3).tolist(), "overhang": plan.g.info.get("overhang"), "axis_off": plan.g.info.get("axis_off"),
                                  "gap": plan.g.info.get("gap"), **vinfo, **pinfo, **plan.info})
        held = yield from S.pick(ctx, est, arm=a, only_arm=True, lift=0.0006, retries=0, cands=[plan.g], other_mask=other, obstacles=obst, reach=reach, v_move=0.16)
        if held is None:
            job.why = "grasp"
            return False
        if float(held.reading) > WIDE_READ and attempt == 0:
            ctx.note("walk: closed on a wide part, another grasp", round(float(held.reading), 3))
            yield from MV.release_back(ctx, a)
            tried.append((plan.g.pos, plan.g.ang))
            continue
        ok = yield from MV.walk(ctx, held, spot, ref, lift, via=via, dyaw=dyaw, v=float(act.get("v", 0.008)), soft=float(act.get("soft", 0.0)))
        if held.lost:
            job.why = "slipped"
            return False
        ctx.note("place: down", {"walk": ok, "short": held.short})
        yield from MV.release_back(ctx, a)
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": np.asarray(spot, dtype=np.float64)})
        if not ok:  # held up before the place: it stands where the hand was; to be taken again from there
            job.why = "short"
            return False
        return True
    job.why = "grasp"
    return False


def uncover(ctx, job):
    """The target of the standing figure was not seen. The head camera looks over the table from the robot's side: a figure 19 cm
    tall hides the table for about 11 cm behind its foot, and a small flat stand right there is not in the image at all (7-14 % of the
    held-out layouts; the script then did not try). The figure is carried a hand's width out of that line of sight (along the table,
    walk_job), towards the robot if there is room, else sideways; the caller looks again. -> True if it was moved."""
    act, _ = RL.decide("tall", {"h0": None if job.h0 is None else round(float(job.h0), 3)})
    if not act.get("walk"):
        return False
    if job.arm is None:
        job.arm = 0 if float(job.found.xy[0]) < 0 else 1
    a = job.arm
    prompts = [p for p, _ in SEE.prompts_for(job.thing)][:3]
    est = yield from S.inspect(ctx, job.found, prompts, looks=("low", "top"), arm=a, only_arm=True, v=0.16)
    if est is None or not est.ok or est.height < 0.085:
        ctx.note("uncover: no estimate of a standing thing")
        return False
    ref = np.array(est.centre, dtype=np.float64)
    cam = np.asarray(ctx.head.pos, dtype=np.float64)[:2]
    d = ref - cam
    d = d / max(1e-9, float(np.linalg.norm(d)))
    s_ = np.array([-d[1], d[0]]) * (1.0 if a == 1 else -1.0)  # across the line of sight, towards this arm's own side first
    allo, other = S.obstacles_except(ctx, job.found.mask)
    rel = MV.footprint_rel(est, ref, 0.0)
    R_ = rel[:: max(1, len(rel) // 150)]
    near = allo[allo[:, 2] > TZ + 0.004][:, :2] if len(allo) else np.zeros((0, 2))
    obst = allo[allo[:, 2] > TZ + 0.012] if len(allo) else allo
    obst = obst if len(obst) else None
    free = []
    for name, spot in (("near", ref - 0.12 * d), ("side", ref + 0.13 * s_), ("other side", ref - 0.13 * s_)):
        if not (-0.30 <= spot[1] <= 0.20 and abs(spot[0]) <= 0.45):
            continue
        if len(near):
            room = float(np.linalg.norm((R_ + spot)[:, None, :] - near[None], axis=2).min())
            if room < 0.015:
                continue
        free.append((name, spot))
        ctx.note("uncover: to", name, np.round(spot, 3).tolist())
        done = yield from walk_job(ctx, job, est, ref, spot, act, obst, other)
        if done is None:
            continue
        job.why = None
        return True  # taken in hand: wherever it stands now, the look is taken again
    if not free:
        ctx.note("uncover: no place to carry it to")
        return False
    # no level low grasp for a carry along the table: picked up and carried the usual way (without this the job is not tried at all)
    name, spot = free[0]
    ctx.note("uncover: carried as usual to", name, np.round(spot, 3).tolist())
    yield from place_job(ctx, job, to_spot=spot)
    job.why = None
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
    if not h_mono:  # no monocular height: nothing to plan the look's distance from; the caller works from the head image
        return None, False
    h_plan = 1.3 * h_mono + 0.02  # [src:hand-set] margin on the measured monocular height (it runs low on furniture): the planned
    #                               look takes in at least this much; whether a view bounded the top is read from the views below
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
    turned = pulled = 0
    for k in range(tries + 2):
        rect = _measure_pushed(ctx, mask, kprompts)
        if rect is None:
            ctx.note("push: thing not measured")
            return "failed"
        goal, info = MV.cover_target(rect, T, keepouts)
        du, dv = info["du"], info["dv"]
        ctx.note("push: goal", {"try": k, "c": np.round(rect["c"], 3).tolist(), "hu": round(rect["hu"], 3), "hv": round(rect["hv"], 3), "h": round(rect["h"], 3),
                                "goal": np.round(goal, 3).tolist(), **info})
        err = MV.yaw_err(rect, T)
        if abs(err) > math.radians(YAW_TOL) and turned < 2:  # square to the target first (a turned keyboard leaves a corner uncovered)
            turned += 1
            ob_t, _ = S.obstacles_except(ctx, mask)
            ob_t = ob_t[ob_t[:, 2] > TZ + 0.035] if len(ob_t) else None  # [src:hand-set] the push's own cut for what stands up beside its path
            st_t, tinfo = yield from ctx.call(MV.plan_turn, ctx.arms, ctx.q.clone(), rect, -err, ob_t, pool="cpu")
            ctx.note("push: stroke turn", {"err_deg": round(math.degrees(err), 1), **tinfo})
            if st_t is not None:
                yield from S.run_stroke(ctx, st_t)
                yield from S.observe_pose(ctx)
                found = yield from look(ctx, [("k", pushed)])
                if not found.get("k"):
                    ctx.note("push: thing lost")
                    return "failed"
                mask = found["k"][0][1]
                continue
        if abs(dv) < 0.012 and abs(du) < 0.012:
            return "covered"
        if dv < -0.012:  # past the target away from the robot: pushed back from its far side
            ctx.note("push: overshot", dv)
            if pulled < 2:
                pulled += 1
                ob_b, _ = S.obstacles_except(ctx, mask)
                ob_b = ob_b[ob_b[:, 2] > TZ + 0.035] if len(ob_b) else None  # [src:hand-set] as above
                st_b, binfo = yield from ctx.call(MV.plan_push, ctx.arms, ctx.q.clone(), rect, -np.asarray(rect["v"], dtype=np.float64), abs(dv), (1, 0), ob_b, 0.0, pool="cpu")
                ctx.note("push: stroke back", binfo)
                if st_b is not None:
                    yield from S.run_stroke(ctx, st_b)
                    yield from S.observe_pose(ctx)
                    found = yield from look(ctx, [("k", pushed)])
                    if not found.get("k"):
                        ctx.note("push: thing lost")
                        return "failed"
                    mask = found["k"][0][1]
                    continue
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
        two = None
        if st is None and dv > 0.012 and abs(du) <= 0.012 and PUSH2:  # straight ahead: both hands (_organize_table_move.plan_push2)
            two, pinfo2 = yield from ctx.call(MV.plan_push2, ctx.arms, ctx.q.clone(), rect, dv, obst, pool="cpu")
            ctx.note("push: stroke forward, both hands", pinfo2)
        if st is None and two is None and dv > 0.012:
            # forward, drifting sideways as far as the fork may (friction cone). V2R kept the drift to 10 deg (2-3 cm over the way to
            # the target): whenever the sideways stroke could not be planned - a thing left standing beside the pushed one - the
            # push ended 2-8 cm short sideways (held-out: every one of 7 pushed-but-not-in keyboards of 42). The fingertips grip
            # the edge well enough for a steeper line.
            st, pinfo = yield from ctx.call(MV.plan_push, ctx.arms, ctx.q.clone(), rect, rect["v"], dv, (1, 0), obst, du, 0.05, DRIFT_DEG, rect["u"], pool="cpu")
            ctx.note("push: stroke forward", pinfo)
        if st is None and two is None:
            return "failed"
        if last is not None and np.allclose(last, (round(du, 3), round(dv, 3)), atol=0.004):
            ctx.note("push: no progress")
            return "failed"
        last = (round(du, 3), round(dv, 3))
        if two is not None:
            yield from MV.run_stroke2(ctx, two)
        else:
            yield from S.run_stroke(ctx, st)
        yield from S.observe_pose(ctx)
        found = yield from look(ctx, [("k", pushed)])
        if not found.get("k"):
            ctx.note("push: thing lost")
            return "failed"
        mask = found["k"][0][1]
    return "failed"


# ---------------------------------------------------------------------------------------------------------------- the end's check


def _area(cam, mask):
    """The table-plane area (m^2) of a flat thing's head mask, or 0."""
    _, info = SEE.flat_outline(cam, mask, z=TZ + 0.002)
    return float(info.get("area", 0.0)) if info else 0.0


def judge(ctx, jobs, keys, pushed, into, state):
    """The script's own check of the result (skills.work_until_done), from the head camera: a coarse look and SAM 3 on every noun.
    -> {thing: (verdict, info)}; verdict 'ok', 'redo' (not right and the script can do it again), 'stuck' (not right and the script has
    no way to put it right: a standing figure lying on its side, the pushed thing past its target) or 'unseen'.
    It errs towards 'ok' where it cannot tell: a 'redo' picks up a thing that may already be right, a wrong 'ok' only leaves a thing
    as the first pass left it.
      - a thing for a raised target (the clock on the cabinet): on it when its monocular height is a good share of the target's;
      - a standing figure for a flat target (the stand): lying when it measures much lower than at the start; not on its stand only
        when the stand shows almost all of its outline where it was (the figure's base would hide it);
      - another thing for a flat target (the mouse on its pad): its footprint's middle within the target's outline;
      - the pushed thing: the push_job measurement against the target's outline.
    A thing not seen whose job ended as done is taken as in place (hidden behind another one); one never placed is 'unseen'."""
    pts = []
    for j in jobs:
        for f_ in (j.found, j.tfound):
            if f_ is not None:
                pts.append([float(f_.xy[0]), float(f_.xy[1]), TZ + 0.03])  # [src:hand-set] a few cm up: the part of a thing the camera sees
    for f_ in (state.get("kc"), state.get("fc")):
        if f_:
            xy = f_[0][3]
            pts.append([float(xy[0]), float(xy[1]), TZ + 0.01])  # [src:hand-set] flat things: just above the table
    if not pts or not S.head_sees(ctx, pts)[0]:
        yield from S.observe_pose(ctx)
    yield from S.scene(ctx)
    # the things and the targets in two looks: one mask serves one phrase, and a thing on its target lies inside the target's mask
    # (a mouse on its pad, a clock on the cabinet) - in one look the target would take it
    okeys = [(k_, p_) for k_, p_ in keys if k_[0] in "ok"]
    now = yield from look(ctx, okeys, True)
    tkeys = [(f"t{j.i}", j.target) for j in jobs if j.tall]
    if tkeys:
        now.update((yield from look(ctx, tkeys)))
    state["now"] = now
    out = {}
    for j in jobs:
        o = now.get(f"o{j.i}")
        if not o:
            out[j.thing] = ("ok" if j.done else "unseen", {"seen": False})
            continue
        m = o[0][1]
        _, h = S.coarse_of(ctx, m)
        if j.tfound is None:
            out[j.thing] = ("redo", {"target": None})
            continue
        raised, h_t = getattr(j, "raised", None), getattr(j, "h_t", None)
        if raised is None:  # never placed: the target's kind from the current image (nothing of this job stands on it yet)
            _, h_t = S.coarse_of(ctx, j.tfound.mask)
            raised = h_t is not None and h_t > 0.05  # [src:measured] the same rule as _place: furniture stands well above the table
        if raised:
            on = h is not None and h >= JUDGE_TOP * h_t
            out[j.thing] = ("ok" if on else "redo", {"h": None if h is None else round(h, 3), "h_t": round(h_t, 3)})
            continue
        if j.tall:
            up = h is None or j.h0 is None or h >= JUDGE_UP * j.h0
            if not up:
                out[j.thing] = ("stuck", {"h": round(h, 3), "h0": round(j.h0, 3)})
                continue
            a0 = getattr(j, "t_area", None)
            if a0 is None:
                a0 = j.t_area = _area(ctx.head, j.tfound.mask)
            t_now = now.get(f"t{j.i}") or []
            c0 = SEE._where(ctx.head, j.tfound.mask)[:2]
            bare = 0.0
            for c in t_now:
                if float(np.hypot(*(SEE._where(ctx.head, c[1])[:2] - c0))) < 0.02:  # [src:hand-set] the same place: within 2 cm
                    share = _area(ctx.head, c[1]) / max(a0, 1e-6)
                    if share <= JUDGE_BARE_MAX:
                        bare = max(bare, share)
            out[j.thing] = ("redo" if bare >= JUDGE_BARE else "ok", {"h": None if h is None else round(h, 3), "h0": None if j.h0 is None else round(j.h0, 3),
                                                                     "bare": round(bare, 2)})
            continue
        _, info_t = SEE.flat_outline(ctx.head, j.tfound.mask, z=TZ + 0.002)
        if not info_t:
            out[j.thing] = ("ok", {"target outline": None})
            continue
        P = ctx.head.mask_points_on_plane(m, TZ + 0.5 * (h if h else 0.03))  # [src:hand-set] mid-height of the thing (3 cm if unmeasured)
        P = P[np.isfinite(P).all(1)]
        if not len(P):
            out[j.thing] = ("ok", {"footprint": None})
            continue
        c = np.median(P[:, :2], 0)
        inside = bool(np.all(c >= info_t["lo"]) and np.all(c <= info_t["hi"]))
        out[j.thing] = ("ok" if inside else "redo", {"c": np.round(c, 3).tolist(), "lo": np.round(info_t["lo"], 3).tolist(), "hi": np.round(info_t["hi"], 3).tolist()})
    kc, fc = state.get("kc"), state.get("fc")
    if kc and fc:
        k = now.get("k")
        if not k:
            out[pushed] = ("unseen", {"seen": False})
        else:
            r_t, _ = SEE.flat_outline(ctx.head, _found(fc[0]).mask, z=TZ + 0.001)
            rect = _measure_pushed(ctx, k[0][1], [p for p, _ in SEE.prompts_for(pushed)][:2]) if r_t is not None else None
            if rect is None:
                out[pushed] = ("ok", {"measured": False})
            else:
                keep = []
                for j in jobs:  # flat targets of the place jobs are not to be pushed onto (as push_now)
                    if j.tfound is not None:
                        r, _ = SEE.flat_outline(ctx.head, j.tfound.mask, z=TZ + 0.002)
                        if r is not None and r.area < 0.08:  # [src:hand-set] as push_now: small flat targets only
                            keep.append(r.points()[::5])
                # covered: the rectangle's centre lies where it covers the whole outline (cover_target's intervals, no margin)
                _, info = MV.cover_target(rect, r_t.points()[::7], keep, margin=0.0)
                cu, cv = float(rect["c"] @ rect["u"]), float(rect["c"] @ rect["v"])
                (lu, hu_), (lv, hv_) = info["need_u_kept"], info["need_v"]
                in_u = lu - JUDGE_COVER <= cu <= hu_ + JUDGE_COVER
                in_v = lv - JUDGE_COVER <= cv <= hv_ + JUDGE_COVER
                past = cv > hv_ + JUDGE_COVER  # beyond the target, away from the robot: a push from this side cannot bring it back
                v = "ok" if in_u and in_v else ("stuck" if past and in_u else "redo")
                out[pushed] = (v, {"cu": round(cu, 3), "need_u": [round(lu, 3), round(hu_, 3)], "cv": round(cv, 3), "need_v": [round(lv, 3), round(hv_, 3)]})
    ctx.note("judge", {k_: [v_[0], v_[1]] for k_, v_ in out.items()})
    return out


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
            yield from S.observe_pose(ctx)
            yield from S.scene(ctx)  # fresh coarse shapes: things have moved
            now = yield from look(ctx, keys, True)  # where it is now (the hands worked near it); every phrase, so that no mask serves two
            if now.get(f"o{j.i}"):
                j.found = _found(now[f"o{j.i}"][0])
            _target(ctx, j, now)  # only if it was not seen before (it may have been hidden behind a thing that has been moved)
            if j.tfound is None and j.found is not None:
                moved = yield from uncover(ctx, j)  # it may be hiding its own target: carried out of the line of sight, a fresh look
                if moved:
                    yield from S.observe_pose(ctx)
                    yield from S.scene(ctx)
                    now = yield from look(ctx, keys, True)
                    if now.get(f"o{j.i}"):
                        j.found = _found(now[f"o{j.i}"][0])
                    _target(ctx, j, now)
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
    if kc and fc:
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
    # before the end, the pushed thing once more: a later job may have moved it, and what stood in a push's way may be gone
    if kc and fc:
        push_state = yield from push_now(False)
        ctx.result["push"] = push_state
        yield from S.observe_pose(ctx)
    ctx.result["placed"] = [j.thing for j in jobs if j.done]
    ctx.result["failed"] = {j.thing: j.why for j in jobs if not j.done}
    state = {"kc": kc, "fc": fc}

    def check(ctx):
        verdict = yield from judge(ctx, jobs, keys, pushed, into, state)
        ctx.result["judge"] = {k: v[0] for k, v in verdict.items()}
        if ctx.shell.hook:  # development records only (the simulator's poses beside the verdict); the policy never reads them
            ctx.shell.hook("all", ctx, {"tag": "check"})
        todo = {k: v for k, v in verdict.items() if v[0] != "ok"}
        return (not todo), todo

    def repair(ctx, todo):
        """Do again what judge found not right and can be done again: place jobs first (the standing figure last, as in the first
        pass: it is the easiest to knock over), the push in between. -> False when nothing could be tried (only things that cannot
        be put right, or things not seen)."""
        now = state.get("now") or {}
        tried = False
        for j in jobs:
            if j.tall or j.thing not in todo or todo[j.thing][0] not in ("redo", "unseen"):
                continue
            o = now.get(f"o{j.i}")
            _target(ctx, j, now)
            if not o or j.tfound is None:
                continue
            f_new = _found(o[0])
            gave_up = getattr(j, "no_plan_at", None)
            if gave_up is not None and float(np.hypot(*(np.asarray(f_new.xy[:2]) - gave_up))) < SAME_PLACE:
                ctx.note("job (again): skipped, no plan from this place last time", j.thing)
                continue
            j.found = f_new
            j.why = None
            tried = True
            j.done = yield from place_job(ctx, j)
            ctx.note("job (again)", j.thing, "done" if j.done else j.why)
            if not j.done and j.why in ("no reachable grasp", "no top surface", "no estimate", "no target outline"):
                j.no_plan_at = np.asarray(f_new.xy[:2], dtype=np.float64)
        if pushed in todo and todo[pushed][0] in ("redo", "unseen") and state["kc"] and state["fc"]:
            tried = True
            st = yield from push_now(False)
            ctx.result["push"] = st
            yield from S.observe_pose(ctx)
        for j in jobs:
            if not j.tall or j.thing not in todo or todo[j.thing][0] not in ("redo", "unseen"):
                continue
            if j.found is None and not now.get(f"o{j.i}"):
                continue
            j.tried = False
            if j not in live:
                live.append(j)
            tried = True
            yield from tall_jobs()
        return tried

    yield from S.work_until_done(ctx, check, repair)
