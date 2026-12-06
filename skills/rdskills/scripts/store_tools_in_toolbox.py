"""'Place each <thing> into its matching position in the <case>, then reset the robot arm.' (store_tools_in_toolbox)

Everything comes from the images, the joints and the instruction:
1. The case is found by the instruction's noun, the things by the instruction's noun plus common names of things of that kind (a
   lexicon of hand tools, larger than what any one scene holds; how many there are and which is which is not assumed).
2. Each thing is measured with wrist looks (low + top: outline from above, height, visual-hull points); the case too (rim height).
3. The inside of the case is mapped from wrist views above it (_store_tools_in_toolbox_cavity): a height map (VGGT if installed, else
   a multi-view plane sweep) gives the low ground; SAM 3 masks of the inside's parts that agree across the calibrated views give
   the raised blocks' crisp footprints. Every outline is fitted where it lies on low ground with high ground around it (its
   pocket: "matching position" = the pocket shaped like it), all things together without overlaps, then moved the last millimetres
   to where it clears the blocks and lies in the middle of the free ground between them.
4. The hands take turns over the case (station lock); each takes the things on its side.
   - A long thing (a two-finger pinch across it is a hinge: it hangs, wherever it is taken) is taken at a waist under a wider
     part, carried hanging on that shoulder, and laid down into its place round its low end (_store_tools_in_toolbox_hang).
   - A compact thing is taken across its centroid, carried level, lowered until it stands; if it stands on the edge of its
     pocket it is set down a few mm to each side until it goes in.
5. Both hands go home ("reset the robot arm"); if the episode still runs, look again and redo what is not in the case.
"""

import dataclasses
import math

import cv2
import numpy as np

from .. import calib, grasp as G, objects as O, skills as S
from ..cameras import robot_mask
from ..ground import phrase_prompts, script
from ..motion import Grip, JointMove, Line, safe_joint_move
from . import _store_tools_in_toolbox_cavity as C
from . import _store_tools_in_toolbox_hang as H
from . import _store_tools_in_toolbox_rl as RL

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
BUDGET = 900  # control steps an episode may take at most; new moves stop well before it
RES = 0.0015  # cavity grid (m)
# cavity map: plane sweep on gradient images (shading drops out), 11-cell windows, semi-global aggregation (held-out s101 0-4, 2 views:
# median error 10 -> 4-6 mm). The monocular models show no structure inside the case (held-out probe), so they are off.
SWEEP = {"feat": "grad", "win": 11, "min_tex": 0.01, "sgm": (0.1, 1.0)}
USE_MONO = False  # (kept off; the monocular path was removed from the cavity job)
USE_VGGT = True  # optional dependency (see _store_tools_in_toolbox_cavity: VGGT): used when installed, else the plane sweep
# grasp choice. Held-out with slot targets given (dev oracle, s101 0-9): drop cost on, thin-contact cost and in-hand refit off = 30.0;
# thin-contact cost 2.0/m under 20 mm + refit on = 10.0 (slips unchanged at ~26 of 44 carries, refit rarely found the tool: IoU ~0.17)
DROP_COST = 0.0  # V1R 1.5: the fingers fit into these channels almost never, so the cost only pulled the grasp off the centre of mass
COM_COST = 4.0  # per metre the closing line is off the measured centre of mass along the long axis (1 cm = 0.04)
THIN_CW, THIN_COST = 0.02, 0.0
RELEASE_GAP = 0.004
# after letting go: did the thing sink in (head image + a low wrist look)? if not, press it / take it again. OFF: in the official logs
# of the version that had it on, the look said 'sunk' 97 times and at most 21 things counted; each look costs ~50 of the 900 steps, and
# four things carried the new way need them. Things still outside the case at the end get another go (repair) as before.
CHECK = False
MAX_REPLACE = 2
SUNK_TOL = 0.008  # a thing whose top is this far above the measured rim still counts as in (the hull's rim runs a few mm low)
TOUCH_DOWN = True  # after the planned lowering, lower on slowly until the arm is held up (skills.transport touch_floor)
PRESS = True  # a thing found resting high is pushed down once before it is picked again
PRESS_BELOW = 0.006  # the press pushes the thing's top to this far below the measured rim
V_CARRY = 0.009  # carry speed (m per step). 0.006 tried (dev oracle s101 20-29): same 25.0, more steps
# crisp raised blocks from SAM 3 masks agreeing across the calibrated views sharpen the low-ground map and refine each place
SHARP = True
# a footprint that is nearly as wide as long says little about its own angle: turning it must pay (per rad) in the fit. Held-out
# (true outlines on the policy's maps): the round-ish one came out 6-107 deg turned in 8 of 9 layouts with the plain 0.02
TURN_COST, TURN_COST_COMPACT, COMPACT_ELONG = 0.02, 0.12, 1.35
# Long things taken at a waist below a wider part, carried hanging on it and laid down (_store_tools_in_toolbox_hang). OFF: the carry
# works (held-out with true slots, the longest thing: taken under its head it reached the case hanging in 8 of 10 runs and ended
# within 5 cm of its place; carried level, pinched at its centroid, it is knocked out at the case's wall), but the laying down does not
# yet: the hand must go round the low end without ever pressing on it, and without feeling where that end stands it presses or lets it
# drag (the thing left the fingers in 8 of 10 lay-downs; 1 of 10 seated, as many as fall in when it is simply let go). Until that is
# solved the level carry is used for everything (same score, fewer steps).
HANG = False
HANG_ASPECT = 2.0  # long = at least this many times longer than wide
HANG_LIFT_MAX = 0.22
HANG_SLIDE = 1.0  # share of the gap between the pads and the shoulder that the thing is taken to slide when it starts to hang

# common names of things of a kind (a lexicon, not a scene description): the instruction says "each tool", SAM 3 needs names
KINDS = {
    "tool": ("hammer", "wrench", "spanner", "pliers", "screwdriver", "tape measure", "scissors", "saw", "chisel", "utility knife",
             "spirit level", "tool"),
}
CASE_WORDS = ("case", "box", "tray")
# where the hands can work on the table (robot geometry: arm bases at x = +-0.3, y = -0.45; the stand between them): things outside are
# not taken (the robot's own base links at the image corners are sometimes called "tool")
REACH_X, REACH_Y = 0.50, (-0.32, 0.25)


def _kind_prompts(noun):
    n = noun.strip().lower()
    base = n[:-1] if n.endswith("s") and n[:-1] in KINDS else n
    return list(KINDS.get(base, (base,)))


def _overlap(a, b):
    return float((a & b).sum()) / max(1.0, float(min(a.sum(), b.sum())))


def _find(ctx, what, box):
    """The case (best mask for its noun) and the things (masks for the kind's names, not on the case, de-duplicated)."""
    case_p = phrase_prompts(box) + [w for w in CASE_WORDS if w not in box.lower()]
    cases = yield from S.see(ctx, case_p, threshold=0.2, max_area=120000)
    case = cases[0] if cases else None
    things_p = _kind_prompts(what)
    found = yield from S.see(ctx, things_p, threshold=0.08, min_area=120, max_area=20000)
    things = []
    for f in found:
        if not (abs(f.xy[0]) < REACH_X and REACH_Y[0] < f.xy[1] < REACH_Y[1]):
            continue
        m = f.mask
        if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():  # cut by the image border: not a whole thing on the table
            continue
        if case is not None and _overlap(f.mask, case.mask) > 0.3:
            continue
        if any(_overlap(f.mask, g.mask) > 0.4 for g in things):
            continue
        if f.score < 0.08:
            continue
        things.append(f)
    ctx.note("found", None if case is None else [round(case.score, 3), np.round(case.xy[:2], 3).tolist()],
             [(f.prompt, round(f.score, 3), np.round(f.xy[:2], 3).tolist()) for f in things])
    return case, things


def _survey(ctx, case_est, case_prompts):
    """Both wrist cameras above the case, in front of its middle and then behind it (four views, two per hand), then the cavity map."""
    centre = np.array(case_est.centre, np.float64)
    top = case_est.top
    views = []
    for spot in ("front", "back"):
        plans = {}
        for a in (0, 1):
            got = yield from ctx.call(C.plan_survey, ctx.rig, a, centre, top, ctx.q[a].clone(), spot, None, pool="cpu")
            if got is not None:
                plans[a] = got
        if not plans:
            ctx.note("survey: no pose", spot)
            continue
        ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], q, 1.0, via=ctx.shell.q_wide[a], v=0.15, tol=0.015, cap=50, what="survey") for a, (q, _) in plans.items()}
        yield from ctx.run(ms, "survey_" + spot)
        yield from ctx.steps(2)
        for a in plans:
            rgb = ctx.rgb(WR[a]).copy()
            cam = ctx.wrist_cam(a)
            bad = robot_mask(cam, ctx.arms, ctx.q) | S.wrist_self_mask(ctx, a)
            views.append((cam, rgb, bad))
            if ctx.shell.hook:
                ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": f"survey_{spot}_{'LR'[a]}", "arm": a})
    if len(views) < 2:
        ctx.note("survey: fewer than two views")
        return None
    extra = []
    img = case_est.info.get("images", {}).get("top") if SHARP else None
    vt = next((v for v in getattr(case_est, "views", []) if v.name == "top"), None)
    arm_t = next((lk.get("arm") for lk in case_est.info.get("looks", []) if lk.get("kind") == "top"), None)
    if img is not None and vt is not None and arm_t is not None:  # the case's own look from straight above: the view with the least parallax
        extra.append((vt.cam, img, S.wrist_self_mask(ctx, arm_t)))
    hm = yield from ctx.call(_cavity_job, views, case_est.points, centre, tuple(case_est.size), float(case_est.yaw), float(top), list(case_prompts), extra)
    if SHARP and hm.get("patch_masks") is not None:
        hm = yield from ctx.call(_sharpen_job, hm, case_est.points, pool="cpu")
    hm.pop("patch_masks", None)
    hm.pop("patch_views", None)
    ctx.note("cavity", hm["info"])
    return hm


def _sharpen_job(hm, case_points):
    """CPU: flat patches from the stored masks -> raised blocks -> the sharpened low-ground map and the obstacle maps for refining."""
    try:
        pats = C.flat_patches(hm["patch_views"], hm["patch_masks"], hm["centre"], hm["span"], hm["res"], hm["top"], case_points)
        blocks, isl = C.raised_blocks(pats, hm["h"], hm["inside"], hm["top"], hm["res"])
        ins = hm["inside"] > 0.5
        hm["Lh"] = C.sharpen_low(hm["L"], blocks, isl, hm["inside"], hm["res"])
        centre, size, yaw = hm["case"]
        # the walls: one thickness per side for the fit, stretch by stretch for moving a fitted pose off them
        ins_fit, walls = C.wall_inside(hm["h"], centre, size, yaw, hm["centre"], hm["span"], hm["res"])
        ins_loc, _ = C.wall_inside(hm["h"], centre, size, yaw, hm["centre"], hm["span"], hm["res"], seg=0.02)
        hm["inside_fit"] = ins_fit
        hm["obst"] = blocks | ~ins | (ins_fit < 0.5) | ((ins_loc < 0.5) & ins)
        near = cv2.dilate(blocks.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
        hm["soft"] = ((hm["L"] < 0.5) & ~near & ins).astype(np.float32)
        hm["info"].update({"patches": len(pats), "blocks_cm2": int(blocks.sum() * hm["res"] ** 2 * 1e4), "islands_cm2": int(isl.sum() * hm["res"] ** 2 * 1e4),
                           "walls_mm": [int(round(1000 * w_)) for w_ in walls]})
    except Exception as ex:  # the plain map then
        print(f"[cavity] sharpening failed: {ex!r}", flush=True)
        hm["info"]["sharpen"] = "failed"
    return hm


def _cavity_job(views, case_points, centre, size, yaw, top, case_prompts, extra=()):
    """GPU job: the case's outline from the survey views (its mask on the rim's plane, intersected), then the height map of its inside
    (VGGT if installed, else the multi-view plane sweep) and the low-ground map."""
    from .. import seg as SG

    seg = SG.segmenter()
    masks = []
    for cam, rgb, bad in views:
        res = seg.many(rgb, list(case_prompts), 0.3, 2000)
        ms = [m for p in case_prompts for m in res[p][1]]
        masks.append(max(ms, key=lambda m: int(m.sum())) if ms else None)
    got = C.case_outline(views, masks, top, centre, float(max(size)) + 0.12)
    info = {}
    if got is not None:
        (cx, cy), sz, yw, _ = got
        info["outline"] = [round(cx, 4), round(cy, 4), round(sz[0], 4), round(sz[1], 4), round(math.degrees(yw), 1)]
        if abs(sz[0] - size[0]) < 0.04 and abs(sz[1] - size[1]) < 0.04:  # a sane outline replaces the hull's (which runs ~1 cm large)
            centre, size, yaw = np.array([cx, cy]), (float(sz[0]), float(sz[1])), float(yw)
    span = float(max(size)) + 0.05
    inside = C.box_mask(centre, size, yaw, centre, span, RES, inset=0.004)
    ins = inside > 0.5
    h, source = None, "sweep"
    if USE_VGGT and C.vggt_available():
        try:
            h, vinfo = C.vggt_heights(views, case_points, C.rim_points(centre, size, yaw, top), centre, span, RES)
            source = "vggt"
            info.update(vinfo)
        except Exception as ex:  # the plane sweep then
            print(f"[cavity] VGGT failed: {ex!r}", flush=True)
            h = None
    conf = None
    if h is None:
        sh, conf, _, _ = C.plane_sweep(views, centre, span, RES, TZ - 0.004, top + 0.01, **SWEEP)
        h = C.fuse(sh, conf, None)
    if source == "vggt":
        L, floor, top_m = C.low_map_levels(h, inside)
    else:
        floor = float(np.nanpercentile(h[ins], 5)) if ins.any() else TZ
        top_m = top
        L = C.low_map(h, top, floor)
    info.update({"source": source, "span": round(span, 3), "floor": round(floor - TZ, 4), "top": round(top - TZ, 4), "top_map": round(top_m - TZ, 4),
                 "low_share": round(float((L[ins] > 0.5).mean()) if ins.any() else 0.0, 3)})
    out = {"h": h, "L": L, "inside": inside, "centre": centre, "span": span, "res": RES, "top": top, "floor": floor, "info": info, "conf": conf,
           "case": (centre, size, yaw)}
    if SHARP:  # masks of the inside's parts in every view (generic shape words), for _sharpen_job
        try:
            allv = list(views) + list(extra)
            pm = []
            for cam, rgb, bad in allv:
                res_s = seg.many(rgb, list(C.PATCH_PROMPTS), 0.12, 150)
                pm.append([(float(sc_), m_) for p_ in C.PATCH_PROMPTS for sc_, m_ in zip(*res_s[p_])])
            out["patch_views"] = [(cam, None, bad) for cam, rgb, bad in allv]
            out["patch_masks"] = pm
            info["patch_views"] = len(allv)
        except Exception as ex:
            print(f"[cavity] part masks failed: {ex!r}", flush=True)
    return out


def _outline(est):
    """Footprint cells of a measured thing seen from above (columns a top look saw; else the prism footprint)."""
    top = next((v for v in getattr(est, "views", []) if v.name == "top"), None)
    if top is not None:
        return O.footprint(est.points, est.res, est.table_z, "seen", cam=top.cam)
    return O.footprint(est.points, est.res, est.table_z, "prism")


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _fit_map(hm):
    """(low-ground map, inside mask) the fit runs on: the mean of the soft map and the sharpened one, without the walls."""
    if "Lh" not in hm:
        return hm["L"], hm["inside"]
    ins = hm.get("inside_fit", hm["inside"])
    return 0.5 * (hm["L"] + hm["Lh"]) * ins, ins


def _plan_places(hm, items):
    """CPU: joint fit of every measured outline into the cavity map. items: [(est, outline xy)] -> [dict or None]."""
    kernels, cents = [], []
    for est, xy in items:
        F, c = C.footprint_kernel(xy, hm["res"])
        kernels.append(F)
        cents.append(c)
    tcs = [TURN_COST_COMPACT if C.axis_of(F)[1] < COMPACT_ELONG else TURN_COST for F in kernels]
    # the fit runs on the mean of the soft map and the sharpened one (the scores are linear in the map: each pose is scored on both).
    # Held-out (true outlines, s101 10-18): right slot 22/36 on the soft map, 28/36 on the sharpened one, 30/36 on their mean,
    # 35/36 with the walls taken out as well (within 4 mm after refining: 3/36 -> 23/36)
    Lf, ins_f = _fit_map(hm)
    fits, total = C.fit_all(kernels, Lf, ins_f, hm["res"], turn_cost=tcs, k=12)
    out = []
    for (est, xy), F, c, f in zip(items, kernels, cents, fits):
        if f is None:
            out.append(None)
            continue
        r, cc, th = f["row"], f["col"], f["theta"]
        parts = dict(f["parts"])
        if "obst" in hm:  # clear of the crisp blocks, in the middle of the free ground between them
            r2, c2, th2 = C.refine_pose(F, r, cc, th, hm["obst"], hm["soft"], ins_f, hm["res"])
            parts["moved_mm"] = round(1000 * hm["res"] * math.hypot(r2 - r, c2 - cc), 1)
            parts["turned_deg"] = round(math.degrees(th2 - th), 1)
            r, cc, th = int(r2), int(c2), float(th2)
        xy_t = C.cells_to_xy(r, cc, hm["centre"], hm["span"], hm["res"])
        floor = C.max_under(hm["h"], F, r, cc, th, 90.0)
        out.append({"ref": c, "target": xy_t, "dyaw": _wrap(th), "score": f["score"], "parts": parts, "floor": floor,
                    "F": F, "rc": (r, cc), "theta": th})
    return out, total


def _taken_cells(hm, done, skip=None):
    """Grid cells covered by the things already put in (their planned poses)."""
    n = hm["L"].shape[0]
    m = np.zeros((n, n), bool)
    for who, p in done:
        if p is skip:
            continue
        rr, cc = C._placed(p["F"], p["rc"][0], p["rc"][1], p["theta"], n)
        m[rr, cc] = True
    return m


def _place_for(hm, xy, near=None, avoid=(), taken=None, max_dist=0.04, turn_cost=0.02):
    """CPU: a place for one outline (footprint cells xy as measured now): the best fit within max_dist of `near`, or (near None) the
    best one at least 4 cm from every point in `avoid` (places that already failed). Cells in `taken` count as high. -> dict or None."""
    F, c = C.footprint_kernel(xy, hm["res"])
    L, ins_f = _fit_map(hm)
    L = L.copy()
    if taken is not None:
        L[taken] = 0.0
    cands = C.fit_one(F, L, ins_f, hm["res"], k=12)
    cands = sorted(cands, key=lambda o: -(o[0] - turn_cost * abs(_wrap(o[3]))))
    for s_, r, cc, th, parts in cands:
        xy_t = C.cells_to_xy(r, cc, hm["centre"], hm["span"], hm["res"])
        if near is not None and float(np.linalg.norm(xy_t - near)) > max_dist:
            continue
        if near is None and any(float(np.linalg.norm(xy_t - np.asarray(a_))) < 0.04 for a_ in avoid):
            continue
        floor = C.max_under(hm["h"], F, r, cc, th, 90.0)
        return {"ref": c, "target": xy_t, "dyaw": _wrap(th), "score": s_, "parts": parts, "floor": floor, "F": F, "rc": (r, cc), "theta": th}
    return None


def _check(ctx, arm, place, prompts, case_top):
    """Did the thing sink into its place? The head image finds it near its target, one low wrist look bounds its height (head + low
    view hull). Sunk = its top below the case's rim (what 'in the case' means; a thing lying on the ridges between pockets sticks out
    by ~2 cm). -> (state 'sunk' | 'high' | 'lost' | 'unknown', estimate or None)."""
    found = yield from S.see(ctx, prompts, threshold=0.08, min_area=120, max_area=20000)
    near = [f for f in found if float(np.linalg.norm(f.xy[:2] - place["target"])) < 0.08]
    if not near:
        ctx.note("check: not found near its place")
        return "lost", None
    f = min(near, key=lambda f: float(np.linalg.norm(f.xy[:2] - place["target"])))
    est = yield from S.inspect(ctx, f, prompts, looks=("low",), arm=arm, only_arm=True)
    if est is None or not est.ok or est.info.get("suspect"):
        return "unknown", None
    state = "sunk" if est.top < case_top + SUNK_TOL else "high"
    ctx.note("check", {"state": state, "top_above_rim_mm": round(1000 * (est.top - case_top), 1), "centre": np.round(est.centre, 4).tolist(),
                       "off_target_mm": round(1000 * float(np.linalg.norm(np.array(est.centre) - place["target"])), 1)})
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": np.array(est.centre)})
    return state, est


def _press(ctx, arm, est, case_top):
    """A thing that came to rest high (on the edge of its pocket): the closed hand, pointing straight down, pushes on the middle of
    its top until the top is just below the rim (or the arm is held up), then rises. -> True if a pose was found and the push made."""
    from ..kin import hand_rot

    c = np.array(est.centre, dtype=np.float64)
    R = hand_rot(est.yaw + math.pi / 2)  # closing axis across the thing
    above = np.array([c[0], c[1], est.top + 0.03 + calib.TIP])
    down = np.array([c[0], c[1], case_top - PRESS_BELOW + calib.TIP])
    q1, ok1 = ctx.arms.solve(arm, tuple(above), R, ctx.q[arm], seeds=16, iters=50)
    if not ok1:
        return False
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], q1, 0.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.015, cap=50, what="press_above")}, "press_above")
    m = Line(ctx.arms, arm, ctx.q[arm], above, down, R, 0.0, v=0.004, lim=0.03, cap=30, what="press")
    yield from ctx.run({arm: m}, "press")
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({arm: Line(ctx.arms, arm, ctx.q[arm], p, above, R, 1.0, v=0.012, cap=20, what="press_up")}, "press_up")
    ctx.note("press", {"down_to_mm_over_rim": round(1000 * (down[2] - calib.TIP - case_top), 1)})
    return True


def _put_back(ctx, held):
    """Lower the thing straight back to where it was taken, open, rise."""
    a, arms = held.arm, ctx.arms
    p, R = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, np.asarray(held.plan.pos, dtype=np.float64) + np.array([0.0, 0.0, 0.002]), R, 0.0, v=0.008,
                                lim=0.03, cap=30, what="put_back")}, "put_back")
    yield from ctx.run({a: Grip(None, G.open_cmd(held.plan.g.half), min_t=3, cap=10, ramp=0.25, what="open")}, "open")
    p, R = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, 0.04]), R, 1.0, v=0.012, cap=15, what="up")}, "up")


def _release_bottom(hm, place, g):
    """Bottom height to let go at for grasp g: the thing just above the pocket floor, the open fingers clear of the ground under them."""
    n = hm["h"].shape[0]
    rel = g.pos[:2] - place["ref"]
    rr, cc = C.finger_cells(rel, g.ang, g.half + RELEASE_GAP, hm["res"], n, place["rc"], place["theta"])
    fing = float(np.nanmax(hm["h"][rr, cc])) if len(rr) else place["floor"]
    return max(place["floor"] + 0.004, fing + 0.004 - g.zt)


def _move_hanging(ctx, arm, est, place, prompts, hm):
    """A long thing: take it at a waist under a shoulder, let it hang, lay it down into its place (see _store_tools_in_toolbox_hang).
    -> True / False like _move_one, or None when the thing has no such waist or could not be taken there (the caller then carries
    it level)."""
    ws = H.waists(est)
    if not ws:
        ctx.note("hang: no waist")
        return None
    # the axis that matters is that of the part which will hang (the handle), not the whole outline's
    yaw = H.stem_yaw(est, ws[0][0], ws[0][1])
    ws = H.waists(est, yaw=yaw) or ws
    ctx.note("hang: waists", {"yaw_deg": round(math.degrees(yaw), 1), "est_yaw_deg": round(math.degrees(est.yaw), 1)}, [(round(s_, 3), e_, i_) for s_, e_, i_ in ws[:3]])
    u, c, _, _ = H.profile(est, yaw)
    target, ref, dyaw = place["target"], place["ref"], place["dyaw"]
    for s_w, e, info in ws[:2]:
        if ctx.t > BUDGET - 300:
            return False
        cands = yield from H.grasps_at(ctx, est, s_w, yaw=yaw)
        if not cands:
            continue
        low_len = float(info["low_len"])
        lift = min(low_len + 0.025, HANG_LIFT_MAX)
        held = yield from S.pick(ctx, est, arm=arm, only_arm=True, lift=lift, retries=1, retry_by=BUDGET - 300, cands=cands[:4], relook=prompts,
                                 relook_on=("slipped",))
        if held is None:
            if S.pick_why(ctx, arm) in ("slipped", "missed"):  # it has been moved: the estimate no longer holds
                return False
            continue
        s_g = float((held.plan.pos[:2] - c) @ u)
        slide = max(0.0, float(info["shoulder_at"]) - (s_g - s_w) * e - H.PAD_HALF)
        cs, sn = math.cos(dyaw), math.sin(dyaw)
        d_low = -e * np.array([cs * u[0] - sn * u[1], sn * u[0] + cs * u[1]])  # in the place: from the pinched spot towards the low end
        # the TCP when the thing lies on the floor of its place (the pinched spot slides up to the shoulder when the thing starts to hang)
        pf = S.tcp_for(held, target, place["floor"] + 0.003, ref_xy=ref, dyaw=dyaw)
        pf[:2] -= HANG_SLIDE * slide * d_low
        z_high = hm["top"] + low_len + 0.02 + (held.plan.pos[2] - est.table_z)
        turn = S.flush_turn(held.plan.R, u)  # the fingers leave the pinched part square to their closing axis
        ctx.note("hang: held", {"arm": arm, "s": round(s_g, 4), "e": e, "cw": round(held.plan.g.cw, 4), "low_len": round(low_len, 4), "slide": round(slide, 4),
                                "target": np.round(target, 4).tolist(), "dyaw_deg": round(math.degrees(dyaw), 1), "turn_deg": round(math.degrees(turn), 1),
                                "tcp_final": np.round(pf, 4).tolist(), "z_high": round(z_high - TZ, 3), "reading": round(held.reading, 3)})
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": held.plan.pos[:2]})
        yield from S.claim(ctx, arm, "case")
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, target, 0.20), max_steps=80)
        ok, linfo = yield from H.lay_down(ctx, held, pf, d_low, low_len + HANG_SLIDE * slide, dyaw - turn, z_high, prompts=prompts, v=V_CARRY,
                                          release_cmd=G.open_cmd(held.plan.g.half + RELEASE_GAP))
        ctx.note("hang: laid", linfo)
        if not ok and linfo.get("why") == "no pose":
            yield from _put_back(ctx, held)
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": target})
        yield from S.retreat(ctx, arm)
        ctx.ws.release(arm, "case")
        return bool(ok) and not getattr(held, "lost", False)
    return None


def _move_one(ctx, arm, est, place, prompts, hm, in_case=False):
    """Grasp one measured thing with `arm` and put it into its place; the case is a station (one hand over it at a time; a thing lying
    in the case is picked with the station held too). -> True if it was carried and let go over its place."""
    if HANG and not in_case and max(est.size) >= HANG_ASPECT * min(est.size):
        got = yield from _move_hanging(ctx, arm, est, place, prompts, hm)
        if got is not None:
            return got
    if in_case:
        yield from S.claim(ctx, arm, "case")
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, est.centre, 0.20), max_steps=80)
    com = est.points[:, :2].mean(0)
    u = np.array([math.cos(est.yaw), math.sin(est.yaw)])
    # one correction per carry (_store_tools_in_toolbox_rl; all zero: the choices below as they are)
    obs, e = RL.features(est, place, hm, in_case, arm)
    a = RL.decide(ctx, obs, {"arm": arm, "in_case": in_case})
    act = RL.unpack(a)
    ctx.note("decide", {"arm": arm, "a": np.round(a, 3).tolist(), "e": e, "c": np.round(com, 4).tolist(), "yaw_deg": round(math.degrees(est.yaw), 1),
                        "in_case": bool(in_case), "size": np.round(est.size, 4).tolist(), "h": round(float(est.height), 4),
                        "like": [RL.nearest(obs)[0], round(RL.nearest(obs)[1], 2)], "e_wc": [float(obs[-2]), float(obs[-1])]})
    kw, sq_ax = {}, None
    if act["ds"]:  # the closing line is looked for round a point moved along the long axis towards the wider end
        com = com + act["ds"] * e * u
        kw["aim"] = np.r_[com, float(est.points[:, 2].mean())]
    if act["sq"] >= 0.5:  # closing directions square to the part the hand closes on (flat pads turn a part that is not: skills.flush_turn)
        ax, own = RL.local_axis(est, com)
        kw["axis_yaw"] = sq_ax = ax
        ctx.note("square to", {"axis_deg": round(math.degrees(ax), 1), "local": own, "outline_deg": round(math.degrees(est.yaw), 1)})
    cands0 = yield from ctx.call(G.candidates, est, pool="cpu", **kw)
    cands0 = [g for g in cands0 if not g.side]

    def ranked(com_, base=None):
        # the two-finger grip is a hinge about the closing axis: a thing held off its centre of mass along its long axis swings and
        # slides out while carried. The centre of mass is taken as the centroid of the measured volume (uniform density; on true
        # shapes this is within 3-6 mm of the simulator's, dev check); the closing line's offset from it is charged hard.
        cs = []
        for g0 in (cands0 if base is None else base):
            g = dataclasses.replace(g0, pos=g0.pos.copy(), info=dict(g0.info))
            if act["dzt"]:
                g.pos[2] += act["dzt"]
                g.zt = max(0.0, g.zt + act["dzt"])
            if sq_ax is not None:  # closing lines askew to the part cost (a compact thing: either side of its outline will do)
                turns = (0.5 * math.pi,) if est.aspect >= COMPACT_ELONG else (0.0, 0.5 * math.pi)
                skew = min(abs((g.ang - sq_ax - m + 0.5 * math.pi) % math.pi - 0.5 * math.pi) for m in turns)
                g.cost += RL.SQ_COST * skew
                g.info["skew_deg"] = round(math.degrees(skew), 1)
            drop = _release_bottom(hm, place, g) - place["floor"]
            off = abs(float((g.pos[:2] - com_) @ u))
            g.cost += DROP_COST * max(0.0, drop - 0.006) + THIN_COST * max(0.0, THIN_CW - g.cw) + COM_COST * off
            g.info["drop"] = round(drop, 4)
            g.info["com_off"] = round(off, 4)
            cs.append(g)
        cs.sort(key=lambda g: g.cost)
        if cs:
            ctx.note("grasp choice", {"com": np.round(com_, 4).tolist(), "best_com_off_mm": round(1000 * cs[0].info["com_off"], 1), "cw": round(cs[0].cw, 4)})
        return cs

    cands = ranked(com)
    carry = hm["top"] + 0.035
    target, ref = place["target"], place["ref"]
    if act["px"] or act["py"]:  # along / across the thing's long axis as it will lie in its place
        ut = e * np.array([math.cos(est.yaw + place["dyaw"]), math.sin(est.yaw + place["dyaw"])])
        target = target + act["px"] * ut + act["py"] * np.array([-ut[1], ut[0]])

    def reach(pos):
        off = pos[:2] - ref
        return [np.r_[target + off, pos[2] - TZ + carry], np.r_[target + off, pos[2] - TZ + place["floor"] + 0.01]]

    held = yield from S.pick(ctx, est, arm=arm, only_arm=True, lift=0.06 + max(-0.03, act["lift"]), retries=2, retry_by=BUDGET - 300, cands=cands, reach=reach,
                             relook=prompts, relook_on=("slipped",), v_lift=0.010 * math.exp(act["spd"]))
    if held is None:
        if in_case:
            ctx.ws.release(arm, "case")
        return False
    ref_now, dyaw = ref, place["dyaw"] + act["pyaw"]
    rb = _release_bottom(hm, place, held.plan.g) + act["dzr"]
    if not in_case:
        yield from S.claim(ctx, arm, "case")
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, target, 0.20), max_steps=80)
    ctx.note("place", {"arm": arm, "target": np.round(target, 4).tolist(), "dyaw_deg": round(math.degrees(place["dyaw"]), 1),
                       "release_bottom": round(rb - TZ, 4), "floor": round(place["floor"] - TZ, 4), "drop": held.plan.g.info.get("drop")})
    # lower to the planned height, then on slowly until the thing (or a finger) meets something, at most to the pocket floor: a
    # thing hanging askew in the pinch touches with its low end first and turns level as the hand goes on down
    carried = yield from S.transport(ctx, held, target, carry, rb, ref_xy=ref_now, dyaw=dyaw, v=V_CARRY * math.exp(act["spd"]), v_down=0.006, rise=0.06,
                                     release_cmd=G.open_cmd(held.plan.g.half + RELEASE_GAP),
                                     touch_floor=(place["floor"] + 0.002 + act["dzr"]) if TOUCH_DOWN else None, touch_reading=False)
    if ctx.shell.hook:  # development records only (the true pose of the thing nearest the target is logged beside it)
        ctx.shell.hook("pose", ctx, {"c": target})
    yield from S.retreat(ctx, arm)
    ctx.ws.release(arm, "case")
    return not getattr(held, "lost", False)


def _measure_side(ctx, arm, things, prompts_of):
    out = []
    for f in things:
        est = yield from S.inspect(ctx, f, prompts_of(f), looks=("low", "top"), arm=arm, only_arm=True)
        out.append(est)
        if ctx.t > BUDGET - 420:
            break
    yield from S.retreat(ctx, arm)
    return out


def _store(ctx, what, box, things, case, hm, done):
    """Measure the things, fit them all into the case, carry them in (both hands, each its own side)."""
    centre_x = float(hm["centre"][0])
    side = {0: [f for f in things if f.xy[0] < centre_x], 1: [f for f in things if f.xy[0] >= centre_x]}
    for a in (0, 1):  # the hand nearest each thing first
        side[a].sort(key=lambda f: abs(f.xy[0] - (-0.3 if a == 0 else 0.3)) + abs(f.xy[1] + 0.1))

    def prompts_of(f):
        return [f.prompt] + [w for w in _kind_prompts(what)[-1:] if w != f.prompt]

    ests = yield from ctx.parallel(_measure_side(ctx, 0, side[0], prompts_of), _measure_side(ctx, 1, side[1], prompts_of))
    items, owners = [], []
    for a in (0, 1):
        for f, e in zip(side[a], ests[a]):
            if e is None or not e.ok:
                continue
            xy = _outline(e)
            if len(xy) < 10:
                continue
            items.append((e, xy))
            owners.append((a, f))
    if not items:
        ctx.note("nothing measured")
        return
    places, total = yield from ctx.call(_plan_places, hm, items, pool="cpu")
    ctx.note("fit", round(total, 3), [None if p is None else {"who": owners[k][1].prompt, "target": np.round(p["target"], 4).tolist(),
                                                           "dyaw_deg": round(math.degrees(p["dyaw"]), 1), "score": round(p["score"], 3),
                                                           "parts": {kk: round(v, 2) for kk, v in p["parts"].items()}}
                                      for k, p in enumerate(places)])
    jobs = {0: [], 1: []}
    for (e, xy), (a, f), p in zip(items, owners, places):
        if p is None:
            continue
        # a thing goes with the hand that can reach both it and its place; its own side's hand first
        jobs[a].append((e, p, prompts_of(f), f))

    def run_side(arm):
        n = 0
        for e, p, pr, f in jobs[arm]:
            est, place, failed, in_case = e, p, [], False
            for attempt in range(1 + MAX_REPLACE):
                if ctx.t > BUDGET - 200:
                    break
                ok = yield from _move_one(ctx, arm, est, place, pr, hm, in_case=in_case)
                if not CHECK:
                    if ok:
                        done.append((f.prompt, place))
                    break
                state, est2 = yield from _check(ctx, arm, place, pr, hm["top"])
                if state == "high" and PRESS and est2 is not None:  # resting on the edge of its pocket: push it in, look again
                    pressed = yield from _press(ctx, arm, est2, hm["top"])
                    if pressed:
                        yield from S.retreat(ctx, arm)
                        state, est3 = yield from _check(ctx, arm, place, pr, hm["top"])
                        est2 = est3 if est3 is not None else est2
                yield from S.retreat(ctx, arm)
                if state in ("sunk", "unknown"):
                    done.append((f.prompt, place))
                    n += 1
                    break
                if est2 is None or ctx.t > BUDGET - 260:
                    break
                # not sunk: try again near the same place first (a misaligned drop), then the next-best place for its shape
                if attempt >= 1:
                    failed.append(place["target"])
                near = place["target"] if attempt == 0 else None
                newp = yield from ctx.call(_place_for, hm, _outline(est2), near, list(failed), _taken_cells(hm, done), pool="cpu")
                ctx.note("re-place", {"attempt": attempt + 1, "found": newp is not None, "near_same": near is not None,
                                      "target": None if newp is None else np.round(newp["target"], 4).tolist()})
                if newp is None:
                    break
                est, place = est2, newp
                xy_now = np.array(est2.centre)
                c_ = np.array(hm["case"][0])
                in_case = bool(np.all(np.abs(xy_now - c_) < 0.5 * np.array(hm["case"][1]) + 0.01))
        yield from S.retreat(ctx, arm)
        return n

    got = yield from ctx.parallel(run_side(0), run_side(1))
    ctx.note("stored", got)


@script(r"place each (?P<what>[a-z ]+?) into its matching (?:position|place|slot|spot)s? in the (?P<box>[a-z ]+?)(?:,|\.|;| then|$)")
def store_each_in_its_place(ctx, what, box):
    yield from S.observe_pose(ctx)
    case, things = yield from _find(ctx, what, box)
    yield from S.scene(ctx)
    if case is None or not things:
        ctx.result["fail"] = "case not found" if case is None else "nothing to store"
        yield from S.finish(ctx)
        return
    case_est = yield from S.inspect(ctx, case, phrase_prompts(box), looks=("low", "top"), keep_images=SHARP)
    if case_est is None or not case_est.ok:
        ctx.result["fail"] = "case not measured"
        yield from S.finish(ctx)
        return
    ctx.note("case", {"centre": np.round(case_est.centre, 4).tolist(), "size": np.round(case_est.size, 4).tolist(),
                      "yaw_deg": round(math.degrees(case_est.yaw), 1), "height": round(case_est.height, 4)})
    hm = yield from _survey(ctx, case_est, phrase_prompts(box))
    if hm is None:
        ctx.result["fail"] = "no cavity map"
        yield from S.finish(ctx)
        return
    yield from ctx.run({a: JointMove(ctx.shell.q_wide[a], 1.0, v=0.15, tol=0.03, cap=60, what="retreat") for a in (0, 1)}, "retreat")
    done = []
    yield from _store(ctx, what, box, things, case, hm, done)
    ctx.result["placed"] = len(done)

    def repair(ctx):
        """Things still outside the case: measure and place them again (the map stays; placed things block their cells)."""
        if ctx.t > BUDGET - 260:
            return False
        yield from S.observe_pose(ctx)
        _, again = yield from _find(ctx, what, box)
        rect_c = np.array(case_est.centre)
        cs, sn = math.cos(case_est.yaw), math.sin(case_est.yaw)

        def outside(f):
            d = f.xy[:2] - rect_c
            lx, ly = d[0] * cs + d[1] * sn, -d[0] * sn + d[1] * cs
            return abs(lx) > case_est.size[0] / 2 or abs(ly) > case_est.size[1] / 2

        loose = [f for f in again if outside(f)]
        ctx.note("repair: loose", [(f.prompt, np.round(f.xy[:2], 3).tolist()) for f in loose])
        if not loose:
            return False
        yield from S.scene(ctx)
        hm2 = dict(hm)
        for key in ("L", "Lh"):
            if key not in hm:
                continue
            L = hm[key].copy()
            for _, p in done:  # cells already taken
                rr, cc = C._placed(p["F"], p["rc"][0], p["rc"][1], p["theta"], L.shape[0])
                L[rr, cc] = 0.0
            hm2[key] = L
        yield from _store(ctx, what, box, loose, case, hm2, done)
        return True

    yield from S.finish(ctx, repair, rounds=1)
