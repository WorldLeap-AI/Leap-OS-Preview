"""'Insert the <n> <things> into the <holder> one by one.' (written for: "Insert the three tubes into the rack one by one.")

1. Look: both hands out of the head camera's view; SAM 3 on the head image finds the things (tubes), their caps and the holder (rack).
   Each tube is a round thing lying on the table: its axis, radius and ends come from its head mask (_insert_tubes_look.lying_rod),
   the capped end from the cap mask on it.
2. The holder's holes: one wrist camera looks straight down at the holder; its top plate is the region of the holder's own colour,
   the holes are the round regions the plate surrounds; the plate's height comes from a plane sweep between that view and the head view.
   Holes a tube fits through (radius from its silhouette / the finger opening), far enough apart that the hand never meets a tube
   already in, in one line across the hand's way in.
3. Two hands work at the same time, each on the tubes on its side: take a tube from above across its axis, lift, turn the hand level
   (the tube hangs straight down, plain end first), carry it next to the holder. Inserting is one by one: a hand only goes over the
   holder with its lock, and the other hand keeps away. Lower the tube through the hole, let go, back the hand out along its axis.
4. The end (skills.work_until_done): with both hands at the observation pose the head camera looks for tubes still lying on the table
   (outside the holder's plate, not standing in a hole a tube went into); none: both hands home, and the script keeps looking; else
   they are taken and put into free holes.
Inputs: head and wrist RGB, joints, the instruction, robot / camera / table calibration, SAM 3, monocular depth (the holder's coarse
height before the wrist looks at it). No asset, mesh or layout fact."""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib, objects as O, seg as SG, skills as S
from ..cameras import robot_mask
from ..ground import script
from ..motion import Grip, Hold, JointMove, Path, safe_joint_move
from . import _insert_tubes_act as A
from . import _insert_tubes_look as LK

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
# common words (language, not scene knowledge): a "tube" that goes into a rack is a test tube
KINDS = {"tube": ("test tube", "tube")}
# [src:rl] let go when the tip is this far below the plate (the body is then in the hole and falls straight): development runs with
# one value per episode (5-40 mm, 39 episodes, every tube in at every value), the middle of the explored range (fix_o2 STATUS)
DEPTH = 0.0225
RELOOK = 10  # [src:hand-set] control steps before a head look that found nothing (or no depth map) is done again
RACK_MARGIN = 0.02  # [src:hand-set] the holder's coarse obstacle reaches this much above its monocular top (that runs a little low)
SAME_PLACE = 0.03  # [src:hand-set] the end check: a lying thing this close to where the first look saw another rod-like thing was there all along


def _singular(word):
    w = word.lower().strip()
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def _prompts(obj, dst):
    noun = _singular(obj.split()[-1])
    things = list(KINDS.get(noun, (" ".join(obj.split()[:-1] + [noun]),)))
    if noun not in things:
        things.append(noun)
    holder = [f"{things[0]} {dst}", f"{noun} {dst}", dst]
    return things, list(dict.fromkeys(holder))


# ------------------------------------------------------------------------------------------------ perception jobs (worker threads)


def _head_job(cam, rgb, rmask, things, holder, n_want, extras=False):
    """Head image: the holder's mask and the lying tubes (the n_want best). extras: also the other rod-like things it sees (the first
    look keeps them: a lying thing at one of their places at the end was there from the start, not a tube of the instruction's)."""
    seg = SG.segmenter()
    texts = list(things) + ["cap"] + list(holder)
    res = seg.many(rgb, texts, 0.1, 30)
    rack = None
    for t in holder:
        sc, ms = res[t]
        for s, m in zip(sc, ms):
            m = m & ~rmask
            if m.sum() >= 400 and (rack is None or s > rack[0]):
                rack = (float(s), m, t)
    cands = []
    for pi, t in enumerate(things):
        sc, ms = res[t]
        for s, m in zip(sc, ms):
            m = m & ~rmask
            if m.sum() < 60 or m.sum() > 30000:
                continue
            if rack is not None and (m & rack[1]).sum() > 0.5 * m.sum():
                continue
            cands.append((float(s) * (1.0 if pi == 0 else 0.8), m, t))
    cands = SG.dedup(sorted(cands, key=lambda c: -c[0]), overlap=0.5)
    caps = [m & ~rmask for s, m in zip(*res["cap"]) if s > 0.25]
    cap_of = LK.assign_caps([c[1] for c in cands], caps)
    rods, others = [], []
    for (s, m, t), cm in zip(cands, cap_of):
        rd = LK.lying_rod(cam, m, cm, score=s)
        if rd is None or not (0.004 < rd.r < 0.04) or rd.length < 5.0 * rd.r or rd.length > 0.4:
            continue
        rd.info["prompt"] = t
        if s < 0.25 and len(rods) >= n_want:
            others.append(rd)
            continue
        rods.append(rd)
    if extras:
        return rods[:n_want], rack, rods[n_want:] + others
    return rods[:n_want], rack


def _rack_job(head, head_rgb, head_rack, top_cam, top_rgb, holder, self_mask, coarse_pts, z_guess):
    """The holder's plate, holes and height from the head view and a wrist view from above. From straight above a rack is a plate with
    holes (SAM 3 does not call it a rack from there): the holder's own prompts plus those words; the mask kept is the one inside the
    head mask's viewing cone (coarse_pts projected into this view); without one, that projected region itself."""
    import cv2

    seg = SG.segmenter()
    region = O.cone_region(top_cam, coarse_pts, top_rgb.shape, dilate=6) & ~self_mask
    texts = list(holder) + ["plate with holes", "perforated plate"]
    res = seg.many(top_rgb, texts, 0.1, 200)
    best = None
    for t in texts:
        sc, ms = res[t]
        for s, m in zip(sc, ms):
            m = m & ~self_mask
            a = int(m.sum())
            if a < 2000:
                continue
            inside = float((m & region).sum()) / a
            if inside < 0.6:
                continue
            key = float(s) + inside
            if best is None or key > best[0]:
                best = (key, m, t, float(s))
    if best is None:
        if region.sum() < 2000:
            return None
        best = (0.0, region, "head cone", 0.0)
    _, m_top, prompt, score = best
    reg_top = cv2.dilate(m_top.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~self_mask
    plate_top, ref, _ = LK.plate_with_holes(top_cam, top_rgb, reg_top, z_guess, mask=m_top & ~self_mask)
    if plate_top is None:
        return None
    reg_head = cv2.dilate(head_rack.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    plate_head = LK.plate_mask(head_rgb, ref, reg_head, close=0)
    z, iou, curve = LK.plate_height([(top_cam, plate_top), (head, plate_head)])
    if z is None:
        return None
    hs = LK.holes(top_cam, plate_top, z)
    c, yaw, lo, sh = LK.plate_axes(top_cam, plate_top, z)
    edge = plate_top & ~cv2.erode((~self_mask).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)  # plate pixels next to the hand
    truncated = bool(plate_top[:3].any() or plate_top[-3:].any() or plate_top[:, :3].any() or plate_top[:, -3:].any() or edge.sum() > 50)
    return {"z": z, "iou": iou, "holes": hs, "centre": c, "yaw": yaw, "long": lo, "short": sh, "ref": ref, "prompt": prompt, "score": score,
            "plate_px": int(plate_top.sum()), "head_px": int(plate_head.sum()), "truncated": truncated}


# ------------------------------------------------------------------------------------------------ the script


@script(r"insert the (?P<count>\w+) (?P<obj>.+?) into the (?P<dst>.+?) one by one")
def insert_one_by_one(ctx, count, obj, dst):
    n_want = NUMBERS.get(count.lower(), None) or (int(count) if count.isdigit() else 3)
    things, holder = _prompts(obj, dst)
    while True:
        yield from S.observe_pose(ctx)
        yield from S.scene(ctx)  # monocular depth: the holder's coarse height before a wrist camera looks at it
        rgb = ctx.rgb("cam_head").copy()
        rmask = robot_mask(ctx.head, ctx.arms, ctx.q)
        rods, rack, others = yield from ctx.call(_head_job, ctx.head, rgb, rmask, things, holder, n_want, True)
        depth = ctx.mem.get("depth_head")
        if rack is not None and rods and depth is not None:
            break
        ctx.note("looking again", "holder" if rack is None else "tubes" if not rods else "depth")
        yield from ctx.steps(RELOOK)
    ctx.note("seen", [(rd.info.get("prompt"), round(rd.score, 2), np.round(rd.centre, 3).tolist(), round(1000 * rd.r, 1), rd.by,
                       round(math.degrees(math.atan2(rd.d[1], rd.d[0])), 0)) for rd in rods], "holder", None if rack is None else (rack[2], round(rack[0], 2)))
    if ctx.shell.hook:  # development records: the simulator's pose of the nearest tube is logged beside each estimate
        for rd in rods:
            ctx.note("tip_belief", np.round(rd.tip, 4).tolist())
            ctx.shell.hook("pose", ctx, {"c": rd.tip, "what": "tip"})
    ctx.mem.update(rods=rods, head_rgb=rgb, rack_head=rack[1], holder=holder, done=[], plan=None, used=[],
                   others0=[np.asarray(rd.centre, dtype=np.float64) for rd in others])
    ctx.note("other rod-like things at the start", [np.round(c, 3).tolist() for c in ctx.mem["others0"]])
    # the holder's coarse top: the highest of its head mask's points in the monocular depth map (rescaled to the table)
    vs, us = np.nonzero(rack[1])
    Q = ctx.head.backproject(depth[vs, us], us + 0.5, vs + 0.5)
    rack_top = float(np.percentile(Q[np.isfinite(Q).all(1), 2], 97))
    ctx.mem["rack_top0"] = rack_top
    ctx.note("holder coarse top", round(rack_top - TZ, 4))
    rack_xy = np.nanmedian(ctx.head.mask_points_on_plane(rack[1], rack_top), 0)[:2]
    ctx.mem["rack_xy0"] = rack_xy
    ctx.mem["rack_coarse"] = O.from_head(ctx.head, rack[1], height=max(0.005, rack_top - TZ + RACK_MARGIN), res=0.006).points
    # who takes which: each hand the tubes on its side of the holder; a hand with nothing to take looks at the holder first
    left = [k for k, rd in enumerate(rods) if rd.centre[0] < rack_xy[0]]
    right = [k for k, rd in enumerate(rods) if rd.centre[0] >= rack_xy[0]]
    if not left and len(right) > 1:  # the hand on the empty side takes the tube nearest to it if it reaches it
        k = min(right, key=lambda k: rods[k].centre[0])
        if (yield from _reaches(ctx, 0, rods[k])):
            right.remove(k)
            left.append(k)
    if not right and len(left) > 1:
        k = max(left, key=lambda k: rods[k].centre[0])
        if (yield from _reaches(ctx, 1, rods[k])):
            left.remove(k)
            right.append(k)
    looker = 0 if len(left) < len(right) else 1
    ctx.mem["shares"] = {0: left, 1: right}
    ctx.note("shares", {"left": left, "right": right, "looker": looker})
    jobs = [_hand(ctx, 0, left, looker == 0), _hand(ctx, 1, right, looker == 1)]
    yield from ctx.parallel(*jobs)
    ctx.result["inserted"] = len(ctx.mem["done"])

    # the end: no tube lying on the table any more (head camera, both hands at the observation pose) -> both hands home
    def check(c):
        loose = yield from _loose(c, things, holder, n_want)
        return (not loose), loose

    def repair(c, loose):
        did = yield from _repair(c, loose)
        return did

    yield from S.work_until_done(ctx, check, repair)


def _line(ctx, arm, p0, p1, R0, grip, R1=None, v=0.012, v_end=None, end_len=0.015, lim=0.08, eased=False, cap=10, what="line", settle_tol=0.012):
    """A straight Cartesian move planned in a worker thread (the arm holds still meanwhile). -> (motion, ok)."""
    traj, ok = yield from ctx.call(A.line_traj, ctx.arms, arm, ctx.q[arm].clone(), p0, p1, R0, R1, v, v_end, end_len, lim, eased, 6, pool="cpu")
    return Path(traj, grip, settle_tol=settle_tol, cap=cap, what=what), ok


def _stopped_below(ctx, arm, gap=0.006, still=0.001, n=2):
    """until() for a downward move: true once the hand has stopped going down (less than `still` per step, n steps running) while its
    command is more than `gap` lower: something below holds it (plain tracking lag keeps the hand moving)."""
    st = {"z": None, "k": 0}

    def check():
        pm, _ = ctx.arms.fk(arm, ctx.q[arm])
        z = float(pm[2])
        lag = A.lag_z(ctx.arms, arm, ctx.tq[arm], ctx.q[arm])
        moving = st["z"] is not None and st["z"] - z > still
        st["k"] = st["k"] + 1 if (st["z"] is not None and not moving and lag > gap) else 0
        st["z"] = z
        return "blocked" if st["k"] >= n else None

    return check


def _here(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64), R


def _reaches(ctx, arm, rod):
    g = yield from ctx.call(A.plan_grasp, ctx.arms, arm, rod, ctx.q[arm].clone(), None, pool="cpu")
    return g is not None


def _rack_obstacles(ctx):
    rk = ctx.mem.get("rack")
    if not rk:  # before the look from above: the head mask's viewing cone cut at a generous height
        P = ctx.mem["rack_coarse"]
        return P[:: max(1, len(P) // 1500)]
    return A.box_points(rk["centre"], rk["yaw"], rk["long"] + 0.006, rk["short"] + 0.006, TZ + 0.005, rk["z"], step=0.006)


def _look_at_rack(ctx, arm):
    """Wrist camera straight down over the holder; plate, holes, height. If the plate runs out of the picture (or into the hand),
    look once more from higher up, centred on what was seen, and keep the view that shows more holes."""
    rk = yield from _rack_look_once(ctx, arm, ctx.mem["rack_xy0"], (0.30, 0.27, 0.34, 0.24))
    if rk is not None and not rk["truncated"]:
        return rk
    c1 = ctx.mem["rack_xy0"] if rk is None else rk["centre"]
    ctx.note("rack look: plate not all in view, looking again", np.round(c1, 3).tolist())
    rk2 = yield from _rack_look_once(ctx, arm, c1, (0.36, 0.40, 0.33))
    if rk is None or (rk2 is not None and (len(rk2["holes"]), not rk2["truncated"]) > (len(rk["holes"]), not rk["truncated"])):
        return rk2
    return rk


def _rack_look_once(ctx, arm, c0, heights):
    target = np.array([c0[0], c0[1], ctx.mem["rack_top0"]])
    obst = np.concatenate([_rack_obstacles(ctx), A.rod_obstacle_points(ctx.mem["rods"])])
    side = -1.0 if arm == 0 else 1.0
    plan = yield from ctx.call(ctx.rig.plan_top_look, arm, target, ctx.q[arm].clone(), heights,
                               ((0.0, 0.0), (0.0, -0.04), (0.03 * side, -0.03)), obst, pool="cpu")
    if plan is None:
        ctx.note("rack look: no pose")
        return None
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], 1.0, via=ctx.shell.q_wide[arm], v=0.15, tol=0.012, cap=45, what="rack_look")}, "rack_look")
    yield from ctx.steps(2)
    rgb = ctx.rgb(WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    rk = yield from ctx.call(_rack_job, ctx.head, ctx.mem["head_rgb"], ctx.mem["rack_head"], cam, rgb, ctx.mem["holder"], S.wrist_self_mask(ctx, arm),
                             ctx.mem["rack_coarse"], ctx.mem["rack_top0"])
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "rack", "arm": arm})
    if rk is None:
        ctx.note("rack look: nothing")
        return None
    ctx.note("rack", {"z": round(rk["z"] - TZ, 4), "iou": round(rk["iou"], 3), "truncated": rk["truncated"], "centre": np.round(rk["centre"], 4).tolist(), "yaw_deg": round(math.degrees(rk["yaw"]), 1),
                      "size": [round(rk["long"], 3), round(rk["short"], 3)], "holes": [(np.round(h.xy, 4).tolist(), round(1000 * h.radius, 1)) for h in rk["holes"]]})
    return rk


def _make_plan(ctx, rk):
    """Holes for the tubes and the heading the hands come in with (across the holder, away from the robot)."""
    rods = ctx.mem["rods"]
    r_rod = float(np.median([rd.r for rd in rods]))
    yaw = rk["yaw"]
    n = np.array([-math.sin(yaw), math.cos(yaw)])
    if n[1] < 0:
        n = -n
    psi = math.atan2(n[1], n[0])
    spacing = _spacing(r_rod)
    chosen = LK.choose_holes(rk["holes"], len(rods), r_rod, n, spacing=spacing)
    e = np.array([math.cos(yaw), math.sin(yaw)])
    if e[0] < 0:
        e = -e
    chosen.sort(key=lambda h: float(h.xy @ e))
    # the left hand takes as many holes from the left end as it has tubes, the right hand the rest; each hand fills its holes from the
    # inside out, so it never carries a tube over one it already put in (they stand ~6 cm above the plate)
    n_left = len(ctx.mem["shares"][0])
    left, right = chosen[:n_left], chosen[n_left:]
    queues = {0: list(reversed(left)), 1: list(right)}
    ctx.note("plan", {"psi_deg": round(math.degrees(psi), 1), "holes": [np.round(h.xy, 4).tolist() for h in chosen], "left": len(left), "right": len(right),
                      "r_rod_mm": round(1000 * r_rod, 1)})
    return {"psi": psi, "queues": queues, "e": e}


def _spacing(r_rod):
    """Two tubes side by side need room for the fingers between them: each finger is FINGER_THICK thick and grips at the tube's surface."""
    return 2.0 * (r_rod + calib.FINGER_THICK) + 0.012


def _next_hole(ctx, arm):
    """The next hole for this hand: its own queue; if that is empty (it took over a tube), the other hand's farthest one."""
    q = ctx.mem["plan"]["queues"]
    if q[arm]:
        return q[arm].pop(0)
    if q[1 - arm]:
        return q[1 - arm].pop(-1)
    return None


def _hand(ctx, arm, share, look_first):
    """One hand's work (runs beside the other hand's in ctx.parallel; commands only this arm)."""
    if look_first:
        yield from S.claim(ctx, arm, "holder")
        rk = yield from _look_at_rack(ctx, arm)
        if rk:
            ctx.mem["plan"] = _make_plan(ctx, rk)  # before the holder is announced: the other hand reads both together
        ctx.mem["rack"] = rk if rk is not None else False
        yield from S.retreat(ctx, arm)
        ctx.ws.release(arm, "holder")
    for k in share:
        rod = ctx.mem["rods"][k]
        taken = yield from _take(ctx, arm, k, rod)
        if taken is None:
            continue
        yield from S.wait_until(ctx, lambda: ctx.mem.get("rack") is not None, max_steps=200)
        if not ctx.mem.get("rack"):
            ctx.note("no holder estimate")
            break
        hole = _next_hole(ctx, arm)
        if hole is None:
            ctx.note("no hole left")
            break
        ok = yield from _insert(ctx, arm, taken, hole)
        if ok:
            ctx.mem["done"].append(k)
    yield from S.retreat(ctx, arm)
    return None


def _outside_plate(xy, rk, margin=0.02):
    e = np.array([math.cos(rk["yaw"]), math.sin(rk["yaw"])])
    n = np.array([-e[1], e[0]])
    d = np.asarray(xy) - np.asarray(rk["centre"])
    return abs(float(d @ e)) > 0.5 * rk["long"] + margin or abs(float(d @ n)) > 0.5 * rk["short"] + margin


def _loose(ctx, things, holder, n_want):
    """The end check: tubes still lying on the table, outside the holder's plate and not standing in a hole a tube went into (head
    image, both hands at the observation pose). -> [Rod] ([] = none)."""
    rk = ctx.mem.get("rack")
    if not rk or ctx.mem.get("plan") is None:
        return []  # without the holder's plate nothing can be judged or done
    yield from S.observe_pose(ctx)
    rgb = ctx.rgb("cam_head").copy()
    rmask = robot_mask(ctx.head, ctx.arms, ctx.q)
    rods, _ = yield from ctx.call(_head_job, ctx.head, rgb, rmask, things, holder, n_want)
    # a tube standing in a hole we used also shows as a long mask reaching behind the holder: not one to take
    standing = []
    for u in ctx.mem["used"]:
        seg_pts = np.array([[u[0], u[1], rk["z"] + h] for h in np.linspace(0.0, 0.06, 7)])
        uu, vv, dd = ctx.head.project(seg_pts)
        standing.append((np.clip(uu.astype(int), 0, rgb.shape[1] - 1), np.clip(vv.astype(int), 0, rgb.shape[0] - 1)))
    def in_hole(rd):
        return any(rd.mask[vv, uu].mean() > 0.5 for uu, vv in standing)
    def there_at_start(rd):  # where a rod-like thing the first look saw (and the script never took) lay
        return any(float(np.linalg.norm(np.asarray(rd.centre, dtype=np.float64) - c)) < SAME_PLACE for c in ctx.mem.get("others0", []))
    loose = [rd for rd in rods if _outside_plate(rd.centre, rk) and not in_hole(rd) and not there_at_start(rd)]
    ctx.note("end check: seen", len(rods), "lying", [np.round(rd.centre, 3).tolist() for rd in loose])
    ctx.mem["rods"] = rods
    return loose


def _repair(ctx, loose):
    """Tubes the end check saw lying on the table are taken and put into holes no tube is in or next to. -> False when none could be."""
    rk = ctx.mem.get("rack")
    rods = ctx.mem["rods"]
    if not loose:
        return False
    r_rod = float(np.median([rd.r for rd in loose]))
    used = list(ctx.mem["used"])
    sp = _spacing(r_rod)
    free = [h for h in rk["holes"] if h.radius >= r_rod - 0.0008 and all(np.linalg.norm(h.xy - u) >= sp for u in used)]
    did = False
    for rd in loose:
        if not free:
            break
        arm = 0 if rd.centre[0] < rk["centre"][0] else 1
        k = next(i for i, r in enumerate(rods) if r is rd)
        taken = yield from _take(ctx, arm, k, rd)
        if taken is None:
            yield from S.retreat(ctx, arm)
            continue
        hole = min(free, key=lambda h: float(np.linalg.norm(h.xy - rd.centre)))
        free = [h for h in free if np.linalg.norm(h.xy - hole.xy) >= sp]
        ok = yield from _insert(ctx, arm, taken, hole)
        did |= ok
        yield from S.retreat(ctx, arm)
    return did


def _take(ctx, arm, k, rod, tries=2):
    """Take the rod from above and lift it a little. If the fingers close on clearly less than the rod's width (they caught it off its
    axis), let go and try the next grasp place once. -> A.Taken or None."""
    obst = np.concatenate([_rack_obstacles(ctx), A.rod_obstacle_points(ctx.mem["rods"], skip=k)])
    tried = []
    for attempt in range(tries):
        g = yield from ctx.call(A.plan_grasp, ctx.arms, arm, rod, ctx.q[arm].clone(), obst, skip=tuple(tried), pool="cpu")
        if g is None:
            ctx.note("take: no grasp", k)
            return None
        tried.append((g["frac"], round(g["half"], 4)))
        ctx.note("take", k, {"arm": arm, "p": np.round(g["p"], 4).tolist(), "s": round(g["s"], 4), "frac": g["frac"], "half": round(g["half"], 4), "try": attempt})
        oc = calib.open_cmd(g["half"])
        p, R = g["p"], g["R"]
        yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], g["q_hover"], oc, via=ctx.shell.q_wide[arm], v=0.15, tol=0.02, cap=60, what="to_hover")},
                           "to_hover")
        m, ok = yield from _line(ctx, arm, _here(ctx, arm)[0], p, R, oc, v=0.014, v_end=0.006, end_len=0.02, lim=0.08, what="down")
        if not ok:
            m = JointMove(g["q"], oc, v=0.06, tol=0.01, cap=30, what="down_joint")
        yield from ctx.run({arm: m}, "down")
        yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
        yield from ctx.run({arm: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
        reading = float(ctx.grip[arm])
        gap = calib.gap_of_reading(reading)
        pm, _ = _here(ctx, arm)
        # the rods are one kind: their width is the median of the head estimates (one estimate alone is off by up to 1.3 mm). Fingers
        # that close on clearly less (a chord: caught off the axis, the grip then slips or the rod hangs off) let go and try elsewhere
        r_kind = float(np.median([rd.r for rd in ctx.mem["rods"]]))
        if gap < 0.93 * 2.0 * r_kind:
            ctx.note("take: not across the axis" if gap >= 0.8 * r_kind else "take: missed", k, round(reading, 3), round(1000 * gap, 1))
            yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
            m, _ = yield from _line(ctx, arm, pm, pm + [0, 0, 0.06], R, 1.0, v=0.015, what="up")
            yield from ctx.run({arm: m}, "up")
            continue
        r = 0.5 * gap
        delta = float(pm[2] - (TZ + r))  # the rod's axis lies `delta` below the TCP, i.e. along the downward approach
        t = A.Taken(arm, rod, g["s"], delta, r, reading, R, {"tcp": pm})
        ref = reading
        up = pm + np.array([0.0, 0.0, 0.07])
        m, _ = yield from _line(ctx, arm, pm, up, R, 0.0, v=0.012, what="lift")
        why = yield from ctx.run({arm: m}, "lift", until=lambda: "slipped" if float(ctx.grip[arm]) < 0.5 * ref else None)
        if why:
            ctx.note("take: slipped", k)
            yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
            return None
        ctx.note("taken", k, {"reading": round(reading, 3), "r_mm": round(1000 * r, 1), "delta_mm": round(1000 * delta, 1)})
        return t
    return None


def _insert(ctx, arm, t, hole):
    """Turn the tube upright and bring it over the hole (straight there if the holder is free, else via a waiting place beside it),
    lower it through the hole, let go, back the hand out and up."""
    rk, plan = ctx.mem["rack"], ctx.mem["plan"]
    psi = plan["psi"]
    Rf = A.level_rotation(psi)
    Rn = Rf.numpy().astype(np.float64)
    z_top = rk["z"]
    # the tubes already in were let go with their tip DEPTH below the plate and only fell further: they stand at most a tube length
    # minus DEPTH above it. Come in over the hole with the tip higher than that.
    depth = DEPTH
    tip_safe = np.r_[hole.xy, z_top + t.rod.length - depth + 0.01]
    p_safe = t.tcp_for_tip(tip_safe, Rn)
    free = ctx.ws.claim(arm, "holder") and S.other_far(ctx, arm, hole.xy, 0.24)
    if not free:
        ctx.ws.release(arm, "holder")
        side = -1.0 if arm == 0 else 1.0
        wait_xy = np.array(rk["centre"]) + side * plan["e"] * (0.5 * rk["long"] + 0.17) - 0.03 * np.array([math.cos(psi), math.sin(psi)])
        p_wait = t.tcp_for_tip(np.r_[wait_xy, tip_safe[2]], Rn)
        p0, R0 = _here(ctx, arm)
        m, ok = yield from _line(ctx, arm, p0, p_wait, R0, 0.0, R1=Rf, v=0.018, lim=0.08, eased=True, what="upright")
        if not ok:
            q, ok = ctx.arms.solve(arm, tuple(p_wait), Rf, ctx.q[arm], seeds=24, iters=60)
            if not ok:
                ctx.note("insert: no waiting pose")
                return False
            m = JointMove(q, 0.0, v=0.06, tol=0.015, cap=80, what="upright_joint")
        yield from ctx.run({arm: m}, "upright")
        yield from S.claim(ctx, arm, "holder")  # one tube at a time over the holder
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, hole.xy, 0.24), max_steps=120)
    p0, R0 = _here(ctx, arm)
    m, ok = yield from _line(ctx, arm, p0, p_safe, R0, 0.0, R1=Rf, v=0.018, lim=0.08, eased=True, what="over_hole")
    if not ok:
        q, ok = ctx.arms.solve(arm, tuple(p_safe), Rf, ctx.q[arm], seeds=24, iters=60)
        if not ok:
            ctx.note("insert: no pose over the hole")
            ctx.ws.release(arm, "holder")
            return False
        m = JointMove(q, 0.0, v=0.06, tol=0.012, cap=80, what="over_hole_joint")
    yield from ctx.run({arm: m}, "over_hole")
    yield from ctx.steps(1)
    if ctx.shell.hook:
        pn, Rm = ctx.arms.fk(arm, ctx.q[arm])
        tb = t.tip_of(pn.numpy(), Rm.numpy())
        ctx.note("tip_belief", np.round(tb[:2], 4).tolist(), "hole", np.round(hole.xy, 4).tolist())
        ctx.shell.hook("pose", ctx, {"c": tb[:2], "what": "tip_over_hole"})
    tip_low = np.r_[hole.xy, z_top - depth]
    p_low = t.tcp_for_tip(tip_low, Rn)
    why = None
    for attempt in range(2):
        v, v_end = (0.012, 0.005) if attempt == 0 else (0.004, 0.004)
        m, _ = yield from _line(ctx, arm, _here(ctx, arm)[0], p_low, Rf, 0.0, v=v, v_end=v_end, end_len=0.04, lim=0.05, what="lower")
        why = yield from ctx.run({arm: m}, "lower", until=_stopped_below(ctx, arm))
        pl, _ = _here(ctx, arm)
        tip_now = t.tip_of(pl, Rn)
        ctx.note("lowered", {"why": why, "tip_below_top_mm": round(1000 * (z_top - tip_now[2]), 1), "try": attempt})
        if why is None or tip_now[2] < z_top - 0.005:
            break
        # stopped with the tip still above the plate: back up a little and come down again slowly
        m, _ = yield from _line(ctx, arm, pl, pl + np.array([0.0, 0.0, 0.015]), Rf, 0.0, v=0.008, lim=0.05, what="up_again")
        yield from ctx.run({arm: m}, "up_again")
    ctx.mem.setdefault("used", []).append(np.array(hole.xy))
    yield from ctx.run({arm: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="let_go")}, "let_go")
    yield from ctx.steps(2)
    back = pl - 0.07 * Rn[:, 0] + np.array([0.0, 0.0, 0.06])  # out and up: clear of the tubes standing in the holder
    m, _ = yield from _line(ctx, arm, pl, back, Rf, 1.0, v=0.015, lim=0.08, what="back_out")
    yield from ctx.run({arm: m}, "back_out")
    ctx.ws.release(arm, "holder")
    return True
