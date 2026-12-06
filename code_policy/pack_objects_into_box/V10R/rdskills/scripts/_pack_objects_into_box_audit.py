"""(o_pack) Once nothing is left outside the box: the box's contents seen from straight above with one wrist camera, and a thing that
lies in the box turned the wrong way (its long axis across the box, or its front towards the other end) laid again, in its place.

Why: in V9R's held-out episodes and on new development layouts, the commonest end that is not a finished box is three things right
and one in the box turned wrong (front reversed or lying across): 7 of 30 development episodes ended
so, and the script's own receipt check never named the wrong one (its two-view receipts came out 'unseen' in 1063 of 1105 looks).
One top view of the whole box shows every thing in it at once: each thing's mask (SAM 3, the recognized kind words) projected onto the
plane at half its measured height gives its long axis; its front comes from the same evidence the first look used (the kind's part
words, or the wider / narrower end of its outline), now with the thing lying still in the box.
Only what this look itself shows sends a hand back in: a thing whose long axis is off the box's, or whose front votes clearly point
the other way. Nothing here reads how long the episode has run."""

import dataclasses
import math

import numpy as np

from .. import fronts, skills as S, seg as SG
from ..hull import rect_of
from ..motion import JointMove, safe_joint_move
from . import _pack_objects_into_box_lib as P

TZ = P.TZ
# [src:hand-set] a thing whose long axis is this far from the box's (top view) is laid again; half of the 70 deg between lengthwise
# and across
AXIS_OFF = math.radians(35.0)
# [src:hand-set] a part vote (fronts._parts_job: score x tanh(offset / 1.5 cm) summed over parts) at least this strong against the
# thing's present front turns it; one clear part mask at its end gives about 0.6-0.9
FRONT_VOTE = 0.6
# [src:hand-set] end widths (18 % ends of the outline) that differ by at least this much decide 'wide' / 'narrow' fronts here
WIDTH_DIFF = 0.004
# [src:hand-set] at most this many re-layings of one kind, and of all (each costs a whole pick-and-place)
PER_KIND, TOTAL = 2, 3
LOOK_HEIGHTS = (0.30, 0.34, 0.26, 0.38)  # [src:hand-set] camera above the box's wall top: the whole measured box in view


class Bag:
    """A plain record (attribute access)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _frame(box, xy):
    return box.frame(np.asarray(xy, dtype=np.float64))


def _contents_job(rgb, cam, own, kinds, heights, rules, box_c, box_yaw, s_lim, t_lim):
    """CPU/GPU job on the top image: per kind word the best mask whose centre lies in the box; its centre, long axis, end widths and
    part vote. -> {kind: dict}"""
    seg = SG.segmenter()
    res = seg.many(rgb, list(kinds), 0.3, 30)
    co, si = math.cos(box_yaw), math.sin(box_yaw)
    out = {}
    for kind in kinds:
        scores, masks = res[kind]
        best = None
        for sc, m in zip(scores, masks):
            m = m & ~own
            if m.sum() < 150:  # [src:hand-set] a thing in the box seen from ~30 cm covers thousands of pixels
                continue
            z = TZ + 0.5 * float(heights.get(kind, 0.03))
            Q = cam.mask_points_on_plane(m, z)
            Q = Q[np.isfinite(Q).all(1)]
            if len(Q) < 50:
                continue
            c = Q[:, :2].mean(0)
            d = c - np.asarray(box_c)
            s, t = d[0] * co + d[1] * si, -d[0] * si + d[1] * co
            if abs(s) > s_lim or abs(t) > t_lim:
                continue
            if best is None or float(sc) > best[0]:
                best = (float(sc), m, Q, c, z)
        if best is None:
            continue
        sc, m, Q, c, z = best
        (cx, cy), (L, _W), yaw = rect_of(Q[:, :2])
        c = np.array([cx, cy])
        ws = end_widths(Q[:, :2] - c, yaw)
        info = {"score": round(sc, 3), "xy": c.tolist(), "yaw": float(yaw), "L": float(L), "w": ws, "px": int(m.sum())}
        parts = fronts.PARTS.get(kind)
        if parts:
            pv, det = fronts._parts_job(rgb, cam, m, c, yaw, z, parts)
            info.update(pvote=float(pv), parts=det)
        out[kind] = info
    return out


def end_widths(dxy, yaw):
    """Widths (m) of the two end 18 % of a footprint (points relative to its centre) along its long side: (-u end, +u end)."""
    u = np.array([math.cos(yaw), math.sin(yaw)])
    uu, vv = dxy @ u, dxy @ np.array([-u[1], u[0]])
    lo, hi = np.percentile(uu, 1), np.percentile(uu, 99)
    L = hi - lo
    ws = []
    for sel in (uu < lo + 0.18 * L, uu > hi - 0.18 * L):
        ws.append(float(np.percentile(vv[sel], 92) - np.percentile(vv[sel], 8)) if sel.sum() > 5 else float("nan"))
    return ws


def _front_dir(info, rule):
    """The thing's front direction (rad) from this look, and how sure: (dir or None, strength)."""
    yaw = info["yaw"]
    pv = info.get("pvote")
    if pv is not None and abs(pv) >= FRONT_VOTE:
        return (yaw if pv > 0 else yaw + math.pi), abs(pv)
    w0, w1 = info["w"]
    if rule in ("wide", "narrow") and np.isfinite(w0) and np.isfinite(w1) and abs(w1 - w0) >= WIDTH_DIFF:
        plus = (w1 > w0) == (rule == "wide")
        return (yaw if plus else yaw + math.pi), abs(w1 - w0) / WIDTH_DIFF
    return None, 0.0


def audit(ctx, box, want, kinds_est):
    """One top look over the box from the hand nearer it. kinds_est: {kind word: Estimate measured before it went in}.
    -> list of (kind, info, axis_off rad, front_dir or None, reason) for things to lay again, worst first; [] when nothing is wrong;
    None when no look could be taken."""
    target = np.r_[box.centre[0], box.centre[1], TZ + float(box.wall_h)]
    walls = box.wall_points()
    order = (1, 0) if float(box.centre[0]) > 0 else (0, 1)
    plan = None
    for a in order:
        plan = ctx.rig.plan_top_look(a, target, ctx.q[a], heights=LOOK_HEIGHTS, obstacles=walls)
        if plan is not None:
            break
    if plan is None:
        ctx.note("audit: no top view")
        return None
    a = plan["arm"]
    start = ctx.q[a].clone()
    yield from ctx.run({a: safe_joint_move(ctx.arms, a, ctx.q[a], plan["q"], 1.0, via=ctx.shell.q_wide[a], v=0.16, tol=0.015, cap=60,
                                           what="audit_view", obstacles=walls)}, "audit_view")
    q0 = ctx.q[a].clone()
    yield from ctx.steps(2)
    still = float((ctx.q[a] - q0).abs().max()) <= 0.01
    rgb = ctx.rgb(S.WR[a]).copy()
    cam = ctx.wrist_cam(a)
    own = S.wrist_self_mask(ctx, a)
    yield from ctx.run({a: JointMove(start, 1.0, v=0.16, tol=0.02, cap=60, what="audit_back")}, "audit_back")
    if not still:
        ctx.note("audit: camera moving")
        return None
    heights = {k: float(e.height) for k, e in kinds_est.items()}
    rules = {k: fronts.FRONT_RULES.get(k) for k in kinds_est}
    # [src:measured] a thing's centre within the box's measured inner half sizes (and 2 cm: centres of things leaning on a wall)
    res = yield from ctx.call(_contents_job, rgb, cam, own, list(kinds_est), heights, rules, np.asarray(box.centre, dtype=np.float64), float(box.yaw),
                              float(box.s_in) + 0.02, float(box.t_in) + 0.02)
    goal = _goal(box, want)
    bad = []
    for kind, info in res.items():
        off = abs(P.wrap(2.0 * (info["yaw"] - float(box.yaw)))) / 2.0  # angle between the two axes, 0..90 deg
        fdir, strength = _front_dir(info, rules.get(kind))
        reason = None
        if off > AXIS_OFF:
            reason = "across"
        elif fdir is not None and math.cos(fdir - goal) < -0.5:
            reason = "front reversed"
        ctx.note("audit", kind, {"axis_off_deg": round(math.degrees(off), 1), "front_deg": None if fdir is None else round(math.degrees(P.wrap(fdir)), 1),
                                 "strength": round(float(strength), 2), "w": [round(x, 4) for x in info["w"]], "pvote": info.get("pvote"),
                                 "px": info["px"], "reason": reason})
        if reason:
            bad.append((kind, info, off, fdir, reason))
    missing = [k for k in kinds_est if k not in res]
    if missing:
        ctx.note("audit: not seen in the box", missing)
    bad.sort(key=lambda b: (b[4] != "across", -b[2]))
    return bad


def _goal(box, want):
    a, b = float(box.yaw), float(box.yaw) + math.pi
    return a if abs(P.wrap(a - want)) <= abs(P.wrap(b - want)) else P.wrap(b)


def relay_again(ctx, bad, box, want, kinds_est, receipts, M):
    """Lay the first thing of `bad` again: its measured shape moved to where the top look sees it, a grasp on it, the usual carry with
    the turn that puts its front (this look's, else its first look's turned with it) towards the instruction's side, into the best free
    place of the box. M: the main script module (its _spec / _grasps / _arm_order / _moved_est / _away). -> True when it was put in."""
    kind, info, off, fdir, reason = bad
    est0 = kinds_est[kind]
    yaw = float(info["yaw"])
    turn = P.wrap(yaw - float(est0.yaw))
    if abs(turn) > math.pi / 2:  # the smaller turn that lays the measured shape on the seen axis ...
        turn = P.wrap(turn + math.pi)
    # ... unless its wider end then lies where the seen outline's narrower end is (both ends clearly different)
    pts = np.asarray(est0.points, dtype=np.float64)
    ew = end_widths(pts[:, :2] - np.asarray(est0.centre, dtype=np.float64), float(est0.yaw))
    sw = info["w"]
    if all(np.isfinite(x) for x in list(ew) + list(sw)) and abs(ew[1] - ew[0]) >= WIDTH_DIFF and abs(sw[1] - sw[0]) >= WIDTH_DIFF:
        # est's +u end goes to direction est.yaw + turn; the seen +u end is direction yaw
        same_dir = math.cos(P.wrap(float(est0.yaw) + turn - yaw)) > 0
        if ((ew[1] > ew[0]) == (sw[1] > sw[0])) != same_dir:
            turn = P.wrap(turn + math.pi)
    xy = np.asarray(info["xy"], dtype=np.float64)
    current = M._moved_est(est0, xy, turn)
    rec = next((r for r in reversed(receipts) if r["kind"] == kind), None)
    others = [f for f in box.contents if rec is None or f is not rec["foot"]]
    geometry = dataclasses.replace(box, contents=others)
    s, t = (float(v) for v in _frame(box, xy))
    L, W, H = float(est0.size[0]), float(est0.size[1]), float(est0.height)
    support = float(P.landing(geometry, s - 0.5 * L, s + 0.5 * L, t - 0.5 * W, t + 0.5 * W)[0])
    current.points[:, 2] += support
    current.table_z += support
    front = fdir
    goal = _goal(box, want)
    if front is None:
        # [src:common-sense] it was laid with its front towards the instruction's side; turned off its axis by less than a quarter turn,
        # its front is still the end nearer that side
        front = yaw if math.cos(yaw - goal) >= 0 else P.wrap(yaw + math.pi)
    rule = fronts.FRONT_RULES.get(kind)
    f = Bag(info={"kind": kind}, prompt=kind, mask=np.zeros(ctx.rgb("cam_head").shape[:2], dtype=bool), xy=np.r_[xy, TZ])
    sp = M._spec(ctx, geometry, want, f, current, front, {"by": "audit"})
    cands = yield from M._grasps(ctx, current, sp["kn"], front, rule)
    walls = geometry.wall_points()
    cont = P.contents_points(geometry)
    if len(cont):
        walls = np.concatenate((walls, cont))
    ext, _ = S.obstacles_except(ctx, None)
    if len(ext):
        fr = np.abs(geometry.frame(ext[:, :2]))
        ext = ext[np.any(fr > np.array([geometry.length, geometry.width]) / 2 + 0.03, axis=1)]
    ctx.note("audit: lay again", kind, reason, {"turn_deg": round(math.degrees(sp["dyaw"]), 1), "slot": {k: round(v, 4) for k, v in sp["slot"].items()}})
    for slot in [sp["slot"]] + list(sp["alts"]):
        ok, plan, why = yield from P.pick_place(ctx, current, cands, M._arm_order(current, box), sp["dyaw"], geometry, slot, sp["transit"],
                                                M.REL_UP + slot["tip"], M.REL_UP + slot["land"], walls, ext, retries=1, kn=sp["kn"])
        if why == "no plan":
            continue
        if ok:
            yield from M._away(ctx, plan.arm, box, sp["kn"])
            foot = (slot["s"] - 0.5 * L, slot["s"] + 0.5 * L, slot["t"] - 0.5 * W, slot["t"] + 0.5 * W, slot["land"] + H)
            box.contents[:] = others + [foot]
            if rec is not None:
                rec["foot"] = foot
            ctx.note("audit: laid again", kind)
            return True
        ctx.note("audit: lay again failed", kind, why)
        if plan is not None:
            yield from S.retreat(ctx, plan.arm)
        return False
    ctx.note("audit: no plan to lay again", kind)
    return False
