"""'Pick up the bottles and throw them into the dustbin, using handover when needed.' (task put_bottles_into_dustbin)

The procedure (everything from the head and wrist RGB, the joints and the robot / camera / table calibration):
1. Both hands out of the head camera's view. SAM 3 finds the things the instruction names (the noun: bottles) and the container (the
   dustbin) in the head image; each thing gets a coarse shape at once (head cone + monocular depth, skills.estimate_all); the
   container's opening is the container's mask.
2. Which hand can hold something over the opening is decided by IK (here only one can); that hand takes every thing it can grasp
   on its own side, the other hand takes the rest and hands them over in the air ("using handover when needed").
3. The two hands work at the same time (ctx.parallel). The dropping hand first looks down at the container with its wrist camera: the
   height of the opening's plane comes from the head and wrist masks (plane sweep), its outline from the top look. Before each grasp
   the hand measures that thing with one wrist look (a low look from the side for an upright one: its height and body; a top look
   for one lying down: its outline), takes it (upright: a level hand around the body; lying: a pinch across the body from above) and
   lifts it. The dropping hand carries its own ones over the opening, gently, turning only about the vertical, and lets go. The giving
   hand holds its one out upright in a level hand at a spot in the middle in the air (a lying one is stood up by turning the wrist,
   as in the benchmark's human demos); the receiving hand takes it there with a level hand around the lower body, coming from the
   other side; the giver lets go and backs off, the receiver throws it in. The middle of the table is a station lock (one hand at a
   time, except at the handover).
4. Both hands go home; if the episode is still running, the head camera looks again and what is still on the table is done again.
"""

import math

import cv2
import numpy as np

from .. import calib, skills as S
from ..cameras import robot_mask
from ..ground import phrase_prompts, script
from ..motion import Grip, safe_joint_move
from . import _put_bottles_into_dustbin_geom as PG
from . import _put_bottles_into_dustbin_moves as PM

TZ = calib.TABLE_Z
BASE_X = (calib.ARM_BASE_POS[0][0], calib.ARM_BASE_POS[1][0])
MID_X = 0.5 * (BASE_X[0] + BASE_X[1])
ZONE = 0.25 * abs(BASE_X[1] - BASE_X[0])  # |x - middle| under this: both hands can be there (station lock "middle")
WASTE_WORDS = ("dustbin", "bin", "trash", "garbage", "waste", "rubbish", "litter")


class World:
    """What both hands' sub-scripts share."""

    def __init__(self, prompts, cprompts):
        self.prompts, self.cprompts = prompts, cprompts
        self.bodies = []
        self.head_bin = None  # (mask, score, prompt) of the container in the head image
        self.opening = None  # PG.Opening
        self.looked_bin = False
        self.droppers, self.giver, self.receiver = [], None, None
        self.ho = {"state": "idle"}
        self.flags = {"carrying": None, "busy": {0: False, 1: False}}
        self.drops = 0
        self.handovers = 0
        self.done = {0: False, 1: False}
        self.dirty = False  # something may have fallen or moved on the table: look again before the next grasp
        self.next_key = 100
        self.moved = 0  # how many things have been picked up so far (a thing no grasp reached is tried again after the next one)
        self.working = {0: None, 1: None}  # the thing each hand is measuring / grasping now


def where(e):
    """file:line of the innermost frames of an exception (for the log)."""
    tb, out = e.__traceback__, []
    while tb is not None:
        out.append(f"{tb.tb_frame.f_code.co_filename.split('/')[-1]}:{tb.tb_lineno}")
        tb = tb.tb_next
    return out[-5:]


def in_zone(xy):
    return abs(float(xy[0]) - MID_X) < ZONE


def container_prompts(word):
    p = phrase_prompts(word)
    if any(w in word.lower() for w in WASTE_WORDS):  # common names of the same kind of container
        p += [w for w in ("trash can",) if w not in p]
    return p


@script(r"pick up the (?P<noun>[a-z][a-z ]*?)s? and (?:throw|put|drop|toss) them (?:in|into) the (?P<container>[a-z][a-z ]*?)(?:,|\.|$| using| with)")
def things_into_container(ctx, noun, container):
    W = World(phrase_prompts(noun.strip()), container_prompts(container.strip()))
    ctx.mem["world"] = W
    yield from S.observe_pose(ctx)
    W.bodies = yield from look(ctx, W)
    if W.head_bin is None:
        ctx.note("container not seen")
        ctx.result["fail"] = "no container"
        yield from S.finish(ctx)
        return
    W.opening = PG.head_only_opening(ctx.head, W.head_bin[0], TZ - 0.05)  # first guess, refined by the top look
    W.droppers = yield from ctx.call(PG.droppers, ctx.arms, W.opening, ctx.q.clone(), pool="cpu")
    ctx.note("droppers", W.droppers, "opening(head)", None if W.opening is None else np.round(W.opening.centre, 3).tolist())
    if not W.droppers:
        ctx.result["fail"] = "opening out of reach"
        yield from S.finish(ctx)
        return
    yield from work(ctx, W)
    yield from S.finish(ctx, repair=lambda c: repair(c, W), rounds=6)


def in_container(ctx, W, f):
    """Is a thing seen in the head image already in the container? Where its lowest pixels' rays meet the table plane (its base, for a
    thing standing on the table; for one below the table edge, a point over the opening) lies inside the container's opening.
    (V1R used "its mask overlaps the container's mask": a tall bottle standing at the table's edge in front of the opening, or a dark one
    touching the dark opening, was taken as already in and never picked up.)"""
    if W.head_bin is None:
        return False
    op = W.opening if W.opening is not None else PG.head_only_opening(ctx.head, W.head_bin[0], TZ - 0.05)
    if op is None:
        return False
    vs, us = np.nonzero(f.mask)
    if len(vs) < 10:
        return False
    low = vs >= np.percentile(vs, 97)
    P = ctx.head.to_plane(us[low] + 0.5, vs[low] + 0.5, TZ)
    P = P[np.isfinite(P[:, 0])]
    if len(P) == 0:
        return False
    base = np.median(P[:, :2], 0)[None]
    if bool(op.inside(base, margin=0.0)[0]):
        return True
    # just outside the outline as estimated, and far too small for a whole bottle on the table: the part of one inside the container
    # that shows over the table's edge
    if bool(op.inside(base, margin=-0.05)[0]):
        Q = ctx.head.mask_points_on_plane(f.mask, TZ)
        Q = Q[np.isfinite(Q[:, 0])][:, :2]
        if len(Q) and float(np.linalg.norm(np.percentile(Q, 95, 0) - np.percentile(Q, 5, 0))) < 0.10:  # a whole bottle spans 15+ cm
            return True
    return False


def look(ctx, W):
    """Head look: the named things (SAM 3), coarse shapes for all of them (monocular depth), the container in the head image.
    Things inside the container's region are already in it."""
    found = yield from S.see(ctx, W.prompts, threshold=0.3)
    yield from S.scene(ctx, prompts=tuple(W.prompts) + ("object",))
    if W.head_bin is None:
        rgb = ctx.rgb("cam_head").copy()
        rm = robot_mask(ctx.head, ctx.arms, ctx.q)
        W.head_bin = yield from ctx.call(PG.head_opening_job, ctx.head, rgb, W.cprompts, rm)
        if W.head_bin is not None:
            ctx.note("container in head image", W.head_bin[2], round(W.head_bin[1], 3), int(W.head_bin[0].sum()))
    bm = W.head_bin[0] if W.head_bin is not None else None
    keep = [f for f in found if not in_container(ctx, W, f)]
    if not keep:
        return []
    ests = yield from S.estimate_all(ctx, keep)
    bodies = [PG.body_from(k, f, e) for k, (f, e) in enumerate(zip(keep, ests)) if e is not None and e.ok]
    ctx.note("bodies", [b.summary() for b in bodies])
    return bodies


def refresh(ctx, W):
    """A head look without moving the arms: where are the things on the table now?
    A mask that touches the robot's own pixels (robot model) is a thing partly behind an arm, or in a hand: its shape and place are
    not to be trusted, so it neither updates nor adds anything (V2R took such masks at face value: a bottle being lifted, or one half
    hidden by a forearm, became a second, phantom bottle 9 cm from the real one, and a hand spent 100-250 steps on it).
    Each thing still to be done is matched to the nearest clean new mask (within 6 cm) and takes its coarse shape; one not seen again
    is gone (fell off, or into the container) unless its place is behind an arm; a clean mask nobody owns is a thing that fell
    somewhere and is added."""
    W.dirty = False
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    near_robot = cv2.dilate(rm.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    found = yield from S.see(ctx, W.prompts, threshold=0.3)
    yield from S.scene(ctx, prompts=tuple(W.prompts) + ("object",))
    keep = [f for f in found if not in_container(ctx, W, f)]
    clean = [f for f in keep if int((f.mask & near_robot).sum()) < 25]
    cut_xy = [np.asarray(f.xy, dtype=np.float64).reshape(-1)[:2] for f in keep if int((f.mask & near_robot).sum()) >= 25]
    ests = (yield from S.estimate_all(ctx, clean)) if clean else []

    def hidden(b):  # its place on the table is behind an arm in the head image
        P = np.array([[b.centre[0], b.centre[1], TZ + 0.02], [b.centre[0], b.centre[1], 0.5 * (TZ + b.top)]])
        u, v, d = ctx.head.project(P)
        for uu, vv, dd in zip(u, v, d):
            if dd <= 0.02 or not (0 <= int(uu) < rm.shape[1] and 0 <= int(vv) < rm.shape[0]) or near_robot[int(vv), int(uu)]:
                return True
        return False

    new = [PG.body_from(W.next_key + k, f, e) for k, (f, e) in enumerate(zip(clean, ests)) if e is not None and e.ok]
    W.next_key += len(clean) + 1
    used = set()
    for b in W.bodies:
        if b.state not in ("table", "failed"):
            continue
        cand = [(float(np.linalg.norm(n.centre - b.centre)), k) for k, n in enumerate(new) if k not in used]
        cand = [c for c in cand if c[0] < 0.06]
        if not cand:
            if hidden(b) or any(float(np.linalg.norm(xy - b.centre)) < 0.15 for xy in cut_xy):  # still there as far as can be seen
                if b.state == "failed" and b.tries < 3:
                    b.state = "table"
                continue
            b.state = "gone"
            continue
        _, k = min(cand)
        used.add(k)
        n = new[k]
        for f in ("found", "est", "standing", "centre", "axis", "length", "width", "top", "prof", "neck", "circ"):
            setattr(b, f, getattr(n, f))
        b.measured = False
        if b.state == "failed" and b.tries < 3:
            b.state = "table"
    # a clean mask that is not any known thing's and not where a hand holds one: something that fell; the hand on its side takes it
    known_xy = [b.centre for b in W.bodies if b.state in ("held", "handed", "table", "failed")]
    added = []
    for k, n in enumerate(new):
        if k in used or any(float(np.linalg.norm(n.centre - xy)) < 0.08 for xy in known_xy):
            continue
        n.arm = 0 if n.centre[0] < MID_X else 1  # the hand on its side (the other one's things go through a handover)
        if len(W.droppers) == 1:
            d = W.droppers[0]
            sgn = 1.0 if BASE_X[1 - d] > BASE_X[d] else -1.0
            n.arm = d if sgn * (n.centre[0] - MID_X) <= 0.10 else 1 - d
        W.bodies.append(n)
        added.append(n.key)
    ctx.note("refresh", {b.key: (b.state, np.round(b.centre, 3).tolist()) for b in W.bodies}, "added", added, "cut", len(cut_xy))


def reach_cands(b, arm, give=False):
    """Grasps to test whether an arm reaches a thing that has not been measured from close by: the usual ones without the width
    limits (the coarse shape from the head view and monocular depth runs 1-2 cm wide; V2R's official episodes left 15 bottles
    unassigned for that and never touched them)."""
    if b.standing:
        return upright_cands(b, arm, give=give, loose=True)
    return PG.pinch_cands(b, max_w=1.0)


def assign_job(arms, bodies, droppers, q):
    """Who takes what: a dropping hand takes what it can grasp on its side of the middle (nearest the container first); with one
    dropping hand the other takes the rest (each of those is handed over). A thing neither arm has a planned grasp for (from its
    coarse shape) goes to the hand on its side all the same: the close look may change that. -> {key: arm}."""
    out = {}
    if len(droppers) == 2:
        for b in bodies:
            out[b.key] = 0 if b.centre[0] < MID_X else 1
        return out
    d = droppers[0]
    g = 1 - d
    sgn = 1.0 if BASE_X[g] > BASE_X[d] else -1.0  # +x points from the dropper's side to the giver's
    for b in bodies:
        own_side = sgn * (b.centre[0] - MID_X) <= 0.10
        can_d = PM.plan_pinch(arms, d, reach_cands(b, d), q, n_cands=8) is not None
        if own_side and can_d:
            out[b.key] = d
            continue
        can_g = PM.plan_pinch(arms, g, reach_cands(b, g, give=True), q, n_cands=8) is not None
        out[b.key] = g if can_g else (d if can_d else (d if sgn * (b.centre[0] - MID_X) <= 0.0 else g))
    return out


def work(ctx, W):
    """Both hands at the same time: the dropper(s) put things in; with one dropper the other hand gives it the rest."""
    who = yield from ctx.call(assign_job, ctx.arms, list(W.bodies), list(W.droppers), ctx.q.clone(), pool="cpu")
    for b in W.bodies:
        b.arm = who.get(b.key)
        if b.arm is None:
            b.state = "failed"
    ctx.note("assign", {b.key: b.arm for b in W.bodies})
    W.ho = {"state": "idle"}
    W.done = {0: False, 1: False}
    if len(W.droppers) == 2:
        yield from ctx.parallel(dropper(ctx, W, 0), dropper(ctx, W, 1))
    else:
        d = W.droppers[0]
        W.giver, W.receiver = 1 - d, d
        subs = [None, None]
        subs[d] = dropper(ctx, W, d)
        subs[1 - d] = giver(ctx, W, 1 - d)
        yield from ctx.parallel(*subs)
    ctx.result.update(drops=W.drops, handovers=W.handovers, left=[b.key for b in W.bodies if b.state not in ("bin",)])


def next_body(W, arm):
    todo = [b for b in W.bodies if b.arm == arm and b.state == "table"]
    if not todo:
        return None
    todo = [b for b in todo if getattr(b, "blocked", -1) < W.moved] or todo  # what was out of reach waits until something else has gone
    if arm in W.droppers:  # nearest the opening first: what is carried never passes over what still stands
        return min(todo, key=lambda b: float(np.linalg.norm(b.centre - W.opening.centre)))
    return min(todo, key=lambda b: abs(float(b.centre[0]) - MID_X))


def claim_zone(ctx, W, arm, give_way=False):
    """Take the middle; a receiving hand gives way to a handover that is waiting (the giver holds the middle then). -> bool."""
    while not ctx.ws.claim(arm, "middle"):
        if give_way and W.ho.get("state") in ("planned", "ready"):
            return False
        yield
    return True


def bin_look(ctx, W, arm):
    """The dropping hand's wrist camera looks down at the container: the opening's plane and outline (with the head mask)."""
    W.looked_bin = True
    hm = W.head_bin[0]
    target = PG.look_target(ctx.head, hm, TZ - 0.05)
    obst = PM.obstacle_cloud(W.bodies)
    plan = None
    for hs in ((0.46, 0.42, 0.50), (0.38, 0.32, 0.26)):  # high enough that the whole opening is in the image
        plan = ctx.rig.plan_top_look(arm, target, ctx.q[arm], heights=hs, obstacles=obst if len(obst) else None)
        if plan is not None:
            break
    if plan is None:
        ctx.note("bin look: no pose")
        return
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], 1.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.015, cap=60,
                                             what="bin_look", obstacles=obst if len(obst) else None)}, "bin_look")
    yield from ctx.steps(2)
    rgb = ctx.rgb(S.WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    # the fingers are as dark as the opening and touch it in the image: their mask, grown, is left out
    self_m = cv2.dilate(S.wrist_self_mask(ctx, arm).astype(np.uint8), np.ones((51, 51), np.uint8)).astype(bool)
    op, info = yield from ctx.call(PG.wrist_opening_job, cam, rgb, W.cprompts, self_m, ctx.head, hm, TZ - 0.30, TZ + 0.005)
    ctx.note("bin look", info)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "bin", "arm": arm})
    if op is not None:
        W.opening = op
        ctx.note("opening", np.round(op.centre, 3).tolist(), "z", round(op.z, 3), "half", np.round(op.half, 3).tolist(), "yaw", round(math.degrees(op.yaw), 1))


def close_view(est):
    return est is not None and est.ok and int(est.info.get("n_views", 1) or 1) >= 2


def measure(ctx, W, arm, b):
    """One wrist look at the thing before grasping it: low from the side (upright: its height and body) or from above (lying: its
    outline). The coarse shape (head view + monocular depth) takes some upright bottles for lying ones (seen from above and behind,
    their mask runs along the view like a lying one's): a "lying" thing whose outline from above is round, or that the top look
    could not see, gets the side look too. -> True, or False when there is no close view of it (then it is not grasped on the coarse
    shape: that is 4-6 cm short for an upright bottle and centimetres off, and the hand comes down into the bottle)."""
    n_look = getattr(b, "looks", 0)
    b.looks = n_look + 1
    k = n_look % len(PM.SIDE_AZIMS)  # (after a look that did not find it: from another side)
    azims = PM.SIDE_AZIMS[k:] + PM.SIDE_AZIMS[:k]
    nb = None
    if b.standing:
        est = yield from PM.inspect_side(ctx, b.found, W.prompts, arm, azims=azims)
        if close_view(est):
            nb = PG.body_from(b.key, b.found, est)
    else:
        est = yield from S.inspect(ctx, b.found, W.prompts, looks=("top",), arm=arm, only_arm=True, v=PM.V_MOVE)
        if close_view(est):
            nb = PG.body_from(b.key, b.found, est, standing=False)
        if nb is None or nb.length < max(0.11, 1.7 * nb.width):
            ctx.note("measure: not a lying thing from above, side look", b.key, None if nb is None else (round(nb.length, 3), round(nb.width, 3)))
            est2 = yield from PM.inspect_side(ctx, b.found, W.prompts, arm, azims=azims, h_hint=0.20)
            if close_view(est2) and est2.height >= PG.STAND_H:
                nb = PG.body_from(b.key, b.found, est2, standing=True)
    if nb is None:
        ctx.note("measure: no close view", b.key)
        return False
    if float(np.linalg.norm(nb.centre - b.centre)) > 0.07:  # the look found something else, or the thing has moved: look again first
        ctx.note("measure: far from the coarse estimate", b.key, np.round(nb.centre, 3).tolist())
        W.dirty = True
        return False
    for k in ("est", "standing", "centre", "axis", "length", "width", "top", "prof", "neck", "circ"):
        setattr(b, k, getattr(nb, k))
    b.measured = True
    ctx.note("measured", b.summary())
    return True


NECK_EXTRA = 0.12  # a pinch on the neck from above only when no level grasp around the body is reachable


def upright_cands(b, arm, give=False, loose=False):
    """Grasps for an upright bottle: a level hand around its body (as the benchmark's human demos take them), else a pinch on its neck
    from above. V1R took only the neck pinch: 27-31 % missed (squeezed down off a sloping shoulder) and 32 of 58 handed-over upright
    bottles slipped out of the giver's fingers before the other hand closed (official logs); in V2R's official episodes 16 of 44 bottles
    carried by the neck were flung out of the fingers on the way.
    give: the hand will hold it out to the other hand: around the upper part of the body, leaving the lower part free (the demos:
    the giver's hand on top, the receiver's around the body below it); then V2R's way (low, the other hand takes the neck).
    loose: without the width limit (reach tests on a shape not yet measured from close by)."""
    base = np.asarray(calib.ARM_BASE_POS[arm][:2])
    mw = 1.0 if loose else PG.SIDE_W
    if give:
        side = PG.side_cands(b, fracs=(0.62, 0.56, 0.50, 0.66), base_xy=base, min_h=0.095, max_w=mw)
        side += PG.side_cands(b, fracs=(0.30, 0.38), base_xy=base, cost0=0.08, max_w=mw)
    else:
        side = PG.side_cands(b, fracs=(0.38, 0.30, 0.46, 0.55), base_xy=base, max_w=mw)
    neck = PG.pinch_cands(b)
    for c in neck:
        c.cost += NECK_EXTRA
    return side + neck


def up_end(b, s):
    """Which end of a lying body goes on top when the hand that pinched it at s stands it up: its neck where one end is clearly
    narrower, else the end the fingers are nearer to (+1: the +axis end)."""
    return float(b.neck) if b.neck else (1.0 if s >= 0 else -1.0)


def giver_cands(b, anywhere=False):
    """Pinches for the hand that will stand a lying bottle up and hold it out to the other hand (what the human demos do): across
    its body an eighth of its length from the middle towards the end that goes on top (the neck), so that in the level hand the fingers
    are on the upper body and the body's middle and lower part are free for the other hand. anywhere: any place along it (when that part is out of reach)."""
    out = []
    ends = (1.0, -1.0) if b.neck == 0 else (float(b.neck),)
    for sgn in ends:
        lim = None if anywhere else ((0.015, 1.0) if sgn > 0 else (-1.0, -0.015))
        for c in PG.pinch_cands(b, prefer_s=sgn * 0.13 * b.length, max_w=PM.WIDE_W, s_lim=lim):
            c.cost += 2.0 * max(0.0, c.cw - PG.MAX_W)
            out.append(c)
        if anywhere:
            break
    return sorted(out, key=lambda c: c.cost)


def lean_up(b):
    """For a lying thing that will be stood up in the hand: the wrist camera's side of the hand faces the end that goes on top, so
    that the hand ends level with its camera above it (not under it)."""
    def ok(g, R):
        e = np.array([b.axis[0], b.axis[1]]) * up_end(b, float(g.info.get("s", 0.0)))
        return float(R[:2, 2] @ e) >= -1e-6
    return ok


def dropper(ctx, W, d):
    """The hand that reaches the opening: the top look at the container, then its own things one by one, taking over whatever the
    other hand holds out in between."""
    try:
        if not W.looked_bin:
            yield from bin_look(ctx, W, d)
        while True:
            if W.ho.get("state") in ("planned", "ready") and W.ho.get("giver") != d:
                yield from take_over(ctx, W, d)
                continue
            if W.ho.get("state") == "coming" and W.ho.get("giver") != d:  # an upright one is on its way: be free for it
                yield
                continue
            if W.dirty:
                yield from refresh(ctx, W)
            b = next_body(W, d)
            if b is None:
                if W.giver is not None and not W.done[W.giver]:
                    yield
                    continue
                break
            yield from own(ctx, W, d, b)
    except Exception as e:  # noqa: BLE001  (logged; the other hand and the end check go on)
        ctx.note("dropper error", repr(e), where(e))
    W.done[d] = True
    ctx.ws.release(d)
    yield from S.go_home(ctx, arms=(d,))


def own(ctx, W, a, b):
    zone = in_zone(b.centre)
    W.working[a] = b
    if zone:
        got = yield from claim_zone(ctx, W, a, give_way=True)
        if not got:
            W.working[a] = None
            return
    W.flags["busy"][a] = True
    try:
        ok = yield from measure(ctx, W, a, b)
        if ok is False:
            b.tries += 1
            if b.tries >= 3:
                b.state = "failed"
            return
        obst = PM.obstacle_cloud(W.bodies, exclude=(b,))
        other = other_mask(W, b)
        cands = upright_cands(b, a) if b.standing else (PG.pinch_cands(b) or PG.pinch_cands(b, max_w=PM.WIDE_W) or PG.pinch_cands(b, max_w=0.086))
        held, plan = yield from PM.grab(ctx, a, b, cands, obst, other_mask=other, lift=0.10 if b.standing else 0.08, n_cands=16 if b.standing else 10)
        if held is None:
            unreachable(W, b) if plan == "unreachable" else missed(W, b)
            return
        b.state = "held"
        W.moved += 1
        side = -1.0 if BASE_X[a] < MID_X else 1.0
        leave = (MID_X + side * ZONE, side, lambda: ctx.ws.release(a, "middle")) if zone else None
        ok = yield from PM.drop_into(ctx, W, a, held, on_leave=leave)
        b.state = "bin" if ok else "failed"
    finally:
        ctx.ws.release(a, "middle")
        W.flags["busy"][a] = False
        W.working[a] = None


def missed(W, b):
    """The hand closed on nothing, or the thing slipped: it may lie differently now."""
    b.tries += 1
    b.state = "failed" if b.tries >= 2 else "table"
    W.dirty = True


def unreachable(W, b):
    """No grasp could be planned (out of reach as it lies, or another thing in the hand's way): nothing has changed on the table, so
    no new look; this hand's other things first, then this one again; given up (until the end check) when there are none."""
    b.blocked = W.moved
    b.unreached = getattr(b, "unreached", 0) + 1
    fresh = [o for o in W.bodies if o is not b and o.arm == b.arm and o.state == "table" and getattr(o, "blocked", -1) < W.moved]
    if b.unreached >= 3 or not fresh:  # nothing else of this hand's is left to take first: no use looking at this one again now
        b.tries += 1
        b.state = "failed"


def take_over(ctx, W, r):
    held = yield from PM.receive(ctx, W, r)
    plan = W.ho.get("plan") or {}
    body = plan.get("held_r").body if plan.get("held_r") is not None else None
    if held is None:
        if W.ho.get("state") == "released":  # it fell when the giver let go: where it lies now is for a new look
            if body is not None:
                body.state = "failed"
            W.dirty = True
        # (otherwise the giver still has it, or dropped it before: the giver's side says which and what happens to it)
        return
    W.handovers += 1
    ok = yield from PM.drop_into(ctx, W, r, held)
    if body is not None:
        body.state = "bin" if ok else "failed"


def other_mask(W, b):
    m = None
    for o in W.bodies:
        if o is b or o.state != "table":
            continue
        m = o.found.mask.copy() if m is None else (m | o.found.mask)
    return m


def giver(ctx, W, g):
    """The hand that cannot reach the opening: picks up its things one by one and holds each out to the other hand in the air."""
    r = W.receiver
    try:
        while True:
            if W.dirty:
                yield from refresh(ctx, W)
            b = next_body(W, g)
            if b is None:
                break
            # The other hand first puts its own things in (they stand between the middle and the opening: what it takes over would
            # have to be lifted over them); this hand starts when the other is on its last one, to be ready when it is free. (The
            # human demos go in this order; V2R started both at once and the takeovers cut into the other hand's own work.)
            # Nor while one of the other hand's own still stands in the middle, where the handover will be (held-out: this hand
            # took the middle first, the other waited for it, and the bottle held out for 160 steps slid out of the fingers).
            if not W.done[r] and (len(others_left(W, r)) > 1 or [o for o in W.bodies if o.arm == r and o.state == "table"
                                                                and abs(float(o.centre[0]) - MID_X) < ZONE + 0.10]):
                yield
                continue
            yield from give_one(ctx, W, g, r, b)
    except Exception as e:  # noqa: BLE001  (logged; the other hand and the end check go on)
        ctx.note("giver error", repr(e), where(e))
    W.done[g] = True
    ctx.ws.release(g)
    yield from S.go_home(ctx, arms=(g,))


UNMEASURED_TOP = 0.07  # a standing thing's top from the head view and monocular depth alone runs 4-6 cm low (skills README): margin


def body_top(o):
    return o.top + (UNMEASURED_TOP if o.standing and not o.measured else 0.0)


def bodies_top_fn(W, exclude):
    def top(xy, radius):
        t = TZ
        for o in W.bodies:
            if o is exclude or o.state != "table":
                continue
            ext = 0.5 * (o.length if not o.standing else o.width)
            if float(np.linalg.norm(o.centre - np.asarray(xy))) < radius + ext + 0.03:
                t = max(t, body_top(o))
        return t
    return top


def table_cloud(W, exclude):
    """Clearance points of what still stands on the table (unmeasured upright things made taller by the monocular margin)."""
    pts = []
    for o in W.bodies:
        if o is exclude or o.state != "table":
            continue
        P = o.est.points[:: max(1, len(o.est.points) // 200)]
        if o.standing and not o.measured:
            P = np.concatenate((P, np.column_stack((np.full(12, o.centre[0]), np.full(12, o.centre[1]), np.linspace(o.top, o.top + UNMEASURED_TOP, 12)))))
        pts.append(P)
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def give_one(ctx, W, g, r, b):
    # (V1R booked the receiver before picking an upright thing up, because a neck pinch let it slide out while waiting; upright things
    # are now held around the body, which does not slip, so the receiver keeps working meanwhile)
    st = {"zone": False}
    if in_zone(b.centre):
        yield from claim_zone(ctx, W, g)
        st["zone"] = True
    try:
        yield from _give_one(ctx, W, g, r, b, st)
    except Exception as e:  # noqa: BLE001  (logged; the other hand and the end check go on)
        ctx.note("give error", repr(e), where(e))
    if W.ho.get("giver") == g and W.ho.get("state") in ("coming", "planned", "ready", "abort"):
        W.ho = {"state": "idle"}
    if st["zone"]:
        # (V2R first moved this hand to its observation pose, 15-20 steps a handover; its next move, a look at its next thing or the
        # way home, takes it out of the middle just as soon, and the other hand is on its way to the opening meanwhile)
        ctx.ws.release(g, "middle")


def others_left(W, r):
    return [o for o in W.bodies if o.arm == r and o.state in ("table", "held")]


def park(ctx, W, g, held, st):
    """The giving hand, holding its thing, moves out of the middle to its own side and frees the middle (the other hand's own things
    may stand there; V2R kept the middle while it waited for the other hand, which was waiting for the middle)."""
    if not st["zone"]:
        return
    p0, R0 = PM.fk(ctx, g)
    side = 1.0 if BASE_X[g] > MID_X else -1.0
    if side * (p0[0] - MID_X) < ZONE + 0.10:
        p1 = np.array([MID_X + side * (ZONE + 0.12), p0[1], p0[2]])
        yield from PM.carry_line(ctx, g, p1, R0, v=PM.carry_speed(held)[2], what="park")
    ctx.ws.release(g, "middle")
    st["zone"] = False


def _give_one(ctx, W, g, r, b, st):
    if True:  # (one block: the caller frees the middle afterwards whatever happens here)
        ok = yield from measure(ctx, W, g, b)
        if ok is False:
            b.tries += 1
            if b.tries >= 3:
                b.state = "failed"
            return
        obst = PM.obstacle_cloud(W.bodies, exclude=(b,))
        om = other_mask(W, b)
        if b.standing:
            held, plan = yield from PM.grab(ctx, g, b, upright_cands(b, g, give=True), obst, other_mask=om, lift=0.10, n_cands=24)
        else:  # towards the end that goes on top, the wrist camera's side facing it; then without that; then anywhere along it
            held, plan = yield from PM.grab(ctx, g, b, giver_cands(b), obst, other_mask=om, lift=0.08, lean_ok=lean_up(b), quiet=True)
            if held is None and plan == "unreachable":
                held, plan = yield from PM.grab(ctx, g, b, giver_cands(b), obst, other_mask=om, lift=0.08, quiet=True)
            if held is None and plan == "unreachable":
                held, plan = yield from PM.grab(ctx, g, b, giver_cands(b, anywhere=True), obst, other_mask=om, lift=0.08)
        if held is None:
            unreachable(W, b) if plan == "unreachable" else missed(W, b)
            return
        b.state = "held"
        W.moved += 1
        # the other hand is just taking a thing that stands in the middle: once it is up, the middle is free for the handover (planned
        # now, the handover would go to a far spot round it: held-out, 20 cm to this hand's side, and a long way to carry afterwards)
        def in_the_way():
            o = W.working.get(r)
            return o is not None and o.state == "table" and abs(float(o.centre[0]) - MID_X) < ZONE + 0.10
        if in_the_way():
            yield from park(ctx, W, g, held, st)  # (out of the middle and the middle freed, if this hand has it)
            yield from PM.wait_for(ctx, lambda: not in_the_way(), 70)
        hp = None
        for k in range(3):
            hp = yield from ctx.call(PM.plan_handover, ctx.arms, g, r, held, ctx.q[g].clone(), ctx.q[r].clone(), bodies_top_fn(W, b), W.opening,
                                     table_pts=table_cloud(W, b), pool="cpu")
            if "fail" not in hp or k == 2 or not others_left(W, r):
                break
            # is it what stands on the table that rules every spot out? (then the other hand's work will change that; else waiting is no use)
            free = yield from ctx.call(PM.plan_handover, ctx.arms, g, r, held, ctx.q[g].clone(), ctx.q[r].clone(), lambda xy, radius: TZ, W.opening,
                                       table_pts=None, pool="cpu")
            if "fail" in free:
                break
            ctx.note("handover: no plan yet, waiting for the other hand", b.key, hp["fail"])
            yield from park(ctx, W, g, held, st)
            n0 = W.drops
            yield from PM.wait_for(ctx, lambda: W.drops > n0 or W.done[r] or not others_left(W, r), 250)
        if "fail" in hp:
            ctx.note("handover: no plan; putting it back", b.key, hp["fail"])
            yield from back_on_table(ctx, W, g, held, st)
            b.tries += 1
            b.state = "failed"
            return
        if not st["zone"]:
            yield from claim_zone(ctx, W, g)
            st["zone"] = True
        ok = yield from PM.give(ctx, W, g, held, hp)
        if ok:
            b.state = "handed"
            return
        W.ho = {"state": "idle"}
        if float(ctx.grip[g]) >= PM.MISS:  # still in this hand: back where it was, and once more from the start
            yield from back_on_table(ctx, W, g, held, st)
            b.tries += 1
            b.measured = False
            b.state = "table" if b.tries < 3 else "failed"
        else:  # it fell on the way or while waiting: where it lies now is for a new look
            ctx.note("give: lost it")
            yield from ctx.run({g: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="open")}, "open")
            b.state = "failed"
            W.dirty = True


def back_on_table(ctx, W, g, held, st):
    if in_zone(held.tcp) and not st["zone"]:
        yield from claim_zone(ctx, W, g)
        st["zone"] = True
    yield from put_back(ctx, g, held)


def put_back(ctx, arm, held):
    """Set a held thing down where it was grasped (straight down there, in the pose it was grasped in), let go, rise."""
    p0, R0 = PM.fk(ctx, arm)
    vl = PM.carry_speed(held)[2]
    above = held.tcp + np.array([0.0, 0.0, max(0.06, p0[2] - held.tcp[2])])
    yield from PM.carry_line(ctx, arm, above, held.R, v=vl, what="back_over")
    yield from PM.carry_line(ctx, arm, held.tcp + np.array([0.0, 0.0, 0.01]), held.R, v=0.02, what="back_down")
    yield from S.release(ctx, arm)


def repair(ctx, W):
    """Called when the hands are home but the episode goes on: look again, do what is still on the table. -> False if nothing is."""
    yield from S.observe_pose(ctx)
    bodies = yield from look(ctx, W)
    ctx.note("repair look", len(bodies))
    if not bodies:
        return False
    W.bodies = bodies
    W.ho = {"state": "idle"}
    yield from work(ctx, W)
    return True
