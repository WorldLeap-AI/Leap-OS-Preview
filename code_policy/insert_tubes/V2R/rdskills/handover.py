"""Hand-to-hand handover in the air ('hand it over to the other hand': insert_key, put_bottles_into_dustbin, sweep_blocks).

The giver holds the object as it grasped it (skills.Held: the perceived shape and the grasp pose, so the shape is known in the giver's
hand frame). `plan` chooses a meeting pose between the arms and a turn about the vertical that points the object's free part at the
receiver, and searches the receiver's grasp on the perceived shape at that pose: the same two-finger search as on the table, aimed at
a point of the free part, with the giver's hand as an obstacle. `handover` (a skill generator) runs it: the giver carries the object
there, the receiver reaches in and closes, its gripper reading confirms, the giver lets go and backs out along its own fingers.
Nothing here knows what the object is; a thing too short for a second hand beside the first returns None (pass it over the table
instead: skills.transport to a spot both arms reach, then inspect + pick with the other hand).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from . import calib, grasp as G, objects as O
from .motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move

TZ = calib.TABLE_Z
MEET = ((0.0, -0.22, 0.22), (0.0, -0.15, 0.25), (0.0, -0.28, 0.20))  # meeting points tried (x, y, height above the table): between the arms
GAP = 0.07  # least distance between the two hands' TCPs along the object (the hand is 5 cm wide across its fingers)
END = 0.018  # the receiver's fingers at least this far inside the object's end


def _np(R):
    return np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def shape_in_hand(held):
    """The held object's perceived points in the holding hand's TCP frame (rows; the object is taken not to have moved in the fingers)."""
    return (held.est.points - np.asarray(held.plan.pos, dtype=np.float64)) @ _np(held.plan.R)


def free_points(Ph, gap=GAP, end=END, reach=0.05):
    """Where on the object a second hand has room. Ph: points in the holding hand's frame (the hand's fingers are at the origin).
    The object's long axis (PCA) is cut `gap` either side of the hand; each remaining part at least `end` long gives one aim point,
    up to `reach` further out. -> [(point (3,), room)] longest part first (empty: no room for a second hand)."""
    c = Ph.mean(0)
    w, V = np.linalg.eigh(np.cov((Ph - c).T))
    ax = V[:, -1]
    s = (Ph - c) @ ax
    s0 = float(-c @ ax)
    out = []
    for sgn in (1.0, -1.0):
        far = float(s.max()) if sgn > 0 else float(s.min())
        room = sgn * (far - s0) - gap - end
        if room < 0.0:
            continue
        t = s0 + sgn * (gap + min(room, reach))
        near = np.abs(s - t) < 0.012  # the middle of the object's cross-section there (the axis can pass beside a bent or hollow thing)
        p = Ph[near].mean(0) if near.sum() >= 5 else c + t * ax
        out.append((p, room))
    out.sort(key=lambda o: -o[1])
    return out


@dataclass
class Plan:
    giver: int
    receiver: int
    tcp: np.ndarray  # the giver's TCP at the meeting pose
    R: torch.Tensor  # and its hand rotation there
    q_giver: torch.Tensor
    dyaw: float
    est: O.Estimate  # the object at the meeting pose (its lowest point is the estimate's 'table')
    pick: G.PickPlan  # the receiver's grasp
    info: dict
    pt: np.ndarray | None = None  # the aim point on the thing's free part, in the giver's hand frame


def hand_points(arms, arm, q, n_hand=14):
    """Sample points of an arm's hand (fingers, beam, palm, camera) and forearm at joints q, with points added along the fingers."""
    P, rad = arms.body(arm, torch.as_tensor(q, dtype=torch.float32))
    P = P[0].cpu().numpy().astype(np.float64)
    p, R = arms.fk(arm, q)
    p, R = p.cpu().numpy().astype(np.float64), _np(R)
    a, u = R[:, 0], R[:, 1]
    extra = [p + a * da + u * du for da in (calib.TIP, -0.02, -0.045, -0.07) for du in (-0.045, -0.02, 0.0, 0.02, 0.045)]
    return np.concatenate((P, np.array(extra)))


def _align(v, to):
    """The smallest rotation (3, 3) that takes unit vector v to unit vector `to`."""
    v, to = np.asarray(v, dtype=np.float64), np.asarray(to, dtype=np.float64)
    ax = np.cross(v, to)
    sn, cs = float(np.linalg.norm(ax)), float(v @ to)
    if sn < 1e-6:
        if cs > 0:
            return np.eye(3)
        ax = np.cross(v, [1.0, 0.0, 0.0])  # opposite: half a turn about any axis square to v
        if np.linalg.norm(ax) < 1e-6:
            ax = np.cross(v, [0.0, 1.0, 0.0])
        ax /= np.linalg.norm(ax)
        return 2.0 * np.outer(ax, ax) - np.eye(3)
    ax /= sn
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    return np.eye(3) + sn * K + (1.0 - cs) * (K @ K)


def take_plan(arms, P, res, aim, tcp, q_giver, giver, receiver, q_now, gap=GAP, finger_clear=0.014, pre_d=0.07, max_depth=None):
    """The receiver's grasp on the thing as it is now: P = its points (env frame) while the giver holds it with its TCP at `tcp` and
    joints q_giver; aim = the point of its free part to grasp near. max_depth: the fingertips go at most this far below the thing's
    top where it is grasped (a tool taken by the back of its working part: the part must stick out below the fingers).
    -> (Estimate of the thing in the air, PickPlan) or None."""
    est = O.summarise(P, res, source="in hand", seen=1.0, table_z=float(P[:, 2].min()) - 0.5 * res, mode="shadow")
    # the search runs on the part of the thing around the aim point only (and on a thinned point set): it is what takes the time
    near = P[np.linalg.norm(P - aim, axis=1) < 0.075]
    if len(near) < 30:
        return None
    part = O.summarise(near, res, source="in hand", seen=1.0, table_z=est.table_z, mode="shadow")
    cands = G.candidates(part, n=10 if max_depth is None else 30, side=max_depth is None, aim=aim, max_points=5000)
    if max_depth is not None:  # top grasps whose fingertips stay near the top of the part (a little deeper if there are none)
        top = float(near[:, 2].max())
        for md in (max_depth, max_depth + 0.012, max_depth + 0.03):
            shallow = [g for g in cands if not g.side and g.pos[2] - calib.TIP >= top - md]
            if shallow:
                cands = shallow
                break
    H = hand_points(arms, giver, q_giver)
    keep = []
    for g in cands:
        # the receiver comes with its fingers fully open: the thing can have moved 1-2 cm in the giver's fingers, and in the air
        # nothing else is in the way
        g.half = max(g.half, 0.5 * calib.OPEN_GAP - 0.002)
        F = G.finger_points(g, pre=0.03)
        d = np.linalg.norm(F[:, None, :] - H[None, :, :], axis=-1).min()
        if d < finger_clear + 0.012 or np.linalg.norm(g.pos - tcp) < gap - 0.015:
            continue
        keep.append(g)
    if not keep:
        return None
    pp = G.plan_pick(arms, keep, q_now, arms_order=(receiver,), pre_d=pre_d, lift=0.02, obstacles=H, check_grasp=True, obstacle_margin=0.012, n_cands=6)
    return None if pp is None else (est, pp)


def _rot_about(P, point, axis, ang):
    """Points turned by `ang` about the line through `point` along the unit vector `axis`."""
    k = np.asarray(axis, dtype=np.float64)
    c, s_ = math.cos(ang), math.sin(ang)
    Q = np.asarray(P, dtype=np.float64) - point
    return point + Q * c + np.cross(k, Q) * s_ + np.outer(Q @ k, k) * (1.0 - c)


def in_hand_motion(P, point, approach, closing, yaw, pitch):
    """Points of a held thing after it turned in the fingers: first by `yaw` about the hand's approach axis (the closing pads turn a
    thing until it lies flush between them), then by `pitch` about the closing axis (the pinch is a hinge: a thing held off its centre
    of mass swings about it when lifted). Both axes pass through `point` (the TCP)."""
    return _rot_about(_rot_about(P, point, approach, yaw), point, closing, pitch)


def changed_pixels(rgb, ref, thresh=14.0):
    """Pixels whose colour differs from a reference image of the same scene (chroma in full, lightness at a third: shadows of the arm
    change lightness most), small specks removed."""
    import cv2

    a = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    b = cv2.cvtColor(np.ascontiguousarray(ref), cv2.COLOR_RGB2LAB).astype(np.float32)
    d = a - b
    dist = np.sqrt((d[..., 0] / 3.0) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    ch = (dist > thresh).astype(np.uint8)
    return cv2.morphologyEx(ch, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def swing_job(cam, rgb, prompts, P, point, approach, closing, robot, yaw_deg=(-50.0, 50.0, 5.0), pitch_deg=(-30.0, 30.0, 6.0), max_points=3000,
              ref=None, was=None):
    """How has a thing turned in a two-finger hand since it was grasped? Its silhouette in `cam`'s image (SAM 3, the robot's own pixels
    left out) is compared with the projection of its known shape P (env frame, as if it had not moved in the hand) under
    in_hand_motion(yaw, pitch): a grid search, then a finer one around the best. Held-out sweep_blocks: a brush grasped by its neck
    yawed 12-42 deg at the grasp and tilted 6-13 deg on the lift, which moved its handle 3-8 cm from where a rigid hold would have it.
    ref: a head image of the scene from before the thing was picked up (arms out of view), was: the pixels the thing covered then.
    With them the thing's silhouette is 'what changed since, where it could be now, that is not the robot and not where it lay'
    (SAM 3 returns a held thing in fragments, and mixes it with things of the same colour behind it); SAM is the fallback.
    -> (yaw rad, pitch rad, iou there, iou at (0, 0), info); (0, 0, None, None, info) when no mask was found."""
    import cv2

    from . import seg as SG

    texts = list(prompts) + ["object"]
    P = np.asarray(P, dtype=np.float64)
    if len(P) > max_points:
        P = P[np.random.default_rng(0).choice(len(P), max_points, replace=False)]
    H, W = rgb.shape[:2]
    free = ~robot if robot is not None else np.ones((H, W), bool)
    ker = np.ones((7, 7), np.uint8)

    def raster(yaw, pitch):
        u, v, d = cam.project(in_hand_motion(P, point, approach, closing, yaw, pitch))
        ok = (d > 0.02) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        r = np.zeros((H, W), np.uint8)
        r[v[ok].astype(int), u[ok].astype(int)] = 1
        return cv2.morphologyEx(r, cv2.MORPH_CLOSE, ker).astype(bool) & free

    ys = np.radians(np.arange(yaw_deg[0], yaw_deg[1] + 1e-6, yaw_deg[2]))
    ps = np.radians(np.arange(pitch_deg[0], pitch_deg[1] + 1e-6, pitch_deg[2]))
    grid = [(y, p_, raster(y, p_)) for y in ys for p_ in ps]
    region = np.zeros((H, W), bool)
    for _, _, r in grid:
        region |= r
    changed = None
    if ref is not None:
        near = cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        changed = changed_pixels(rgb, ref) & free & near
        if was is not None:
            changed &= ~cv2.dilate(was.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        if int(changed.sum()) < 300:
            changed = None
    res = {t: ([], []) for t in texts} if changed is not None else SG.segmenter().many(rgb, texts, 0.1, 30)
    # the thing's pixels: every mask for its own prompts that lies in the region the hypotheses cover and scores near the best one
    # (the hand splits a long thing into two masks); only if there is none, the best generic 'object' mask there
    own = []
    for text in prompts:
        sc, ms = res[text]
        for s_, mm in zip(sc, ms):
            n = int(mm.sum())
            if n < 60 or n > 60000 or float(s_) < 0.3:
                continue
            if float((mm & region).sum()) / n >= 0.5:
                own.append((float(s_), mm, text))
    if changed is not None:
        best = (0.0, changed, "changed", 1.0)
    elif own:
        top_s = max(o[0] for o in own)
        own = [o for o in own if o[0] >= 0.6 * top_s]
        m = np.zeros((H, W), bool)
        for o in own:
            m |= o[1]
        best = (0.0, m, own[0][2], top_s)
    else:
        best = None
        sc, ms = res["object"]
        for s_, mm in zip(sc, ms):
            n = int(mm.sum())
            if n < 60 or n > 60000:
                continue
            inside = float((mm & region).sum()) / n
            if inside > 0.7 and (best is None or inside * (0.5 + float(s_)) > best[0]):
                best = (inside * (0.5 + float(s_)), mm, "object", float(s_))
        if best is None:
            return 0.0, 0.0, None, None, {"found": False}
    m = best[1] & free

    def iou(r):
        return float((m & r).sum()) / max(1.0, float((m | r).sum()))

    scores = [iou(r) for _, _, r in grid]
    k = int(np.argmax(scores))
    y0, p0, top = grid[k][0], grid[k][1], scores[k]
    fine_p = np.radians(np.arange(-4.0, 4.01, 2.0)) if len(ps) > 1 else np.array([0.0])
    for dy in np.radians(np.arange(-4.0, 4.01, 2.0)):  # finer, around the best
        for dp in fine_p:
            sc_ = iou(raster(grid[k][0] + dy, grid[k][1] + dp))
            if sc_ > top:
                y0, p0, top = grid[k][0] + dy, grid[k][1] + dp, sc_
    return float(y0), float(p0), float(top), iou(raster(0.0, 0.0)), {"found": True, "prompt": best[2], "sam": round(best[3], 3), "area": int(m.sum()), "mask": m}


def refit(ctx, held, prompts, min_gain=0.08, min_iou=0.45, about=None, span_deg=45.0):
    """Look at the thing in the hand with the head camera and correct how it sits there (swing_job). -> a Held for the same arm whose
    shape and grasp pose describe the thing as it hangs now at the hand's present pose (use it for what comes next: handing it over,
    using it as a tool, putting it down), or `held` itself when the look shows nothing better than the rigid assumption.
    about: a unit vector (env frame): only a turn about this one axis through the TCP is looked for, within +-span_deg (a bowl pinched
    by its rim sags about the rim's tangent); out.info_fit["yaw"] is then that angle."""
    import cv2

    from . import skills as S
    from .cameras import robot_mask
    from .hull import View

    arms, a = ctx.arms, held.arm
    pg, Rn = arms.fk(a, ctx.q[a])
    pg, Rn = pg.numpy().astype(np.float64), _np(Rn)
    P = pg + shape_in_hand(held) @ Rn.T  # where a rigid hold would have it now
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, arms, ctx.q, grow=1.0)
    ref = ctx.mem.get("head_ref")
    was = held.lay
    if ref is not None and was is None and held.est.source != "in hand":  # where the thing lay when the reference image was taken
        u, v, d = ctx.head.project(held.est.points[:: max(1, len(held.est.points) // 4000)])
        ok = (d > 0.02) & (u >= 0) & (u < rgb.shape[1]) & (v >= 0) & (v < rgb.shape[0])
        was = np.zeros(rgb.shape[:2], bool)
        was[v[ok].astype(int), u[ok].astype(int)] = True
        was = cv2.morphologyEx(was.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    ax1, ax2, kw = Rn[:, 0], Rn[:, 1], {}
    if about is not None:
        ax1 = np.asarray(about, dtype=np.float64) / float(np.linalg.norm(about))
        kw = dict(yaw_deg=(-span_deg, span_deg, 3.0), pitch_deg=(0.0, 0.0, 1.0))
    yaw, pitch, iou, iou0, info = yield from ctx.call(swing_job, ctx.head, rgb, list(prompts), P, pg, ax1, ax2, rm, ref=ref, was=was, **kw)
    mask = info.pop("mask", None)
    ctx.note("in hand", {"yaw_deg": round(math.degrees(yaw), 1), "pitch_deg": round(math.degrees(pitch), 1), "iou": None if iou is None else round(iou, 3),
                         "iou0": None if iou0 is None else round(iou0, 3), **info})
    if ctx.shell.hook:
        ctx.shell.hook("pose", ctx, {"c": pg[:2], "theta": 0.0})  # development: the true pose beside the fit
    if ctx.shell.hook and mask is not None:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": ctx.head, "view": View(ctx.head, mask, None), "kind": "inhand", "arm": a,
                                     "extra": {"P": P, "point": pg, "approach": Rn[:, 0], "closing": Rn[:, 1], "robot": rm, "fit": np.array([yaw, pitch, iou, iou0]),
                                               "R_now": Rn, "R_grasp": _np(held.plan.R), "p_grasp": np.asarray(held.plan.pos, dtype=np.float64),
                                               **({"ref": ref, "was": was} if ref is not None else {})}})
    # only a clear fit replaces the rigid assumption (a wrong correction makes the other hand knock the thing out of this one)
    moved = iou is not None and iou > max(min_iou, iou0 + min_gain) and (abs(yaw) > math.radians(3.0) or abs(pitch) > math.radians(3.0))
    P2 = in_hand_motion(P, pg, ax1, ax2, yaw, pitch) if moved else P
    est = O.summarise(P2, held.est.res, source="in hand", seen=1.0, table_z=float(P2[:, 2].min()) - 0.5 * held.est.res, mode="shadow")
    g = held.plan.g
    R = torch.tensor(Rn, dtype=torch.float32)
    pp = G.PickPlan(a, G.Grasp(pg.copy(), g.ang, g.half, g.cw, g.cost, g.zt, g.side, g.kind), R, pg.copy(), pg.copy(), pg.copy(), ctx.q[a].clone(), ctx.q[a].clone(),
                    ctx.q[a].clone(), held.plan.tilt, held.plan.total)
    out = S.Held(a, pp, est, float(ctx.grip[a]), held.tries)
    out.lay = was
    out.info_fit = {"yaw": yaw if moved else 0.0, "pitch": pitch if moved else 0.0, "iou": iou, "moved": moved}
    return out


def plan(arms, held, q_now, receiver=None, meets=MEET, dyaws_deg=(0.0, 90.0, -90.0, 180.0, 45.0, -45.0, 135.0, -135.0), gap=GAP, n_try=5,
         finger_clear=0.014, pre_d=0.07, down=None, good=0.03, take=None, max_depth=None):
    """Meeting pose + receiver grasp for handing `held` to the other arm. -> Plan or None (no room on the object, or nothing reachable).
    down: a unit vector in the giver's hand frame that has to point straight down at the meeting pose (a tool's working side, e.g.
    tooluse.analyse(shape_in_hand(held)).down: the receiver then takes a brush with its bristles down, ready to use it).
    take: the point of the thing (giver's hand frame) the receiver should grasp near, instead of the middle of its longest free part
    (a tool is stiff in use when held by its working part, e.g. tooluse.Tool.spine: the head of a brush above its bristles)."""
    giver = held.arm
    receiver = 1 - giver if receiver is None else receiver
    side = 1.0 if receiver == 1 else -1.0  # the receiver's side of the table (+x: the right arm)
    Ph = shape_in_hand(held)
    if take is not None:
        take = np.asarray(take, dtype=np.float64)
        if float(np.linalg.norm(take)) < gap - 0.01:  # too near the giver's fingers for a second hand
            return None
        targets = [(take, 0.06)]
    else:
        targets = free_points(Ph, gap)
    if not targets:
        return None
    Rg = _np(held.plan.R)
    if down is not None:
        Rg = _align(Rg @ np.asarray(down, dtype=np.float64), np.array([0.0, 0.0, -1.0])) @ Rg
    # rank (turn, aim point) by geometry first: the aim point should lie towards the receiver's side of the giver's hand, or straight
    # below / above it; the few best are then planned in full
    options = []
    for dy in dyaws_deg:
        Rh = _rz(math.radians(dy)) @ Rg
        for pt, room in targets:
            v = Rh @ pt
            n = float(np.linalg.norm(v)) + 1e-9
            toward = side * v[0] / n  # 1: the free part points at the receiver
            upright = abs(v[2]) / n
            score = max(toward, 0.8 * upright) + 0.3 * min(room, 0.06) / 0.06 - 0.02 * abs(dy) / 90.0
            options.append((-score, dy, pt, Rh, v))
    options.sort(key=lambda o: o[0])
    best = None
    tried = 0
    for _, dy, pt, Rh, v in options:
        if tried >= n_try:
            break
        Pw0 = Ph @ Rh.T  # the object about the giver's TCP, world axes
        for mx, my, mh in meets:
            mid = np.array([mx, my, TZ + mh])
            tcp = mid - 0.5 * v  # the two hands either side of the meeting point
            low = float((tcp[2] + Pw0[:, 2]).min())
            if low < TZ + 0.05:  # the hanging object stays clear of the table and of what is on it
                tcp[2] += TZ + 0.05 - low
            Rt = torch.tensor(Rh, dtype=torch.float32)
            qg, okg = arms.solve(giver, tuple(tcp), Rt, q_now[giver], seeds=24, iters=60)
            if not okg:
                continue
            tried += 1
            P = tcp + Pw0
            aim = tcp + v
            got = take_plan(arms, P, held.est.res, aim, tcp, qg, giver, receiver, q_now, gap, finger_clear, pre_d, max_depth)
            if got is None:
                break
            est, pp = got
            move = float((qg - torch.as_tensor(q_now[giver], dtype=torch.float32)).abs().max())
            total = pp.total + 0.01 * move + 0.02 * abs(dy) / 90.0
            if best is None or total < best[0]:
                best = (total, Plan(giver, receiver, tcp, Rt, qg, math.radians(dy), est, pp,
                                    {"dyaw_deg": dy, "tcp": np.round(tcp, 3).tolist(), "aim": np.round(aim, 3).tolist(), "grasp": pp.info,
                                     "hands_apart": round(float(np.linalg.norm(pp.pos - tcp)), 3), "total": round(total, 4)}, pt))
            break
        if best is not None and best[0] < good:  # good enough: the options are tried best geometry first
            break
    return None if best is None else best[1]


def handover(ctx, held, receiver=None, close=0.0, v=0.009, lim=0.035, back=0.08, down=None, prompts=None, take=None, max_depth=None):
    """Pass the held object to the other hand in the air. -> the receiver's skills.Held (use it with transport / tcp_for as after a
    pick: the object's lowest point is the estimate's table height), or None with the giver still holding it (no room for a second
    hand, nothing reachable, or the receiver's fingers closed on nothing).
    down, take: see `plan` (the side of the thing that must point down when the receiver takes it; where the receiver should take it).
    prompts: SAM 3 prompts for the thing. With them, the head camera looks at it once it is at the meeting pose, how it has turned
    in the giver's fingers is measured (refit / swing_job) and the receiver's grasp is planned again on the shape as it really hangs.
    Without them the thing is taken to sit in the giver's hand exactly as it was grasped (rarely true: see swing_job)."""
    from . import skills as S

    arms = ctx.arms
    pl = yield from ctx.call(plan, arms, held, ctx.q.clone(), receiver, down=down, take=take, max_depth=max_depth, pool="cpu")
    if pl is None:
        ctx.note("handover: no plan")
        return None
    g, r, pp = pl.giver, pl.receiver, pl.pick
    ctx.note("handover plan", pl.info)
    cg = float(ctx.tg[g])
    # the giver: straight up, then across to the meeting pose turning the object (slow and eased, as in transport)
    p0, _ = arms.fk(g, ctx.q[g])
    p0 = p0.numpy().astype(np.float64)
    up = np.array([p0[0], p0[1], max(p0[2], pl.tcp[2])])
    R0 = held.plan.R
    legs = [("give_up", p0, up, R0, None), ("give_carry", up, pl.tcp, R0, pl.R)]
    ms_other = None
    if float((ctx.q[r] - ctx.shell.q_wide[r]).abs().max()) > 0.05:
        ms_other = JointMove(ctx.shell.q_wide[r], 1.0, v=0.13, tol=0.03, cap=60, what="park")
    for name, pa, pb, Ra, Rb in legs:
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        m = Line(arms, g, ctx.q[g], pa, pb, Ra, cg, v=v, R1=Rb, lim=lim, eased=name == "give_carry", cap=0, what=name)
        if not m.ok:
            m = JointMove(pl.q_giver if name == "give_carry" else ctx.q[g], cg, v=lim, tol=0.02, cap=140, what=name + "_joint")
        ms = {g: m}
        if ms_other is not None:
            ms[r], ms_other = ms_other, None
        yield from ctx.run(ms, name)
    yield from ctx.steps(3)
    if ctx.shell.hook:  # development: the true pose of the thing in the giver's hand at the meeting pose
        ctx.shell.hook("pose", ctx, {"c": pl.tcp[:2], "theta": 0.0})
    lay = held.lay
    if prompts:
        now = yield from refit(ctx, held, prompts)
        lay = now.lay
        if now.info_fit["moved"]:
            # the thing hangs differently from what the plan assumed: the receiver's grasp again, on the shape as it is
            pg, Rn = arms.fk(g, ctx.q[g])
            pg, Rn = pg.numpy().astype(np.float64), _np(Rn)
            aim2 = in_hand_motion((pl.tcp + _np(pl.R) @ pl.pt)[None], pg, Rn[:, 0], Rn[:, 1], now.info_fit["yaw"], now.info_fit["pitch"])[0]
            got = yield from ctx.call(take_plan, arms, now.est.points, held.est.res, aim2, pg, ctx.q[g].clone(), g, r, ctx.q.clone(), max_depth=max_depth, pool="cpu")
            if got is None:
                ctx.note("handover: no grasp on the thing as it hangs")
                return None
            pl.est, pp = got
            pl.pick = pp
            ctx.note("handover: grasp planned again", pp.info)
    # the receiver: to the pre-grasp around the giver's hand, straight in, close
    H = hand_points(arms, g, ctx.q[g])
    oc = G.open_cmd(pp.g.half)
    yield from ctx.run({r: safe_joint_move(arms, r, ctx.q[r], pp.q_pre, oc, via=ctx.shell.q_wide[r], v=0.13, tol=0.02, cap=70, what="take_pre", obstacles=H)}, "take_pre")
    yield from ctx.run({r: line_or_move(arms, r, ctx.q[r], pp.pre, pp.pos, pp.R, oc, pp.q, v=0.012, lim=0.08, v_end=0.005, end_len=0.02, settle_tol=0.01, cap=40,
                                        what="take_in")}, "take_in")
    yield from ctx.run({r: Grip(None, close, min_t=3, cap=14, ramp=0.2, what="take_close")}, "take_close")
    yield from ctx.run({r: Hold(None, close, n=3, what="take_squeeze")}, "take_squeeze")
    ref = float(ctx.grip[r])
    thin = pp.g.cw <= 0.012
    if ref < (S.EMPTY_READ if thin else S.SLIP_READ):
        ctx.note("handover: receiver closed on nothing", round(ref, 3))
        yield from ctx.run({r: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="take_open")}, "take_open")
        yield from ctx.run({r: line_or_move(arms, r, ctx.q[r], pp.pos, pp.pre, pp.R, 1.0, pp.q_pre, v=0.012, lim=0.08, cap=30, what="take_out")}, "take_out")
        yield from S.retreat(ctx, r)
        return None
    # the giver lets go and backs out along its own fingers, then leaves
    yield from ctx.run({g: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="give_open")}, "give_open")
    yield from ctx.steps(5)  # the thing settles in the receiver's fingers before the giver's move away
    p, R = arms.fk(g, ctx.q[g])
    p, a = p.numpy().astype(np.float64), _np(R)[:, 0]
    # slowly: a finger that still touches the thing drags it round in the receiver's pinch (held-out: 20-50 deg at 1.2 cm/step)
    yield from ctx.run({g: Line(arms, g, ctx.q[g], p, p - back * a, R, 1.0, 0.006, cap=30, what="give_out")}, "give_out")
    yield from S.retreat(ctx, g)
    now = float(ctx.grip[r])
    ctx.note("handover: receiver holds", round(now, 3), "was", round(ref, 3))
    if now < (S.EMPTY_READ if thin else S.SLIP_READ):
        return None
    out = S.Held(r, pp, pl.est, now, 1)
    out.lay = lay
    return out
