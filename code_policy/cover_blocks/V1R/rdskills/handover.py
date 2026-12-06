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


def take_plan(arms, P, res, aim, tcp, q_giver, giver, receiver, q_now, gap=GAP, finger_clear=0.014, pre_d=0.07):
    """The receiver's grasp on the thing as it is now: P = its points (env frame) while the giver holds it with its TCP at `tcp` and
    joints q_giver; aim = the point of its free part to grasp near. -> (Estimate of the thing in the air, PickPlan) or None."""
    est = O.summarise(P, res, source="in hand", seen=1.0, table_z=float(P[:, 2].min()) - 0.5 * res, mode="shadow")
    # the search runs on the part of the thing around the aim point only (and on a thinned point set): it is what takes the time
    near = P[np.linalg.norm(P - aim, axis=1) < 0.075]
    if len(near) < 30:
        return None
    part = O.summarise(near, res, source="in hand", seen=1.0, table_z=est.table_z, mode="shadow")
    cands = G.candidates(part, n=10, side=True, aim=aim, max_points=5000)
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


def swing_job(cam, rgb, prompts, P, point, axis, robot, span_deg=60.0, step_deg=3.0, max_points=4000):
    """How far has a thing turned in a two-finger hand? The pinch is a hinge about the closing axis (the line through `point` along
    `axis`): a thing held off its centre of mass swings about it when lifted (tools swing 15-20 deg). Its silhouette in `cam`'s image
    (SAM 3, the robot's own pixels left out) is compared with the projection of its known shape P turned by each angle.
    -> (angle rad, iou at that angle, iou at 0, info); angle 0.0 with iou None when no mask was found."""
    import cv2

    from . import seg as SG

    seg = SG.segmenter()
    texts = list(prompts) + ["object"]
    res = seg.many(rgb, texts, 0.1, 30)
    P = np.asarray(P, dtype=np.float64)
    if len(P) > max_points:
        P = P[np.random.default_rng(0).choice(len(P), max_points, replace=False)]
    H, W = rgb.shape[:2]
    free = ~robot if robot is not None else np.ones((H, W), bool)
    angs = np.radians(np.arange(-span_deg, span_deg + 1e-6, step_deg))
    rasters = []
    for a in angs:
        u, v, d = cam.project(_rot_about(P, point, axis, a))
        ok = (d > 0.02) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        r = np.zeros((H, W), np.uint8)
        r[v[ok].astype(int), u[ok].astype(int)] = 1
        r = cv2.morphologyEx(r, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool) & free
        rasters.append(r)
    region = np.zeros((H, W), bool)
    for r in rasters:
        region |= r
    best = None
    for text in texts:
        sc, ms = res[text]
        for s_, m in zip(sc, ms):
            m = m & free
            n = int(m.sum())
            if n < 60 or n > 60000:
                continue
            inside = float((m & region).sum()) / n
            val = inside * (0.5 + float(s_)) * (1.0 if text != "object" else 0.7)
            if inside > 0.6 and (best is None or val > best[0]):
                best = (val, m, text, float(s_))
    if best is None:
        return 0.0, None, None, {"found": False}
    m = best[1]
    ious = np.array([float((m & r).sum()) / max(1.0, float((m | r).sum())) for r in rasters])
    k = int(np.argmax(ious))
    k0 = int(np.argmin(np.abs(angs)))
    return float(angs[k]), float(ious[k]), float(ious[k0]), {"found": True, "prompt": best[2], "sam": round(best[3], 3), "area": int(m.sum()), "mask": m}


def plan(arms, held, q_now, receiver=None, meets=MEET, dyaws_deg=(0.0, 90.0, -90.0, 180.0, 45.0, -45.0, 135.0, -135.0), gap=GAP, n_try=5,
         finger_clear=0.014, pre_d=0.07, down=None, good=0.03):
    """Meeting pose + receiver grasp for handing `held` to the other arm. -> Plan or None (no room on the object, or nothing reachable).
    down: a unit vector in the giver's hand frame that has to point straight down at the meeting pose (a tool's working side, e.g.
    tooluse.analyse(shape_in_hand(held)).down: the receiver then takes a brush with its bristles down, ready to use it)."""
    giver = held.arm
    receiver = 1 - giver if receiver is None else receiver
    side = 1.0 if receiver == 1 else -1.0  # the receiver's side of the table (+x: the right arm)
    Ph = shape_in_hand(held)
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
            got = take_plan(arms, P, held.est.res, aim, tcp, qg, giver, receiver, q_now, gap, finger_clear, pre_d)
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


def handover(ctx, held, receiver=None, close=0.0, v=0.009, lim=0.035, back=0.08, down=None, prompts=None):
    """Pass the held object to the other hand in the air. -> the receiver's skills.Held (use it with transport / tcp_for as after a
    pick: the object's lowest point is the estimate's table height), or None with the giver still holding it (no room for a second
    hand, nothing reachable, or the receiver's fingers closed on nothing).
    down: see `plan` (the side of the thing that must point down when the receiver takes it).
    prompts: SAM 3 prompts for the thing. With them, the head camera looks at it once it is at the meeting pose and its swing about
    the giver's closing axis is measured (swing_job); the receiver's grasp is planned again on the shape as it really hangs. Without
    them the thing is taken to sit in the giver's hand exactly as it was grasped (true only for a grasp through its centre of mass)."""
    from . import skills as S

    arms = ctx.arms
    pl = yield from ctx.call(plan, arms, held, ctx.q.clone(), receiver, down=down, pool="cpu")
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
        m = Line(arms, g, ctx.q[g], pa, pb, Ra, cg, v=v, R1=Rb, lim=lim, eased=name == "give_carry", cap=220, what=name)
        if not m.ok:
            m = JointMove(pl.q_giver if name == "give_carry" else ctx.q[g], cg, v=lim, tol=0.02, cap=140, what=name + "_joint")
        ms = {g: m}
        if ms_other is not None:
            ms[r], ms_other = ms_other, None
        yield from ctx.run(ms, name)
    yield from ctx.steps(3)
    if ctx.shell.hook:  # development: the true pose of the thing in the giver's hand at the meeting pose
        ctx.shell.hook("pose", ctx, {"c": pl.tcp[:2], "theta": 0.0})
    if prompts:
        from .cameras import robot_mask
        from .hull import View

        rgb = ctx.rgb("cam_head").copy()
        pg, Rn = arms.fk(g, ctx.q[g])
        pg, Rn = pg.numpy().astype(np.float64), _np(Rn)
        ang, iou, iou0, sinfo = yield from ctx.call(swing_job, ctx.head, rgb, list(prompts), pl.est.points, pg, Rn[:, 1], robot_mask(ctx.head, arms, ctx.q))
        mask = sinfo.pop("mask", None)
        ctx.note("handover: swing", {"deg": round(math.degrees(ang), 1), "iou": None if iou is None else round(iou, 3), "iou0": None if iou0 is None else round(iou0, 3), **sinfo})
        if ctx.shell.hook and mask is not None:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": ctx.head, "view": View(ctx.head, mask, None), "kind": "swing", "arm": g})
        if iou is not None and abs(ang) > math.radians(4.0) and iou > max(0.3, iou0 + 0.04):
            P2 = _rot_about(pl.est.points, pg, Rn[:, 1], ang)
            aim2 = _rot_about((pl.tcp + _np(pl.R) @ pl.pt)[None], pg, Rn[:, 1], ang)[0]
            got = yield from ctx.call(take_plan, arms, P2, held.est.res, aim2, pg, ctx.q[g].clone(), g, r, ctx.q.clone(), pool="cpu")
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
    yield from ctx.steps(2)
    p, R = arms.fk(g, ctx.q[g])
    p, a = p.numpy().astype(np.float64), _np(R)[:, 0]
    yield from ctx.run({g: Line(arms, g, ctx.q[g], p, p - back * a, R, 1.0, 0.012, cap=25, what="give_out")}, "give_out")
    yield from S.retreat(ctx, g)
    now = float(ctx.grip[r])
    ctx.note("handover: receiver holds", round(now, 3), "was", round(ref, 3))
    if now < (S.EMPTY_READ if thin else S.SLIP_READ):
        return None
    return S.Held(r, pp, pl.est, now, 1)
