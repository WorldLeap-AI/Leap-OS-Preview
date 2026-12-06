"""Helpers for scripts/store_tools_in_toolbox.py (only that script uses them): carrying a long thing the way a two-finger hand can
hold it - hanging - and laying it down into a channel.

Why: a two-finger pinch across a long thing is a hinge about the closing axis. Taken anywhere but exactly over its centre of mass
(which images do not show) the thing turns in the fingers until it hangs, 60-90 deg from level (held-out, true poses: hammer, wrench
and pliers taken at their measured centroid or anywhere else all hung at 59-88 deg), and a thing hanging from friction alone creeps
out of the fingers within some tens of steps. So the hand does what a person does with a hammer:
  - it takes the thing at a WAIST just below a wider part ("shoulder": a hammer's head, a wrench's jaw, the collar of pliers' grips),
    on the far side of the centroid, so that the wider part ends up above the fingers when the long end swings down: the thing then
    hangs on that shoulder and cannot slip out however little friction there is;
  - it lifts until the low end is off the table, carries the thing high enough for the low end to clear the case's rim, to the point
    straight above where the pinched spot will be when the thing lies in its place, and comes straight down there. The low end
    touches the channel floor first and slides along the channel as the hand goes down, until the thing lies flat (the pinch is a
    hinge: the hand may lean as the arm needs); the fingers stop on whatever is beside the channel and let go.
Nothing here knows which things there are: the waist comes from the measured outline, the place from the caller.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib, grasp as G, skills as S
from ..motion import Grip, JointMove, Line

TZ = calib.TABLE_Z
PAD_HALF = 0.006  # half of the pad's width along the thing where it grips a low thing (the pads are 11 mm wide at the tip, 22 mm 1 cm up)
MIN_OFF = 0.006  # the pinch at least this far from the measured centroid towards the shoulder end (so that the long part swings down)
MIN_OVER = 0.005  # the shoulder must be at least this much wider than the waist
LOOK = (0.014, 0.045)  # the shoulder is looked for this far beyond the pinch (nearer, the fingers come down on the shoulder itself:
# held-out, taken 8 mm under the head the longest thing slipped at the lift 9 times of 10)
BIN = 0.004


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def profile(est, yaw=None):
    """Width of the thing across its long axis (heading `yaw`; default the estimate's), along the axis.
    -> (u (2,), c (2,), s (K,) bin centres from the centroid, w (K,) width)."""
    yaw = est.yaw if yaw is None else yaw
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    c = est.points[:, :2].mean(0)
    d = est.points[:, :2] - c
    s, t = d @ u, d @ v
    edges = np.arange(math.floor(s.min() / BIN) * BIN, s.max() + BIN, BIN)
    k = np.clip(((s - edges[0]) / BIN).astype(int), 0, len(edges) - 1)
    w = np.zeros(len(edges))
    for i in range(len(edges)):
        m = k == i
        if m.sum() >= 3:
            w[i] = float(t[m].max() - t[m].min())
    return u, c, edges + 0.5 * BIN, w


def stem_yaw(est, s_w, e, yaw=None, clear=0.01):
    """Heading of the part of the thing that will hang below a pinch at s_w (its handle): the principal axis of the points on the low
    side of the pinch, as a heading whose +/- sense matches profile()'s axis. The estimate's own yaw is the principal axis of the
    whole outline: a wide lopsided head turns it (held-out: 9 deg on the longest thing, which put its low end 3 cm beside the channel
    it was lowered into). -> yaw (rad)."""
    u, c, _, _ = profile(est, yaw)
    d = est.points[:, :2] - c
    low = d[e * (d @ u) < e * s_w - clear]
    if len(low) < 20:
        return est.yaw if yaw is None else yaw
    w, V = np.linalg.eigh(np.cov((low - low.mean(0)).T))
    a = V[:, 1]
    if float(a @ u) < 0:
        a = -a
    return math.atan2(a[1], a[0])


def waists(est, max_w=calib.OPEN_GAP - 0.016, yaw=None):
    """Places to take a long thing so that it will hang on a shoulder: [(s, e, info)] best first. s: along the axis from the centroid;
    e = +1 / -1: the end (along +u / -u) that will be up. A waist: the pads' stretch is narrow, the thing gets wider by MIN_OVER or
    more within LOOK beyond it towards e (the shoulder that will sit on the fingers), it does not get narrower just below (closing
    fingers push a tapering thing along until they sit in its narrowest place), and the centroid lies at least MIN_OFF behind it
    (the other, longer part swings down)."""
    u, c, s, w = profile(est, yaw)
    if len(s) < 8:
        return []
    ws = w.copy()
    ws[1:-1] = np.where((w[1:-1] > 0) & (w[:-2] > 0) & (w[2:] > 0), (w[:-2] + 2 * w[1:-1] + w[2:]) / 4.0, w[1:-1])
    out = []
    for e in (1.0, -1.0):
        for i in range(len(s)):
            si = float(s[i])
            if e * si < MIN_OFF:
                continue
            pad = np.abs(s - si) <= PAD_HALF
            if pad.sum() < 2 or (w[pad] <= 0).any():
                continue
            w_pad = float(ws[pad].max())
            if w_pad > max_w:
                continue
            ahead = (e * (s - si) > LOOK[0]) & (e * (s - si) <= LOOK[1])
            below = (e * (si - s) > PAD_HALF) & (e * (si - s) <= 0.02) & (w > 0)
            if not ahead.any():
                continue
            wider = ahead & (ws >= w_pad + MIN_OVER)
            if not wider.any():
                continue
            if below.any() and float(ws[below].min()) < w_pad - 0.003:  # narrower just below: the pads would slide down there
                continue
            first = float(np.min(e * (s[wider] - si)))  # where the shoulder begins, from the pinch
            over = float(ws[ahead].max() - w_pad)
            live = w > 0
            end_hi = float(e * (s[live].max() if e > 0 else s[live].min()) - e * si)  # the up end beyond the pinch
            end_lo = float(e * si - e * (s[live].min() if e > 0 else s[live].max()))  # the low end below the pinch
            out.append((si, e, {"w_pad": round(w_pad, 4), "over": round(over, 4), "shoulder_at": round(first, 4), "up_len": round(end_hi, 4),
                                "low_len": round(end_lo, 4)}))
    # nearest to its shoulder first (the thing then slides least before the shoulder sits on the fingers), wide overhangs before slight ones
    out.sort(key=lambda o: o[2]["shoulder_at"] - 0.5 * min(o[2]["over"], 0.03))
    return out


def grasps_at(ctx, est, s_w, yaw=None, tol=0.008, n=16):
    """Top grasps square across the thing's axis (heading `yaw`) with the closing line within `tol` of s_w along it (nearest first)."""
    yaw = est.yaw if yaw is None else yaw
    u, c, _, _ = profile(est, yaw)
    aim = np.r_[c + s_w * u, est.table_z + 0.5 * est.height]
    cands = yield from ctx.call(G.candidates, est, n, False, aim=aim, axis_yaw=yaw, pool="cpu")

    def across(g):
        d = abs(_wrap(g.ang - yaw)) % math.pi
        return abs(d - math.pi / 2) < math.radians(6)

    out = [g for g in cands if not g.side and across(g) and abs(float((g.pos[:2] - c) @ u) - s_w) <= tol]
    out.sort(key=lambda g: abs(float((g.pos[:2] - c) @ u) - s_w) + 0.2 * g.cost)
    return out


def _about(axis, ang):
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _rz(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def plan_lay(arms, arm, q_now, R0, pts, dyaw, leans_deg=(0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 75.0, -75.0)):
    """One hand rotation for laying a hanging thing down: the grasp's rotation turned by dyaw about the vertical and leaned about the
    closing axis by as little as the arm needs to reach every point of `pts` (TCP positions along the way) on one joint branch (the
    pinch is a hinge about that axis: the thing does not care how the hand leans). -> (R1 numpy, [q per point], lean_deg) or None."""
    R0 = np.asarray(R0.cpu().numpy() if hasattr(R0, "cpu") else R0, dtype=np.float64)
    Rt = _rz(dyaw) @ R0
    for lean in leans_deg:
        R1 = _about(Rt[:, 1], math.radians(lean)) @ Rt
        Rt1 = torch.tensor(R1, dtype=torch.float32)
        q, ok = arms.solve(arm, tuple(pts[0]), Rt1, q_now, seeds=16, iters=45)
        if not ok:
            continue
        qs = [q]
        for p in pts[1:]:
            q2, ok = arms.solve(arm, tuple(p), Rt1, qs[-1], seeds=12, iters=45)
            if not ok or float((q2 - qs[-1]).abs().max()) > 1.3:
                ok = False
                break
            qs.append(q2)
        if ok:
            return R1, qs, lean
    return None


def _stands(ctx, arm, lag=0.004):
    """Stop test for a slow descent: the hand is `lag` above where it was told to be (the fingers stand on something)."""
    arms = ctx.arms

    def test():
        pc, _ = arms.fk(arm, ctx.tq[arm])
        pa, _ = arms.fk(arm, ctx.q[arm])
        return "held up" if float(pa[2] - pc[2]) > lag else None

    return test


def hang_angle_job(cam, rgb, prompts, pinch, d_low, low_len, robot, lo=0.0, hi=90.0, skip=0.035, max_px=5000, near_px=45.0):
    """How steeply a thing hangs from the fingers, from one head image: its line from the pinch (known: the hand's own pose) down
    towards its low end, in the vertical plane it can swing in, is turned until it lies on the thing's mask and ends where the mask
    ends. Only masks that are small and reach the hand count (the case under it and the other things are also 'tools' to SAM 3).
    -> (deg from level, cover)."""
    from .. import seg as SG

    res = SG.segmenter().many(rgb, list(prompts), 0.08, 60)
    u0, v0, d0 = cam.project(np.asarray(pinch, dtype=np.float64)[None])
    union = np.zeros(rgb.shape[:2], bool)
    for p in prompts:
        for m in res[p][1]:
            a = float(m.sum())
            if a > max_px or (robot is not None and (m & robot).sum() > 0.5 * a):
                continue
            vs, us = np.nonzero(m)
            if float(np.min(np.hypot(us - u0[0], vs - v0[0]))) > near_px:
                continue
            union |= m
    if robot is not None:
        union &= ~robot
    if union.sum() < 30:
        return None, 0.0
    d3 = np.array([d_low[0], d_low[1], 0.0])
    ts = np.linspace(skip, max(skip + 0.02, low_len - 0.006), 24)
    tb = np.linspace(low_len + 0.012, low_len + 0.03, 6)
    fs = np.arange(lo, hi + 0.5, 1.0)

    def share(f, t):
        r = math.radians(f)
        P = np.asarray(pinch, dtype=np.float64) + t[:, None] * (math.cos(r) * d3 - math.sin(r) * np.array([0.0, 0.0, 1.0]))
        u, v, d = cam.project(P)
        ok = (d > 0.02) & (u >= 0) & (u < union.shape[1]) & (v >= 0) & (v < union.shape[0])
        return float(union[v[ok].astype(int), u[ok].astype(int)].mean()) if ok.sum() >= max(3, len(t) // 2) else 0.0

    cover = np.array([share(f, ts) for f in fs])
    score = cover - 0.5 * np.array([share(f, tb) for f in fs])
    best = float(score.max())
    if best <= 0:
        return None, 0.0
    k = score >= best - 0.06
    return float(fs[k].mean()), float(cover[k].mean())


def lay_down(ctx, held, p_final, d_low, low_len, dyaw, z_high, prompts=None, v=0.010, v_down=0.008, rise=0.07, release_cmd=1.0, inset=0.015,
             hang_default=75.0, lead_deg=4.0, flat_deg=15.0, level_deg=45.0):
    """Carry a hanging thing to its place and lay it down. p_final: the TCP when the thing lies in its place (the pinched spot there);
    d_low (2,): unit vector, in the place, from the pinched spot towards the end that hangs down; low_len: how far that end is.
    The pinch is a hinge and the thing hangs on its shoulder: it may be pulled (the shoulder holds), never pushed (pushed against its
    standing low end at a steep angle it leaves the fingers: held-out, 8 of 10). So the hand goes round the low end, never nearer
    to it than low_len:
    1. hanging, high enough for the low end to clear the case's rim, to over the place; there the head camera reads how steeply the
       thing hangs (hang_angle_job; 60-88 deg, by how its shoulder rests on the fingers);
    2. the hand comes down onto the circle of radius low_len about C, the point `inset` inside the place's end where the low end
       belongs, a few degrees above the hanging angle: the low end is then just over the floor, just short of C;
    3. round that circle: the low end touches at C and stays there while the thing turns down to flat_deg;
    4. the rest of the way down and the last `inset` towards the end wall (at this flat angle the low end slides), until the fingers
       stand on what is beside the place; let go; rise.
    -> (ok, info). held.lost is set when the gripper reads empty on the way."""
    a, arms = held.arm, ctx.arms
    p0, R0 = arms.fk(a, ctx.q[a])
    p0 = p0.numpy().astype(np.float64)
    R0 = np.asarray(R0.cpu().numpy() if hasattr(R0, "cpu") else R0, dtype=np.float64)
    p_final = np.asarray(p_final, dtype=np.float64)
    d3 = np.array([d_low[0], d_low[1], 0.0])
    up3 = np.array([0.0, 0.0, 1.0])
    C = p_final + (low_len - inset) * d3  # (at the pinch's final height: the circle's centre)

    def on_circle(deg):
        f = math.radians(deg)
        return C - low_len * math.cos(f) * d3 + low_len * math.sin(f) * up3

    def way(f_in):
        arc = [on_circle(f) for f in np.arange(f_in - 9.0, flat_deg + 1.0, -9.0)] + [on_circle(flat_deg)]
        return [on_circle(f_in)] + arc + [p_final]

    f_in = min(88.0, hang_default + lead_deg)
    plan = None
    for zh in (z_high, z_high - 0.02, z_high - 0.04, z_high - 0.06):
        hover = on_circle(80.0)
        hover[2] = max(zh, hover[2] + 0.01)
        plan = yield from ctx.call(plan_lay, arms, a, ctx.q[a].clone(), R0, [hover] + way(f_in), dyaw, pool="cpu")
        if plan is not None:
            break
    if plan is None:
        ctx.note("lay: no pose over the place")
        return False, {"why": "no pose"}
    R1, qs, lean = plan
    Rt1 = torch.tensor(R1, dtype=torch.float32)
    thin = held.plan.g.cw <= 0.012
    had = float(ctx.grip[a]) >= (S.EMPTY_READ if thin else S.SLIP_READ)

    def slipped():
        return "slipped" if had and float(ctx.grip[a]) < (S.EMPTY_READ if thin else 0.5 * S.SLIP_READ) else None

    def lost(name, info):
        ctx.note("lay: slipped during", name)
        held.lost = True
        return False, dict(info, why="slipped " + name)

    info = {"lean_deg": lean, "z_high": round(float(hover[2] - TZ), 3)}
    up = np.array([p0[0], p0[1], max(p0[2], hover[2])])
    over = np.array([hover[0], hover[1], up[2]])
    for name, pa, pb, Ra, Rb in (("hang_up", p0, up, R0, None), ("hang_carry", up, over, R0, R1), ("hang_over", over, hover, R1, None)):
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        m = Line(arms, a, ctx.q[a], pa, pb, Ra, 0.0, v=v, R1=Rb, lim=0.035, eased=name == "hang_carry", cap=0, what=name)
        if not m.ok:
            m = JointMove(qs[0], 0.0, v=0.035, tol=0.02, cap=120, what=name + "_joint")
        if (yield from ctx.run({a: m}, name, until=slipped)):
            yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
            return lost(name, info)
    yield from ctx.steps(3)  # let it stop swinging
    pin, _ = arms.fk(a, ctx.q[a])
    pin = pin.numpy().astype(np.float64)
    hang = None
    if prompts:
        from ..cameras import robot_mask

        hang, cover = yield from ctx.call(hang_angle_job, ctx.head, ctx.rgb("cam_head").copy(), list(prompts), pin - np.array([0.0, 0.0, 0.008]), d_low, low_len,
                                          robot_mask(ctx.head, arms, ctx.q, grow=1.0))
        info.update({"hang_deg": None if hang is None else round(hang, 1), "hang_cover": round(cover, 2)})
        if hang is None or cover < 0.6:
            hang = None
        if ctx.shell.hook:  # development: keep the image of this look
            ctx.shell.hook("look", ctx, {"rgb": ctx.rgb("cam_head").copy(), "cam": ctx.head, "view": None, "kind": "hang", "arm": a})
    if ctx.shell.hook:  # development record: the true pose of the thing while it hangs over its place
        ctx.shell.hook("pose", ctx, {"c": pin[:2]})
    if hang is not None and hang < level_deg:
        # it has stayed (nearly) level in the fingers (taken close over its centre of mass, or wedged): straight down over its place
        f_in = hang
        legs = [np.array([p_final[0], p_final[1], pin[2]]), p_final]
    else:
        f_in = min(88.0, (hang_default if hang is None else hang) + lead_deg)
        pts = way(f_in)
        legs = [np.array([pts[0][0], pts[0][1], pin[2]])] + pts
    prev, why = pin, None
    for k, nxt in enumerate(legs):
        if np.linalg.norm(nxt - prev) < 1e-4:
            continue
        last = k >= len(legs) - 2  # the last legs: the fingers may come to stand on what is beside the place
        m = Line(arms, a, ctx.q[a], prev, nxt, Rt1, 0.0, v=v_down, lim=0.03, cap=0, what="lay")
        if not m.ok:
            qn, okn = arms.solve(a, tuple(nxt), Rt1, ctx.q[a], seeds=12, iters=45)
            if not okn:
                why = "no path"
                break
            m = JointMove(qn, 0.0, v=0.02, tol=0.02, cap=60, what="lay_joint")
        test = _stands(ctx, a)
        why = yield from ctx.run({a: m}, "lay_down" if k == 0 else None, until=(lambda: slipped() or test()) if last else slipped)
        if why == "slipped":
            yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
            return lost(f"lay {k}/{len(legs)}", info)
        if ctx.shell.hook and k in (1, len(legs) - 2) and len(legs) > 3:
            ctx.shell.hook("pose", ctx, {"c": nxt[:2]})
        if why == "held up":
            ctx.tq[a] = ctx.q[a].clone()
            break
        prev = nxt
    pe, _ = arms.fk(a, ctx.q[a])
    info.update({"in_deg": round(f_in, 1), "stop": why, "tcp": np.round(pe.numpy().astype(np.float64) - np.array([0.0, 0.0, TZ]), 4).tolist(),
                 "final": np.round(p_final - np.array([0.0, 0.0, TZ]), 4).tolist()})
    yield from ctx.run({a: Grip(None, release_cmd, min_t=3, cap=10, ramp=0.15, what="let_go")}, "let_go")
    yield from ctx.steps(4)
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, rise]), Rt1, release_cmd, 0.012, cap=int(rise / 0.012) + 14, what="rise")}, "rise")
    yield from ctx.run({a: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="open")}, "open")
    return True, info
