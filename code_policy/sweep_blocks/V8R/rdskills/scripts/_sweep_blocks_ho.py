"""sweep_blocks: the library's hanging handover (rdskills.handover.handover_hanging, copied unchanged) with one change, REFIT_ALONG
(p_sweep, 2026-12-02).

The receiver takes the hanging handle below the giver's fingers. The library moves that take point by the head camera's confident
look (handover.refit) only ACROSS the giver's closing axis, taking the pinch to hold the brush straight along it. Development runs
(seed 300, the brush's true pose as the label, 30 handovers): the true handle was 7-85 mm from the assumed take point (median 24),
all of it along the receiver's own approach and towards the receiver, while across it was 0-37 mm (median 4); the receiver's
fingers hold what lies within about 35 mm towards it and 12 mm away, so the far ones closed on nothing. The look's fitted turn grew
with that offset (yaw -1..-46 deg). So with a confident look the take point is where that look puts the handle, in both directions
(at most ALONG_MAX from below the fingers). Nothing fitted to the truth: the take point is the look's own geometry.
"""

import math

import numpy as np
import torch

from .. import calib, grasp as G, handover as HO, objects as O, skills as S
from ..motion import Grip, Hold, JointMove, Line, line_or_move, safe_joint_move

TZ = calib.TABLE_Z
ALONG_MAX = 0.06  # [src:hand-set] the take point is moved at most this far from below the giver's fingers (the library: 3 cm across)


def handover_hanging(ctx, held, axis_w, down_w, prompts=None, below=0.085, pre_d=0.09, back=0.08, close=0.0, retreat=True, head_up=True, cam_up=None,
                     along=True):
    """Pass a long tool, held by its working end, to the other hand by its handle (see the note above HANG_MEETS).
    held: the giver's skills.Held; axis_w, down_w: the tool's axis (handle -> working part) and working side in the env frame as it
    lay when grasped (tooluse.analyse on the table). head_up: held by the neck (the handle hangs down) or, False, by the end of the
    handle (the working part hangs down); see handover.hang_rotation for which one suits. prompts: SAM 3 prompts for the tool; with them the head camera checks where the
    handle really hangs before the receiver comes (refit), else it is taken to hang straight below the giver's fingers.
    retreat=False: the giver stays where it backed out to (the caller moves both arms on at once: the receiver should not wait with the
    tool in its fingers). -> the receiver's skills.Held, or None (nothing reachable: the giver still holds it; or the receiver's
    fingers closed on nothing)."""
    arms, g = ctx.arms, held.arm
    r = 1 - g
    pl = yield from ctx.call(HO.hang_plan, arms, g, held.plan.R, np.asarray(axis_w, dtype=np.float64), np.asarray(down_w, dtype=np.float64), ctx.q.clone(),
                             below=below, pre_d=pre_d, head_up=head_up, cam_up=cam_up, pool="cpu")
    if pl is None:
        ctx.note("hanging handover: no plan")
        return None
    ctx.note("hanging handover plan", {"head_up": bool(head_up), "tcp": np.round(pl["tcp"], 3).tolist(), "towards": np.round(pl["towards"][:2], 2).tolist(),
                                       "come": np.round(pl["come"][:2], 2).tolist(), "room": round(pl["room"], 3)})
    cg = float(ctx.tg[g])
    # the giver: straight up to the meeting height (the handle must clear the table when it swings down), then across, turning
    p0, _ = arms.fk(g, ctx.q[g])
    p0 = p0.numpy().astype(np.float64)
    up = np.array([p0[0], p0[1], max(p0[2], pl["tcp"][2])])
    ms_other = None
    if float((ctx.q[r] - ctx.shell.q_wide[r]).abs().max()) > 0.05:
        ms_other = JointMove(ctx.shell.q_wide[r], 1.0, v=0.13, tol=0.03, cap=60, what="park")
    for name, pa, pb, Ra, Rb in (("give_up", p0, up, held.plan.R, None), ("give_hang", up, pl["tcp"], held.plan.R, pl["R"])):
        if np.linalg.norm(pb - pa) < 1e-4 and Rb is None:
            continue
        m = Line(arms, g, ctx.q[g], pa, pb, Ra, cg, v=0.012, R1=Rb, lim=0.05, eased=name == "give_hang", cap=0, what=name)
        if not m.ok:
            m = JointMove(pl["q_giver"] if name == "give_hang" else ctx.q[g], cg, v=0.05, tol=0.02, cap=140, what=name + "_joint")
        ms = {g: m}
        if ms_other is not None:
            ms[r], ms_other = ms_other, None
        yield from ctx.run(ms, name)
    yield from ctx.steps(6)  # what swing is left dies down
    pg, Rn = arms.fk(g, ctx.q[g])
    pg, Rn = pg.numpy().astype(np.float64), HO._np(Rn)
    P = pg + HO.shape_in_hand(held) @ Rn.T  # where a rigid hold would have it now
    lay, sure = held.lay, False
    if prompts:
        now = yield from HO.refit(ctx, held, prompts)
        sure = bool(now.info_fit["moved"]) and (now.info_fit["iou"] or 0.0) >= 0.6
        if sure:
            P, lay = now.est.points, now.lay
    # Where the receiver takes it: straight below the giver's fingers. Along the giver's closing axis that is exact (closing pads
    # turn a handle flush between them, and the pinch cannot swing that way); across it the tool swings by gravity, and only a
    # confident look (refit) moves the take point that way - the receiver comes fully open, which forgives 3 cm.
    z_take = float(pg[2] - below)
    band = P[np.abs(P[:, 2] - z_take) < 0.012]
    c = pg[:2].copy()
    if sure and len(band) >= 12 and along:
        # the confident look's handle, in both directions: the hanging brush also swings along the giver's closing axis (see the module note)
        d = band[:, :2].mean(0) - pg[:2]
        n = float(np.linalg.norm(d))
        c = c + (d * min(1.0, ALONG_MAX / n) if n > 1e-9 else 0.0)
        ctx.note("hanging handover: take from the look", {"shift_mm": np.round(1000 * (c - pg[:2]), 1).tolist()})
    elif sure and len(band) >= 12:
        w = np.cross(np.array([0.0, 0.0, 1.0]), Rn[:, 1])[:2]  # level, across the giver's closing axis
        if float(np.linalg.norm(w)) > 0.5:
            w = w / np.linalg.norm(w)
            c = c + float(np.clip((band[:, :2].mean(0) - pg[:2]) @ w, -0.03, 0.03)) * w
    p_take = np.array([c[0], c[1], z_take])
    Rr = pl["R_take"]
    Rr_t = torch.tensor(Rr, dtype=torch.float32)
    q_take, ok1 = arms.follow(r, torch.tensor(p_take, dtype=torch.float32), Rr_t, pl["q_take"], iters=40)
    pre = p_take - pre_d * Rr[:, 0]
    q_pre, ok2 = arms.follow(r, torch.tensor(pre, dtype=torch.float32), Rr_t, q_take, iters=40)
    if head_up and ok1 and ok2:
        from ._sweep_blocks_midpoint import plan as midpoint_plan
        alternative,measure=yield from ctx.call(midpoint_plan,arms,r,ctx.q[g].clone(),P,pg,Rr[:,0],Rr,q_take,p_take,pre_d,sure,pool="cpu")
        ctx.note("visible handle midpoint",measure)
        if alternative is not None:
            p_take,pre,q_take,q_pre=alternative
            ctx.note("received nearer handle centre",measure["shift_mm"])
    ctx.note("hanging handover: take at", np.round(p_take, 3).tolist(), {"handle_off_mm": round(1000 * float(np.linalg.norm(c - pg[:2])), 1), "section_pts": int(len(band)),
                                                                           "ik": bool(ok1 and ok2)})
    if not (ok1 and ok2):
        return None
    H = HO.hand_points(arms, g, ctx.q[g])
    yield from ctx.run({r: safe_joint_move(arms, r, ctx.q[r], q_pre, 1.0, via=ctx.shell.q_wide[r], v=0.13, tol=0.02, cap=70, what="take_pre", obstacles=H)}, "take_pre")
    yield from ctx.run({r: line_or_move(arms, r, ctx.q[r], pre, p_take, Rr_t, 1.0, q_take, v=0.012, lim=0.08, v_end=0.005, end_len=0.02, settle_tol=0.01, cap=40,
                                        what="take_in")}, "take_in")
    yield from ctx.run({r: Grip(None, close, min_t=3, cap=14, ramp=0.2, what="take_close")}, "take_close")
    yield from ctx.run({r: Hold(None, close, n=3, what="take_squeeze")}, "take_squeeze")
    ref = float(ctx.grip[r])
    if ref < S.SLIP_READ:
        ctx.note("hanging handover: receiver closed on nothing", round(ref, 3))
        yield from ctx.run({r: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="take_open")}, "take_open")
        yield from ctx.run({r: line_or_move(arms, r, ctx.q[r], p_take, pre, Rr_t, 1.0, q_pre, v=0.012, lim=0.08, cap=30, what="take_out")}, "take_out")
        yield from S.retreat(ctx, r)
        return None
    # the giver lets go and backs out along its own fingers
    yield from ctx.run({g: Grip(None, 1.0, min_t=3, cap=10, ramp=0.25, what="give_open")}, "give_open")
    p, R = arms.fk(g, ctx.q[g])
    p, a = p.numpy().astype(np.float64), HO._np(R)[:, 0]
    yield from ctx.run({g: Line(arms, g, ctx.q[g], p, p - back * a, R, 1.0, 0.012, cap=10, what="give_out")}, "give_out")
    if retreat:
        yield from S.retreat(ctx, g)
    now_r = float(ctx.grip[r])
    ctx.note("hanging handover: receiver holds", round(now_r, 3), "was", round(ref, 3))
    if now_r < S.SLIP_READ:
        return None
    res = held.est.res
    est = O.summarise(P, res, source="in hand", seen=1.0, table_z=float(P[:, 2].min()) - 0.5 * res, mode="shadow")
    y = Rr[:, 1]
    pp = G.PickPlan(r, G.Grasp(p_take.copy(), math.atan2(y[1], y[0]), 0.5 * calib.OPEN_GAP, calib.gap_of_reading(ref), 0.0, float(p_take[2] - TZ), False, "handle"),
                    Rr_t, p_take.copy(), pre.copy(), p_take.copy(), ctx.q[r].clone(), q_pre.clone(), ctx.q[r].clone(), 0.0, 0.0)
    out = S.Held(r, pp, est, now_r, 1)
    out.lay = lay
    out.info_fit = {"hang": True, "head_up": bool(head_up), "towards": np.asarray(pl["towards"], dtype=np.float64), "come": np.asarray(pl["come"], dtype=np.float64)}
    return out
