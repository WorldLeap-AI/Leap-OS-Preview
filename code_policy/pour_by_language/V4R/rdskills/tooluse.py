"""Using a held tool whose working edge has to run along the table: a brush sweeps, a scraper scrapes, a squeegee wipes.

The tool is known as the perceived shape of the thing in the hand (skills.Held: hull points and the grasp pose; after a handover the
receiver's Held). `analyse` reads the tool's geometry off that shape in the hand's frame with nothing but 'a tool is a long handle with
a wider working part at one end': the handle axis, where the wide part is, and to which side of the handle line it sticks out (the
bristles of a brush, the blade of a scraper). `plan_sweep` turns the hand so that this side points straight down with its edge on the
table and moves the edge along a straight stroke; `sweep` (a skill generator) runs it. Nothing here names a task or an object.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
import torch

from . import calib
from .motion import JointMove, Path, densify

TZ = calib.TABLE_Z


def _np(R):
    return np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)


@dataclass
class Tool:
    """A held tool in the holding hand's TCP frame (x = approach, y = closing axis, z = link6 z)."""

    axis: np.ndarray  # unit vector along the handle, from the hand towards the working part
    down: np.ndarray  # unit vector, square to `axis`, from the handle line to the working edge: it must point down in use
    edge: np.ndarray  # the middle of the working edge (the tips of the bristles)
    row: float  # length of the working edge along `axis`
    reach: float  # how far the working edge lies from the TCP along `down`
    info: dict
    spine: np.ndarray | None = None  # the point of the handle line above the middle of the working edge (where the tool is stiffest to hold)
    grip: np.ndarray | None = None  # the middle of the handle (where to hold it when the working part must stay free)
    handle_axis: np.ndarray | None = None  # unit vector along the handle, towards the working part

    @property
    def side(self):
        return np.cross(self.axis, self.down)


def _slices(Ph, c, ax, slice_len):
    """Width of the thing across `ax` in slices along it -> (slice index of every point, widths, s of every point)."""
    s = (Ph - c) @ ax
    lat = (Ph - c) - np.outer(s, ax)
    k = np.floor((s - s.min()) / slice_len).astype(int)
    n = int(k.max()) + 1
    width = np.zeros(n)
    for i in range(n):
        m = k == i
        if m.sum() > 4:
            ev = np.linalg.eigvalsh(np.cov(lat[m].T))
            width[i] = 4.0 * math.sqrt(max(float(ev[-1]), 0.0))  # ~ full extent of a uniform slab along its widest direction
    return k, width, s


def _longest_run(flags):
    best, run = (0, 0), None
    for i in range(len(flags) + 1):
        if i < len(flags) and flags[i]:
            run = i if run is None else run
        elif run is not None:
            if i - run > best[1] - best[0]:
                best = (run, i)
            run = None
    return best


def _parts(Ph, c, ax, slice_len, wide):
    """-> (mask of the working part: the longest run of wide slices, mask of the handle: the longest run of narrow slices), or None.
    (Runs, not all slices: the last, partly filled slice at the far end of the working part is narrow too.)"""
    k, width, s = _slices(Ph, c, ax, slice_len)
    if width.max() < 0.02:
        return None
    is_wide = width >= wide * width.max()
    h0, h1 = _longest_run(is_wide)
    n0, n1 = _longest_run(~is_wide & (width > 0))
    head = (k >= h0) & (k < h1)
    handle = (k >= n0) & (k < n1)
    if head.sum() < 20 or handle.sum() < 20:
        return None
    return head, handle


def analyse(Ph, slice_len=0.01, wide=0.6, min_offset=0.004, junction=0.03):
    """Tool geometry from the held (or lying) thing's points (rows; any frame). The handle = the longest run of slices along the main
    axis that are narrow across it, the working part ('head') = the longest run of wide ones (wider than `wide` x the widest).
    The tool's `axis` is the head's own long axis (a brush's handle is bent against its bristle row); `down` is square to it in the
    head's flat plane, towards the side on which the head sticks out beyond the handle where the two join (the handle carries on
    along the head's back: the bristles are on the other side). -> Tool, or None when the thing has no such part."""
    Ph = np.asarray(Ph, dtype=np.float64)
    if len(Ph) < 50:
        return None
    c = Ph.mean(0)
    ax = np.linalg.eigh(np.cov((Ph - c).T))[1][:, -1]
    got = _parts(Ph, c, ax, slice_len, wide)
    if got is None:
        return None
    head, handle = got
    hc, dc = Ph[handle].mean(0), Ph[head].mean(0)
    ah = np.linalg.eigh(np.cov((Ph[handle] - hc).T))[1][:, -1]
    ah = ah if (dc - hc) @ ah > 0 else -ah  # the handle's own line, towards the head
    w, V = np.linalg.eigh(np.cov((Ph[head] - dc).T))
    axis = V[:, -1] if V[:, -1] @ ah > 0 else -V[:, -1]  # the head's long axis, away from the handle
    side = V[:, -2] - (V[:, -2] @ axis) * axis  # across the head, in its flat plane
    side /= np.linalg.norm(side)
    # where the two join: how the head's cross-section lies about the handle line
    sh = (Ph[head] - hc) @ ah
    near = sh < float(np.percentile(sh, 2.0)) + junction
    lat = (Ph[head][near] - hc) - np.outer((Ph[head][near] - hc) @ ah, ah)
    lj = lat @ side
    if near.sum() < 20:
        return None
    off = 0.5 * (float(np.percentile(lj, 2.0)) + float(np.percentile(lj, 98.0)))
    if abs(off) < min_offset:
        return None
    down = side if off > 0 else -side
    d = (Ph[head] - dc) @ down
    lo, tip = float(np.percentile(d, 2.0)), float(np.percentile(d, 98.0))  # the head's back and its working edge
    sa = (Ph[head] - dc) @ axis
    s_lo, s_hi = float(np.percentile(sa, 2.0)), float(np.percentile(sa, 98.0))
    mid = dc + 0.5 * (s_lo + s_hi) * axis
    edge = mid + tip * down
    spine = mid + min(lo + 0.012, 0.5 * (lo + tip)) * down  # just inside the head's back
    sg = (Ph[handle] - hc) @ ah
    grip = hc + 0.5 * (float(np.percentile(sg, 2.0)) + float(np.percentile(sg, 98.0))) * ah
    if float(axis @ ah) < math.cos(math.radians(45.0)) or s_hi - s_lo < 0.03 or float(np.ptp(sg)) < 0.05:
        return None  # not a handle with a working part on its end (or a poor shape estimate)
    return Tool(axis, down, edge, s_hi - s_lo, float(edge @ down),
                {"row_cm": round(100 * (s_hi - s_lo), 1), "head_cm": round(100 * (tip - lo), 1), "handle_cm": round(100 * float(np.ptp(sg)), 1),
                 "junction_offset_cm": round(100 * abs(off), 1), "bend_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(axis @ ah))))), 1),
                 "edge": np.round(edge, 3).tolist()}, spine, grip, ah)


def handle_and_body(P, slice_len=0.01, wide=0.6):
    """A thing with a handle (a dustpan, a pan, a mallet), from its points (any frame): -> dict(grip = the middle of the handle,
    axis = unit vector along the handle towards the body, body = the body's centre, far = the body's far end along the axis from its
    centre (m), half = the body's half width across the axis), or None."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 50:
        return None
    c = P.mean(0)
    ax = np.linalg.eigh(np.cov((P - c).T))[1][:, -1]
    got = _parts(P, c, ax, slice_len, wide)
    if got is None:
        return None
    head, handle = got
    hc, bc = P[handle].mean(0), P[head].mean(0)
    ah = np.linalg.eigh(np.cov((P[handle] - hc).T))[1][:, -1]
    ah = ah if (bc - hc) @ ah > 0 else -ah
    sg = (P[handle] - hc) @ ah
    grip = hc + 0.5 * (float(np.percentile(sg, 2.0)) + float(np.percentile(sg, 98.0))) * ah
    sb = (P[head] - bc) @ ah
    lat = (P[head] - bc) - np.outer(sb, ah)
    side = np.linalg.eigh(np.cov(lat.T))[1][:, -1]
    return {"grip": grip, "axis": ah, "body": bc, "far": float(np.percentile(sb, 98.0)), "near": float(np.percentile(sb, 2.0)),
            "half": 0.5 * float(np.percentile(lat @ side, 98.0) - np.percentile(lat @ side, 2.0)), "handle_len": float(np.ptp(sg))}


def tool_rot(tool: Tool, heading):
    """Hand rotation (3, 3) that lays the tool's handle axis along the horizontal `heading` (2,) with its working edge straight down."""
    a_w = np.array([heading[0], heading[1], 0.0], dtype=np.float64)
    a_w /= np.linalg.norm(a_w)
    d_w = np.array([0.0, 0.0, -1.0])
    Bw = np.stack((a_w, d_w, np.cross(a_w, d_w)), 1)
    Bh = np.stack((tool.axis, tool.down, tool.side), 1)
    return Bw @ Bh.T


@dataclass
class SweepPlan:
    arm: int
    q_above: torch.Tensor
    traj: list
    R: torch.Tensor
    start: np.ndarray
    end: np.ndarray
    info: dict


def plan_sweep(arms, arm, q_now, tool: Tool, start_xy, end_xy, press=0.004, lift=0.035, step=0.008, lim=0.06, min_clear=0.006, lead=0.0, half=0.012,
               lean_deg=(0.0, 15.0, -15.0, 30.0, -30.0)):
    """One sweep stroke: the middle of the tool's working edge goes from start_xy to end_xy on the table (pressed `press` into it: the
    bristles bend), the edge square to the stroke. Both ways of laying the handle (to the left or the right of the stroke) are tried,
    and the tool may lean about its edge by lean_deg (the edge stays on the table; a hand straight down only reaches the near half of
    the table); the hand must stay `min_clear` above the table (half: the fingers' half opening around the tool, for that check).
    The least lean that works is taken. -> SweepPlan (joints above the start, then down, the stroke, up) or None."""
    a, b = np.asarray(start_xy, dtype=np.float64), np.asarray(end_xy, dtype=np.float64)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-3:
        return None
    d /= L
    best, why = None, []
    for lean, sgn in [(l, s_) for l in lean_deg for s_ in (1.0, -1.0)]:
        if best is not None and abs(lean) > abs(best[2]):
            break
        heading = sgn * np.array([-d[1], d[0]])
        R = tool_rot(tool, heading)
        if lean:  # about the edge's own direction (the handle axis laid along `heading`)
            k = np.array([heading[0], heading[1], 0.0])
            K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
            th = math.radians(lean)
            R = (np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)) @ R
        Rt = torch.tensor(R, dtype=torch.float32)
        off = R @ tool.edge  # the working edge's middle seen from the TCP, world axes
        z = TZ - press - off[2]

        def tcp(xy, dz=0.0):
            return np.array([xy[0] - off[0], xy[1] - off[1], z + dz])

        n = max(2, int(math.ceil(L / step)))
        pts = [tcp(a - d * lead, lift), tcp(a - d * lead, 0.5 * lift), tcp(a - d * lead)] + [tcp(a + d * (L * i / n)) for i in range(1, n + 1)] + [tcp(b, 0.5 * lift), tcp(b, lift)]
        q0, ok = arms.solve(arm, tuple(pts[0]), Rt, q_now, seeds=32, iters=60)
        if not ok:
            why.append("start out of reach")
            continue
        q, traj, good = q0, [], True
        for p in pts[1:]:
            q, okf = arms.follow(arm, torch.tensor(p, dtype=torch.float32), Rt, q, iters=30)
            if not okf or (traj and float((q - traj[-1]).abs().max()) > 0.5):
                good = False
                break
            traj.append(q)
        if not good:
            why.append("stroke not followable")
            continue
        if not bool(arms.clear(arm, torch.stack(traj), table_margin=min_clear - 0.008, half=half, static=False).all()):
            why.append("hand too low")
            continue
        move = float((q0 - torch.as_tensor(q_now, dtype=torch.float32)).abs().max())
        if best is None or move < best[0]:
            best = (move, SweepPlan(arm, q0, densify(q0, traj, lim), Rt, a, b, {"handle_side": sgn, "lean_deg": lean, "tcp_z": round(float(z), 3), "steps": len(traj),
                                                                                "move": round(move, 2)}), lean)
    plan_sweep.why = why  # for the caller's log when there is no plan
    return None if best is None else best[1]


def sweep(ctx, plan: SweepPlan, grip=0.0, v=0.06):
    """Run a planned sweep stroke: to above its start (slowly: the hand may turn a lot with the tool in it), down, along, up."""
    a = plan.arm
    yield from ctx.run({a: JointMove(plan.q_above, grip, v=v, tol=0.02, cap=140, what="sweep_above")}, "sweep_above")
    yield from ctx.run({a: Path(plan.traj, grip, settle_tol=0.02, cap=6, what="sweep")}, "sweep")


# ---------------------------------------------------------------------------- a tool that hangs in the fingers (the pinch is a hinge)
# A long tool taken by its handle while it hung working part down (handover.handover_hanging, head_up=False) swings freely about
# the closing axis: where it points is set by gravity and by what it touches, not by the hand. So it is not carried in a chosen
# attitude; it is LAID on the table: the hand, pointing straight down, lowers until the far end of the working part touches, then
# moves on an arc about that point until the working side lies on the table. From there it is dragged sideways ALONG the closing axis
# (the hinge's own axis: the drag cannot turn it in the fingers). Lifted, it hangs again; every stroke starts by laying it down.
UP = np.array([0.0, 0.0, 1.0])


def _rot(axis, ang):
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def turn_over(arms, arm, q_now, R_now, pos, step_deg=10.0, lim=0.06):
    """Joint path that rolls the hand half a turn about its own pointing direction, staying where it is: a tool held by its handle with
    the working part ABOVE the fingers (an inverted pendulum) ends up hanging working part down (a pendulum). Rolling about the
    pointing direction keeps the tool's weight on the line between the fingers (as in pouring), so the hinge is not excited; and if
    the tool slips about the pointing direction, it slips towards hanging down, which is where it is being taken.
    -> (path, R_end (3x3)) or None when neither sense of the roll has an IK path."""
    R0 = _np(R_now)
    pos = np.asarray(pos, dtype=np.float64)
    for sgn in (1.0, -1.0):
        q, traj, good = torch.as_tensor(q_now, dtype=torch.float32), [], True
        n = int(round(180.0 / step_deg))
        for k in range(1, n + 1):
            R = _rot(R0[:, 0], sgn * math.pi * k / n) @ R0
            qn, ok = arms.follow(arm, torch.tensor(pos, dtype=torch.float32), torch.tensor(R, dtype=torch.float32), q, iters=40)
            if not ok or float((qn - q).abs().max()) > 0.6:
                good = False
                break
            q = qn
            traj.append(q)
        if good:
            return densify(torch.as_tensor(q_now, dtype=torch.float32), traj, lim), _rot(R0[:, 0], sgn * math.pi) @ R0
    return None


def laid_tool(held, towards):
    """The model of a hanging tool once it is laid on the table. held: the skills.Held of the hand that took it by the handle while it
    hung working part down; towards: the horizontal direction its working side pointed in then (held.info_fit["towards"]).
    Laid down, the working side points at the table and the working part lies behind the hand, on the side opposite to `towards`.
    -> (Tool in the frame of the hand pointing straight down, that hand rotation R (3x3, closing axis as when it took the tool),
    ell: how far the tool reaches below the fingers while it hangs), or None if the shape cannot be read."""
    R_take = np.asarray(held.plan.R.cpu().numpy() if hasattr(held.plan.R, "cpu") else held.plan.R, dtype=np.float64)
    b = np.array([towards[0], towards[1], 0.0])
    b /= np.linalg.norm(b)
    P0 = held.est.points - np.asarray(held.plan.pos, dtype=np.float64)
    Q = _rot(np.cross(UP, b), math.pi / 2)  # hanging -> laid: what pointed down points to -b, the working side (b) points down
    x, y = R_take[:, 0], R_take[:, 1]
    R_v = _rot(y, math.pi / 2 if np.cross(x, y)[2] > 0 else -math.pi / 2) @ R_take  # about its closing axis until it points down
    tool = analyse((P0 @ Q.T) @ R_v)
    if tool is None:
        return None
    return tool, R_v, float(-P0[:, 2].min())


@dataclass
class LaidSweep:
    arm: int
    q_above: torch.Tensor  # over the point where the tool's far end will touch down, the tool hanging clear of the table
    traj: list  # down, the laying arc, the stroke, (up)
    R: torch.Tensor
    info: dict


def plan_sweep_laid(arms, arm, q_now, tool: Tool, R_v, towards, ell, start_xy, end_xy, press=0.003, step=0.008, lim=0.06, min_clear=0.004, half=0.012,
                    clear=0.035, up=True, n_arc=12, lean_deg=(0.0, 20.0, 35.0), lead=0.03):
    """One stroke with a hanging tool (see the note above): lay it down so that the middle of its working edge is at start_xy, drag it
    to end_xy (which must lie along the hand's closing axis from start_xy, within ~15 deg), lift it clear (up=False: leave it lying,
    e.g. to rest it; start_xy == end_xy: only lay it down). tool, R_v, ell: from laid_tool. If only the lift at the end is out of
    reach, the plan ends with the tool still lying (info["lifted"] False): move the arm away before the next stroke.
    lean_deg: the hand may lean about its own closing axis, wrist towards the robot (the tool hangs on that axis, so it lies the same
    whatever the lean; a leaning hand reaches further across the table). The least lean with a path is taken.
    lead: a hanging tool does not hang plumb: its working side is the heavier one, so its far end leads by about this much (m) in the
    direction the working side points. The hand therefore comes down that far BEHIND the touch-down point and arcs over the top of
    it; coming down straight above it, the tool lies down the other way round, working side up (held-out sweep_blocks).
    -> LaidSweep or None (plan_sweep_laid.why)."""
    R_v = np.asarray(R_v, dtype=np.float64)
    a, b_ = np.asarray(start_xy, dtype=np.float64), np.asarray(end_xy, dtype=np.float64)
    t = np.array([towards[0], towards[1]], dtype=np.float64)
    t /= np.linalg.norm(t)
    d = b_ - a
    L = float(np.linalg.norm(d))
    plan_sweep_laid.why = None
    if L > 1e-3 and abs(float(d @ R_v[:2, 1])) < math.cos(math.radians(15.0)) * L:
        plan_sweep_laid.why = "stroke not along the closing axis"
        return None
    off = R_v @ tool.edge  # from the TCP to the middle of the working edge, tool laid
    z = TZ - press - off[2]
    hp = z - TZ  # the fingers' height above the table with the tool laid
    if not 0.02 < hp < ell - 0.01:
        plan_sweep_laid.why = f"fingers would be {hp:.3f} m above the table (tool reaches {ell:.3f})"
        return None
    T0 = np.array([a[0] - off[0], a[1] - off[1], z])
    lh = math.sqrt(ell * ell - hp * hp)
    O = T0[:2] - t * lh  # where the tool's far end touches down
    hang_z = TZ + ell + clear
    phi0 = math.pi / 2 + math.asin(min(max(lead, 0.0), 0.5 * ell) / ell)  # the hand starts behind the touch-down point, the tool's end leading
    P0 = O + t * ell * math.cos(phi0)
    z0 = TZ + ell * math.sin(phi0)
    pts = [np.array([P0[0], P0[1], hang_z]), np.array([P0[0], P0[1], z0 + 0.012]), np.array([P0[0], P0[1], z0 + 0.003])]
    phi_end = math.asin(hp / ell)
    for k in range(1, n_arc + 1):
        phi = phi0 + (phi_end - phi0) * k / n_arc
        xy = O + t * ell * math.cos(phi)
        pts.append(np.array([xy[0], xy[1], TZ + ell * math.sin(phi)]))
    n_lay = len(pts)
    if L > 1e-3:
        n = max(2, int(math.ceil(L / step)))
        pts += [np.array([T0[0] + d[0] * i / n, T0[1] + d[1] * i / n, z]) for i in range(1, n + 1)]
    n_core = len(pts)
    if up:  # up and back along the stroke (the far end of a stroke is where the arm has least room above it)
        last = pts[-1]
        bk = -d / L if L > 1e-3 else np.zeros(2)
        pts += [np.array([last[0] + 0.05 * bk[0], last[1] + 0.05 * bk[1], last[2] + 0.5 * (hang_z - last[2])]),
                np.array([last[0] + 0.10 * bk[0], last[1] + 0.10 * bk[1], hang_z])]
    why = []
    k_axis = R_v[:, 1]
    for lean in lean_deg:
        th = math.radians(lean)
        Rl = _rot(k_axis, th) @ R_v
        if lean and Rl[1, 0] < 0:  # the fingers must tip AWAY from the robot (wrist towards it)
            Rl = _rot(k_axis, -th) @ R_v
        Rt = torch.tensor(Rl, dtype=torch.float32)
        q0, ok = arms.solve(arm, tuple(pts[0]), Rt, q_now, seeds=32, iters=60)
        if not ok:
            why.append("lean %d: start out of reach" % lean)
            continue
        q, traj, good, lifted = q0, [], True, up
        for k, p in enumerate(pts[1:]):
            qn, okf = arms.follow(arm, torch.tensor(p, dtype=torch.float32), Rt, q, iters=40)
            if not okf or (traj and float((qn - traj[-1]).abs().max()) > 0.5):
                if k + 1 >= n_core:  # only the lift at the end is out of reach: the stroke is still worth making (the caller retreats)
                    lifted = False
                    break
                why.append("lean %d: path not followable at point %d of %d (laying ends at %d)" % (lean, k + 1, len(pts) - 1, n_lay - 1))
                good = False
                break
            q = qn
            traj.append(q)
        if not good:
            continue
        if not bool(arms.clear(arm, torch.stack(traj), table_margin=min_clear - 0.008, half=half, static=False).all()):
            why.append("lean %d: hand too low" % lean)
            continue
        return LaidSweep(arm, q0, densify(q0, traj, lim), Rt, {"fingers_up": round(hp, 3), "touch": np.round(O, 3).tolist(), "lay_pts": n_lay, "stroke": round(L, 3),
                                                                  "lean_deg": lean, "lifted": bool(lifted), "move": round(float((q0 - torch.as_tensor(q_now, dtype=torch.float32)).abs().max()), 2)})
    plan_sweep_laid.why = "; ".join(why)
    return None


def plan_drag_laid(arms, arm, q_now, tool: Tool, R_v, R_hand, pts_xy, steps=0.008, press=0.003, lim=0.06, min_clear=0.004, half=0.012):
    """Move a tool that already LIES on the table (plan_sweep_laid(..., up=False) laid it) without lifting it: the middle of its working
    edge goes through pts_xy in turn, the hand keeping its height and its rotation R_hand (the LaidSweep's R; R_v: the unleaned
    rotation the tool model belongs to). A leg along the hand's closing axis is a stroke (it pushes what lies before the edge), a leg
    along the tool's own axis only slides it, and going back along a stroke leaves what was swept where it is. Between strokes
    nothing is lifted, so no laying arc is needed (an arc costs ~45 control steps and needs the hand above the tool's far end, which
    is out of reach over the far half of the table). steps: metres per control step, one number or one per leg.
    press: one number, or one per leg: the hand's height then changes evenly along a leg from the leg before's to its own (a
    negative press carries the edge that much above the table, e.g. over the lip of what the things are pushed into).
    -> (joint path, number of legs completed, info). The path is cut where the hand cannot follow."""
    R_v = _np(R_v)
    off = R_v @ tool.edge
    zs = [TZ - float(p) - off[2] for p in press] if hasattr(press, "__len__") else [TZ - press - off[2]] * len(pts_xy)
    z = z_first = zs[0] if zs else TZ - off[2]
    Rt = torch.as_tensor(_np(R_hand), dtype=torch.float32)
    q0 = torch.as_tensor(q_now, dtype=torch.float32)
    p_now, _ = arms.fk(arm, q0)
    cur = np.array([float(p_now[0]) + off[0], float(p_now[1]) + off[1]])  # where the middle of the edge is now
    if not hasattr(steps, "__len__"):
        steps = [steps] * len(pts_xy)
    q, traj, done, why = q0, [], 0, None
    for a, st, z1 in zip(pts_xy, steps, zs):
        a = np.asarray(a, dtype=np.float64)
        d = a - cur
        n = max(1, int(math.ceil(float(np.linalg.norm(d)) / st)))
        seg, qs, good = [], q, True
        for i in range(1, n + 1):
            e = cur + d * i / n
            qn, okf = arms.follow(arm, torch.tensor([e[0] - off[0], e[1] - off[1], z + (z1 - z) * i / n], dtype=torch.float32), Rt, qs, iters=40)
            if not okf or float((qn - qs).abs().max()) > 0.5:
                good = False
                break
            qs = qn
            seg.append(qn)
        if not good:
            why = "leg %d of %d out of reach at %s" % (done + 1, len(pts_xy), np.round(e, 3).tolist())
            break
        if seg and not bool(arms.clear(arm, torch.stack(seg), table_margin=min_clear - 0.008, half=half, static=False).all()):
            why = "leg %d of %d: hand too low" % (done + 1, len(pts_xy))
            break
        traj += seg
        q, cur, z = qs, a, z1
        done += 1
    info = {"legs": done, "of": len(pts_xy), "points": len(traj), "why": why, "fingers_up": round(float(z_first - TZ), 3)}
    return (densify(q0, traj, lim) if traj else []), done, info


def plan_choke_laid(arms, arm, q_now, tool: Tool, R_v, R_hand, lean_deg=None, grip_drop=0.006, step=0.010, lim=0.06, half=0.025):
    """Take a LAID tool again right over its working part (as a person chokes up on a brush). Held by the far part of its handle a
    tool only hinges in the pinch: nothing but its own weight keeps the working edge on the table, so what it pushes against lifts
    it and it rides over. Held on the working part itself, above the middle of the edge, the pinch's axis runs through the part
    that stands on the table: the table then stops the hinge both ways and the hand can press the edge down.
    The tool lies as plan_sweep_laid(up=False) / plan_drag_laid left it, the hand still on the handle. The caller loosens the fingers
    (the tool settles on the table between them), runs this path (the open fingers travel along the handle to above the middle of
    the working edge, tool.spine, the hand `grip_drop` lower than that point), closes, and from then on uses the returned Tool and
    hand rotation with plan_drag_laid (press: how far the hand goes down from where it closed).
    lean_deg: None keeps the hand's lean; a number turns it first, in place, to that lean about its closing axis (wrist towards the
    robot): over the working part the hand is a handle's length further out, where only a leaning hand reaches.
    -> (joint path, Tool as held there, hand rotation there (3x3 tensor), info) or None (plan_choke_laid.why)."""
    plan_choke_laid.why = None
    if tool.spine is None:
        plan_choke_laid.why = "no spine point"
        return None
    R_v = _np(R_v)
    q0 = torch.as_tensor(q_now, dtype=torch.float32)
    p_now, _ = arms.fk(arm, q0)
    p_now = _np(p_now)
    off = R_v @ tool.edge
    up = R_v @ (tool.spine - tool.edge)  # from the middle of the working edge to the point to hold, the tool laid
    h = float(up[2]) - grip_drop  # the hand's height over the table there
    if h < 0.02:
        plan_choke_laid.why = "working part too low to hold (%.3f m)" % h
        return None
    p1 = np.array([p_now[0] + off[0] + up[0], p_now[1] + off[1] + up[1], TZ + h])
    R0, R1 = _np(R_hand), _np(R_hand)
    q, traj = q0, []
    if lean_deg is not None:
        k = R_v[:, 1]
        th = math.radians(lean_deg)
        R1 = _rot(k, th) @ R_v
        if lean_deg and R1[1, 0] < 0:  # the fingers tip AWAY from the robot, as in plan_sweep_laid
            R1 = _rot(k, -th) @ R_v
        M = R1 @ R0.T
        ang = math.atan2(0.5 * float(k @ np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])), 0.5 * (float(np.trace(M)) - 1.0))
        n = int(math.ceil(abs(ang) / math.radians(6.0))) if abs(ang) > 1e-3 else 0
        for i in range(1, n + 1):  # in place, about the closing axis: the loosened fingers stay around the handle
            qn, ok = arms.follow(arm, torch.tensor(p_now, dtype=torch.float32), torch.tensor(_rot(k, ang * i / n) @ R0, dtype=torch.float32), q, iters=40)
            if not ok or float((qn - q).abs().max()) > 0.5:
                plan_choke_laid.why = "cannot lean to %s deg where it is" % lean_deg
                return None
            q = qn
            traj.append(q)
    Rt = torch.tensor(R1, dtype=torch.float32)
    n = max(2, int(math.ceil(float(np.linalg.norm(p1 - p_now)) / step)))
    for i in range(1, n + 1):
        qn, ok = arms.follow(arm, torch.tensor(p_now + (p1 - p_now) * i / n, dtype=torch.float32), Rt, q, iters=40)
        if not ok or float((qn - q).abs().max()) > 0.5:
            plan_choke_laid.why = "out of reach %d of %d along the tool" % (i, n)
            return None
        q = qn
        traj.append(q)
    if not bool(arms.clear(arm, torch.stack(traj), table_margin=-0.004, half=half, static=False).all()):
        plan_choke_laid.why = "hand too low"
        return None
    held = replace(tool, edge=R_v.T @ np.array([-up[0], -up[1], -h]), reach=h)
    return densify(q0, traj, lim), held, Rt, {"along_m": round(float(np.linalg.norm((p1 - p_now)[:2])), 3), "hand_up": round(h, 3), "lean_deg": lean_deg,
                                             "points": len(traj)}


def turn_about_vertical(arms, arm, q_now, ang, step_deg=3.0, lim=0.06):
    """Joint path that turns the hand by `ang` (rad) about the vertical through its TCP, which stays where it is: turns a thing that
    lies on the table and is held from above about the point it is held at (to square it up). -> path or None."""
    q0 = torch.as_tensor(q_now, dtype=torch.float32)
    p, R = arms.fk(arm, q0)
    p, R0 = torch.as_tensor(_np(p), dtype=torch.float32), _np(R)
    n = max(1, int(math.ceil(abs(math.degrees(ang)) / step_deg)))
    q, traj = q0, []
    for i in range(1, n + 1):
        qn, ok = arms.follow(arm, p, torch.tensor(_rot(UP, ang * i / n) @ R0, dtype=torch.float32), q, iters=40)
        if not ok or float((qn - q).abs().max()) > 0.5:
            return None
        q = qn
        traj.append(q)
    return densify(q0, traj, lim)


def sweep_laid(ctx, plan: LaidSweep, grip=0.0, v=0.10):
    """Run a plan_sweep_laid plan: to above the touch-down point (the tool hanging), then down, the laying arc, the stroke, up."""
    a = plan.arm
    yield from ctx.run({a: JointMove(plan.q_above, grip, v=v, tol=0.02, cap=100, what="sweep_above")}, "sweep_above")
    yield from ctx.run({a: Path(plan.traj, grip, settle_tol=0.02, cap=6, what="sweep")}, "sweep")
