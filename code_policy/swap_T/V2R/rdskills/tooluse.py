"""Using a held tool whose working edge has to run along the table: a brush sweeps, a scraper scrapes, a squeegee wipes.

The tool is known as the perceived shape of the thing in the hand (skills.Held: hull points and the grasp pose; after a handover the
receiver's Held). `analyse` reads the tool's geometry off that shape in the hand's frame with nothing but 'a tool is a long handle with
a wider working part at one end': the handle axis, where the wide part is, and to which side of the handle line it sticks out (the
bristles of a brush, the blade of a scraper). `plan_sweep` turns the hand so that this side points straight down with its edge on the
table and moves the edge along a straight stroke; `sweep` (a skill generator) runs it. Nothing here names a task or an object.
"""

from __future__ import annotations

from dataclasses import dataclass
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


def analyse(Ph, slice_len=0.01, wide=0.6, min_offset=0.006):
    """Tool geometry from the held thing's points in the hand frame (rows). The handle = the slices along the main axis that are
    narrow across it, the working part = the run of wide slices (wider than `wide` x the widest); the tool's axis is the handle's own
    line (the main axis of the whole thing leans towards the side the working part sticks out to); `down` points from that line to
    the working part's far side. -> Tool, or None when the thing has no wide part sticking out to one side."""
    Ph = np.asarray(Ph, dtype=np.float64)
    if len(Ph) < 50:
        return None
    c = Ph.mean(0)
    ax = np.linalg.eigh(np.cov((Ph - c).T))[1][:, -1]
    got = _parts(Ph, c, ax, slice_len, wide)
    if got is None:
        return None
    head, handle = got
    for _ in range(2):  # the handle's own line, then the parts again along it
        hc = Ph[handle].mean(0)
        ah = np.linalg.eigh(np.cov((Ph[handle] - hc).T))[1][:, -1]
        ax = ah if ah @ ax > 0 else -ah
        got = _parts(Ph, c, ax, slice_len, wide)
        if got is None:
            return None
        head, handle = got
    if float((Ph[head] - c).mean(0) @ ax) < float((Ph[handle] - c).mean(0) @ ax):  # the axis runs from the handle to the working part
        ax = -ax
    h0 = Ph[handle].mean(0)  # a point on the handle line
    rel = Ph[head] - h0
    rel = rel - np.outer(rel @ ax, ax)
    off = rel.mean(0)
    if float(np.linalg.norm(off)) < min_offset:
        return None
    down = off / np.linalg.norm(off)
    d = (Ph[head] - h0) @ down
    tip = float(np.percentile(d, 98.0))  # the working edge: the far side of the wide part
    sh = Ph[head] @ ax
    s_lo, s_hi = float(np.percentile(sh, 2.0)), float(np.percentile(sh, 98.0))
    side = np.cross(ax, down)
    near_tip = head.copy()
    near_tip[head] = d > tip - 0.008
    edge_side = float(((Ph[near_tip] - h0) @ side).mean()) if near_tip.sum() >= 5 else 0.0
    edge = h0 - (h0 @ ax) * ax + 0.5 * (s_lo + s_hi) * ax + tip * down + edge_side * side
    spine = h0 - (h0 @ ax) * ax + 0.5 * (s_lo + s_hi) * ax
    sg = Ph[handle] @ ax
    grip = h0 - (h0 @ ax) * ax + 0.5 * (float(np.percentile(sg, 2.0)) + float(np.percentile(sg, 98.0))) * ax
    return Tool(ax, down, edge, s_hi - s_lo, float(edge @ down),
                {"row_cm": round(100 * (s_hi - s_lo), 1), "reach_cm": round(100 * float(edge @ down), 1), "handle_cm": round(100 * float(np.ptp(Ph[handle] @ ax)), 1),
                 "offset_cm": round(100 * float(np.linalg.norm(off)), 1), "edge": np.round(edge, 3).tolist()}, spine, grip)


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


def plan_sweep(arms, arm, q_now, tool: Tool, start_xy, end_xy, press=0.004, lift=0.035, step=0.008, lim=0.06, min_clear=0.012, lead=0.0, half=0.012):
    """One sweep stroke: the middle of the tool's working edge goes from start_xy to end_xy on the table (pressed `press` into it: the
    bristles bend), the edge square to the stroke. Both ways of laying the handle (to the left or the right of the stroke) are tried;
    the hand must stay `min_clear` above the table (half: the fingers' half opening around the handle, for that check).
    -> SweepPlan (joints above the start, then down, the stroke, up) or None."""
    a, b = np.asarray(start_xy, dtype=np.float64), np.asarray(end_xy, dtype=np.float64)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-3:
        return None
    d /= L
    best = None
    for sgn in (1.0, -1.0):
        heading = sgn * np.array([-d[1], d[0]])
        R = tool_rot(tool, heading)
        Rt = torch.tensor(R, dtype=torch.float32)
        off = R @ tool.edge  # the working edge's middle seen from the TCP, world axes
        z = TZ - press - off[2]

        def tcp(xy, dz=0.0):
            return np.array([xy[0] - off[0], xy[1] - off[1], z + dz])

        n = max(2, int(math.ceil(L / step)))
        pts = [tcp(a - d * lead, lift), tcp(a - d * lead, 0.5 * lift), tcp(a - d * lead)] + [tcp(a + d * (L * i / n)) for i in range(1, n + 1)] + [tcp(b, 0.5 * lift), tcp(b, lift)]
        q0, ok = arms.solve(arm, tuple(pts[0]), Rt, q_now, seeds=32, iters=60)
        if not ok:
            continue
        q, traj, good = q0, [], True
        for p in pts[1:]:
            q, okf = arms.follow(arm, torch.tensor(p, dtype=torch.float32), Rt, q, iters=30)
            if not okf or (traj and float((q - traj[-1]).abs().max()) > 0.5):
                good = False
                break
            traj.append(q)
        if not good:
            continue
        if not bool(arms.clear(arm, torch.stack(traj), table_margin=min_clear - 0.01, half=half).all()):
            continue
        move = float((q0 - torch.as_tensor(q_now, dtype=torch.float32)).abs().max())
        if best is None or move < best[0]:
            best = (move, SweepPlan(arm, q0, densify(q0, traj, lim), Rt, a, b, {"handle_side": sgn, "tcp_z": round(float(z), 3), "steps": len(traj), "move": round(move, 2)}))
    return None if best is None else best[1]


def sweep(ctx, plan: SweepPlan, grip=0.0, v=0.06):
    """Run a planned sweep stroke: to above its start (slowly: the hand may turn a lot with the tool in it), down, along, up."""
    a = plan.arm
    yield from ctx.run({a: JointMove(plan.q_above, grip, v=v, tol=0.02, cap=140, what="sweep_above")}, "sweep_above")
    yield from ctx.run({a: Path(plan.traj, grip, settle_tol=0.02, cap=6, what="sweep")}, "sweep")
