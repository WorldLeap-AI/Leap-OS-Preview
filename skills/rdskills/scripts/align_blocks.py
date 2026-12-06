"""'Use the <tool> to push the <N> <blocks> into a straight, aligned row, then reset the robot arm.' (task align_blocks)

The tool is a long straight-edged thing lying on the table between the robot and the blocks. Both hands push its back face with their
open fingertips (no grasp) so that its front face sweeps the blocks: pushed by a straight edge each block turns until a face lies flush
on it, so afterwards the blocks' centres are on one line and their faces aligned (_align_blocks_plan). Before the sweep the tool is
turned a little to the heading that keeps every block far from corner-on, and two blocks that would end up one behind the other are
first pushed apart sideways with one hand's fingertips. Then both arms go back to where they started (the instruction's reset).
After that the head camera checks the row; if a block is not flush or the row is not straight, the sweep is repeated from where things
are now (push further).

Inputs: the head RGB image (arms at the start pose and again after the reset), joints, the instruction, the robot model and camera /
table calibration, SAM 3. The tool and the blocks are measured from the image (_align_blocks_see): no sizes, shapes or places known in
advance.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .. import calib
from .. import push as PU
from .. import seg as SEG
from ..cameras import robot_mask
from ..ground import script
from ..motion import JointMove, Path
from ._align_blocks_plan import Sweep, corner_margin, half_extent, plan_unstack
from ._align_blocks_see import block_prompts, find_blocks, find_edge, frame_of, tool_prompts, wrap_quarter

NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
MAX_REPAIRS = int(os.environ.get("RDSK_AB_REPAIRS", "2"))
UNSTACK = bool(int(os.environ.get("RDSK_AB_UNSTACK", "1")))
# the row is good enough to stop when every block is flush on the tool and the centres are on a line (tighter than needed: a near miss
# is pushed again rather than left)
FLUSH_DEG, FLUSH_GAP, LINE_TOL, AXIS_DEG = 2.5, 0.007, 0.0035, 3.0
# development: override the first sweep's planner constants, e.g. RDSK_AB_FIRST="MARGIN=-0.04,PUSH_MIN=0" to make the first push short on
# purpose and exercise the check and repair (unset in every evaluation that counts)
FIRST = {k: float(v) for k, v in (kv.split("=") for kv in os.environ.get("RDSK_AB_FIRST", "").split(",") if "=" in kv)}


def _rnd(x, k=4):
    if isinstance(x, dict):
        return {a: _rnd(b, k) for a, b in x.items() if not isinstance(b, (torch.Tensor, list)) or a in ("need", "touch", "psi0", "psi1")}
    if isinstance(x, (list, tuple)):
        return [_rnd(v, k) for v in x]
    if isinstance(x, np.ndarray):
        return np.round(x, k).tolist()
    if isinstance(x, float):
        return round(x, k)
    return x


def _look_job(cam, rgb, rmask, tool_p, block_p, n_want, h_fixed=None):
    """SAM 3 on the head image: the tool (long, thin, straight) and the blocks (upright boxes). -> (Edge | None, [Block], info)."""
    seg = SEG.segmenter()
    res = seg.many(rgb, list(tool_p) + list(block_p), 0.1, 30)
    tc = [(float(s), m & ~rmask, p) for p in tool_p for s, m in zip(*res[p])]
    edge, emask = find_edge(cam, tc, rmask)
    bc = sorted([(float(s), m & ~rmask, p) for p in block_p for s, m in zip(*res[p])], key=lambda c: -c[0])
    unknown = rmask | (emask if emask is not None else np.zeros_like(rmask))
    blocks = find_blocks(cam, rgb, bc, n_want, emask, unknown=unknown, h_fixed=h_fixed)
    info = {"edge": None if edge is None else {"prompt": edge.prompt, "score": round(edge.score, 2), "yaw_deg": round(math.degrees(edge.yaw), 2),
                                               "back": round(edge.back, 4), "width": round(edge.width, 4), "len": round(edge.length, 3), **edge.info},
            "blocks": [{"c": np.round(b.c, 4).tolist(), "yaw_deg": round(math.degrees(b.yaw), 1), "side": round(b.side, 4), "h": round(b.h, 4),
                        "fit": round(b.fit, 2), "score": round(b.score, 2)} for b in blocks]}
    return edge, blocks, info


def look(ctx, tool_p, block_p, n_want, h_fixed=None):
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    edge, blocks, info = yield from ctx.call(_look_job, ctx.head, rgb, rm, tool_p, block_p, n_want, h_fixed)
    ctx.note("look", info)
    if ctx.shell.hook:  # development: lets the eval harness log the true poses beside these estimates; never changes behaviour
        ctx.shell.hook("see", ctx, {"rgb": rgb, "found": [], "prompts": list(tool_p) + list(block_p)})
        for b in blocks:
            ctx.shell.hook("pose", ctx, {"c": b.c, "theta": b.yaw})
    return edge, blocks


def row_check(edge, blocks):
    """Whether the blocks lie flush on the tool's front edge in a straight, aligned row (from a look after the sweep). -> (ok, info)."""
    if edge is None or len(blocks) < 2:
        return False, {"why": "not seen"}
    u, n = edge.u, edge.n
    per = []
    for b in blocks:
        rel = math.degrees(wrap_quarter(b.yaw - edge.yaw))
        gap = float((b.c - edge.centre) @ n) - edge.width - half_extent(b.side, b.yaw - edge.yaw)
        per.append((rel, gap))
    C = np.array([b.c for b in blocks])
    m = C.mean(0)
    _, _, Vt = np.linalg.svd(C - m)
    d = Vt[0]
    dev = np.abs((C - m) @ np.array([-d[1], d[0]]))
    line_yaw = math.atan2(d[1], d[0])
    axis = [abs(math.degrees(wrap_quarter(b.yaw - line_yaw))) for b in blocks]
    ok = all(abs(r) < FLUSH_DEG and g < FLUSH_GAP for r, g in per) and float(dev.max()) < LINE_TOL and max(axis) < AXIS_DEG
    return ok, {"rel_deg": [round(r, 1) for r, _ in per], "gap_mm": [round(1000 * g, 1) for _, g in per], "line_mm": round(1000 * float(dev.max()), 1),
                "axis_deg": [round(a, 1) for a in axis]}


def run_unstack(ctx, us, grip_other):
    """One hand pushes one block sideways with its fingertips (library push stroke: hand straight down, fork across the push)."""
    arm = 0 if us["direction"] @ np.array([1.0, 0.0]) > 0 else 1  # the hand on the side the block is pushed away from
    stroke = None
    for a in (arm, 1 - arm):
        stroke = yield from ctx.call(PU.plan_stroke, ctx.arms, ctx.q.clone(), "translate", us["contact"], us["direction"], us["amount"], 0.02, None, (a,),
                                     pool="cpu")
        if stroke is not None:
            break
    if stroke is None:
        ctx.note("unstack: no stroke")
        return False
    ctx.note("unstack", {"arm": stroke.arm, "block": us["i"], "amount": round(us["amount"], 4), "steps": stroke.info.get("steps")})
    yield from ctx.run({stroke.arm: JointMove(stroke.q_above, stroke.grip, v=0.15, tol=0.02, cap=50, what="unstack_above")}, "unstack_above")
    yield from ctx.run({stroke.arm: Path(stroke.traj, stroke.grip, settle_tol=0.02, cap=4, what="unstack")}, "unstack")
    return True


def run_sweep(ctx, P, grip):
    """Both arms: approach (joint move above the push start), then every planned phase in lock step."""
    yield from ctx.run({a: JointMove(P["q_pre"][a], grip, v=0.13, tol=0.02, cap=60, what="approach") for a in (0, 1)}, "approach")
    for name, t0, t1 in P["phases"]:
        yield from ctx.run({0: Path(t0, grip, settle_tol=0.02, cap=6, what=name), 1: Path(t1, grip, settle_tol=0.02, cap=6, what=name)}, name)


def go_home(ctx, grip):
    yield from ctx.run({a: JointMove(ctx.q_start[a], grip, v=0.13, tol=0.015, cap=70, what="home") for a in (0, 1)}, "home")


@script(r"use the (?P<tool>.+?) to push the (?:(?P<count>one|two|three|four|five|six|\d+) )?(?P<obj>.+?) into an? (?:straight,? )?(?:aligned )?(?:row|line)")
def sweep_into_row(ctx, tool, count, obj):
    n_want = int(count) if count and count.isdigit() else NUM.get((count or "").lower(), 3)
    tool_p, block_p = tool_prompts(tool), block_prompts(obj)
    sweep, first = Sweep(), Sweep(**FIRST)
    grip = calib.open_cmd(0.5 * sweep.GAP)
    # first look: the arms are at their start pose (the head camera sees the table between them)
    yield from ctx.steps(1)
    edge, blocks = yield from look(ctx, tool_p, block_p, n_want)
    if edge is None or not blocks:
        ctx.result["fail"] = "tool not found" if edge is None else "no blocks"
        yield from ctx.steps(10 ** 6)
    heights = [b.h for b in blocks]
    P = yield from ctx.call(first.build, ctx.arms, ctx.q.clone(), edge, blocks, pool="cpu")
    ctx.note("plan", _rnd({k: v for k, v in P.items() if k not in ("phases", "q_pre", "b0", "b1", "b2")}),
             {k: _rnd(P[k]) for k in ("b0", "b1", "b2") if k in P})
    if UNSTACK and P.get("ok", False):
        side = float(np.median([b.side for b in blocks]))
        us = plan_unstack(edge, blocks, P["yaw1"], 1.09 * side, 1.66 * side, 1.2 * side)
        if us is not None and not us.get("none"):
            done = yield from run_unstack(ctx, us, grip)
            if done:  # the pushed block now sits square to the fingertips at its new place
                b = blocks[us["i"]]
                b.c = np.asarray(us["new_c"], dtype=np.float64)
                b.yaw = P["yaw1"]
                P = yield from ctx.call(first.build, ctx.arms, ctx.q.clone(), edge, blocks, pool="cpu")
                ctx.note("plan after unstack", _rnd({k: v for k, v in P.items() if k not in ("phases", "q_pre", "b0", "b1", "b2")}))
        elif us is not None:
            ctx.note("unstack: no free place", us)
    if not P.get("ok", False) and "phases" not in P:
        ctx.result["fail"] = P.get("fail", "no plan")
        yield from go_home(ctx, grip)
        yield from ctx.steps(10 ** 6)
    yield from run_sweep(ctx, P, grip)
    yield from go_home(ctx, grip)
    ctx.result["sweeps"] = 1
    # check the row from the head camera; push again from where things are if it is not right
    h_meas = float(np.median(heights))
    for rep in range(MAX_REPAIRS):
        yield from ctx.steps(2)
        edge2, blocks2 = yield from look(ctx, tool_p, block_p, n_want, h_fixed=h_meas)
        if edge2 is not None:  # the blocks now lean on the tool's front face: its width from the first look
            edge2.width = edge.width
        ok, info = row_check(edge2, blocks2)
        ctx.note("check", rep, ok, info)
        if ok or edge2 is None or not blocks2:
            ctx.result["checked_ok"] = ok
            break
        P2 = yield from ctx.call(sweep.build, ctx.arms, ctx.q.clone(), edge2, blocks2, False, 0.012, pool="cpu")
        ctx.note("repair plan", rep, _rnd({k: v for k, v in P2.items() if k not in ("phases", "q_pre", "b0", "b1", "b2")}))
        if "phases" not in P2:
            break
        yield from run_sweep(ctx, P2, grip)
        yield from go_home(ctx, grip)
        ctx.result["sweeps"] = ctx.result.get("sweeps", 1) + 1
    yield from ctx.steps(10 ** 6)
