"""Two arms moving as one: joint paths densified together so that both hands advance in lock-step (pushing or carrying one long
thing with two hands: if the hands are out of step the thing turns).

Merged 2026-11-10 from acct2-align_blocks's `_align_blocks_plan.py` after its held-out validation (two hands pushing a 55 cm ruler:
align_blocks s101 20/20, s104 52/52). Usage: sample the same Cartesian pose function for both arms at the same parameters, follow
each with the IK (`follow_poses`), then `lockstep` the two joint paths and run them with one motion.Path per arm.
"""

from __future__ import annotations

import math

import torch

from .motion import Grip


def follow_poses(arms, arm, q0, poses, iters=30):
    """IK along [(position, rotation)] from q0 -> ([q], ok); ok is False if a pose was missed or a joint jumped by 0.35 rad or more."""
    q, out, ok = torch.as_tensor(q0, dtype=torch.float32), [], True
    for p, R in poses:
        qn, good = arms.follow(arm, torch.as_tensor(p, dtype=torch.float32), R, q, iters=iters)
        ok &= good and float((qn - q).abs().max()) < 0.35
        out.append(qn)
        q = qn
    return out, ok


def lockstep(q0s, trajs, jmax):
    """Two arms' joint paths (same number of samples) densified together: each segment gets as many steps as the arm that needs most."""
    out = ([], [])
    prev = [torch.as_tensor(q0s[0], dtype=torch.float32), torch.as_tensor(q0s[1], dtype=torch.float32)]
    for qa, qb in zip(*trajs):
        n = max(1, int(math.ceil(max(float((qa - prev[0]).abs().max()), float((qb - prev[1]).abs().max())) / jmax)))
        for k in range(1, n + 1):
            out[0].append(prev[0] + (qa - prev[0]) * (k / n))
            out[1].append(prev[1] + (qb - prev[1]) * (k / n))
        prev = [qa, qb]
    return out


def stops(length, v, v_end=None, end_len=0.0):
    """Distances along a path of `length` at speed v per step (v_end over the last end_len) -> [s1, ..., length]."""
    s, out = 0.0, []
    v_end = v_end or v
    while s < length - 1e-9:
        s += v_end if length - s <= end_len else v
        out.append(min(s, length))
    return out or [length]


# ---------------------------------------------------------------------- both hands closing on one thing
# Merged 2026-11-10 from acct2-build_tower's script, unchanged, after its held-out validation (20/20: two hands lift a board by its ends).
# e = the gripper reading expected with the thing between the pads (calib.reading_for(width)).


def _r(v, n=3):
    return [round(float(x), n) for x in v]


# ---------------------------------------------------------------------- both hands on one board


def _close_both(ctx, e):
    """Both hands close in the same steps (one hand closing first pushes the board towards the other). Both readings must agree and
    match the measured width, else open and close again (twice at most). -> 'held' or 'missed'."""
    for k in range(3):
        yield from ctx.run({a: Grip(None, 0.0, min_t=6, cap=20, ramp=0.12, what="board_close") for a in (0, 1)}, "board_close")
        yield from ctx.steps(2)
        r = [float(ctx.grip[0]), float(ctx.grip[1])]
        if min(r) < 0.6 * e:  # nothing, or pinched across the board's thickness
            ctx.note("board_missed", _r(r))
            return "missed"
        if abs(r[0] - r[1]) <= 0.03 and max(r) <= e + 0.06:
            ctx.note("board_held", _r(r), "expect", round(e, 3))
            return "held"
        ctx.note("board_regrip", _r(r), "expect", round(e, 3))
        if k < 2:
            yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="board_reopen") for a in (0, 1)}, "board_reopen")
    return "held"


close_both = _close_both
