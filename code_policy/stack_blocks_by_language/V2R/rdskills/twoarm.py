"""Two arms moving as one: joint paths densified together so that both hands advance in lock-step (pushing or carrying one long
thing with two hands: if the hands are out of step the thing turns).

Merged 2026-11-10 from acct2-align_blocks's `_align_blocks_plan.py` after its held-out validation (two hands pushing a 55 cm ruler:
align_blocks s101 20/20, s104 52/52). Usage: sample the same Cartesian pose function for both arms at the same parameters, follow
each with the IK (`follow_poses`), then `lockstep` the two joint paths and run them with one motion.Path per arm.
"""

from __future__ import annotations

import math

import torch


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
