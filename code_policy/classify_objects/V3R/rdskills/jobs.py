"""Two arms working through a list of jobs whose effects must happen in a told order.

"Cover the blocks from left to right, then uncover them red, green, blue", "place them into the basket in the same order", "stack
blue, green, red": each job changes the scene once (a thing is put down, lifted, let go), the changes must come one after the other,
but everything before a job's change (measuring, grasping, carrying to above the place) can overlap with the other arm's work.
RoboDojo's stage scoring advances one stage per step, so two changes in the same step get stuck for good: a gate keeps `margin`
steps between them.

Merged 2026-11-10 from acct2-cover_blocks's `_cover_blocks.py` after its held-out validation (cover_blocks 70/70 on s100-s102,
328-390 of 800 steps, 420 grasps, no wait for the other hand ever timed out). `gate`, `clear_of_other`, `reach_arms`, `seg_dist` and
`carry_bottom` are the validated code unchanged; `new_state`, `choose_arms` and `run_workers` are its `new_state` / `choose_arms` /
`worker` with the cover-specific parts taken out (see their docstrings). A script writes its own job generators:

    st = jobs.new_state(len(todo))
    def job(ctx, arm, k):            # one job: everything up to its state change, the gate, the change, the rest
        ...grasp, carry to above the place...
        ok = yield from jobs.gate(ctx, st, k)
        if not ok: return False
        ...lower, let go...
        jobs.commit(ctx, st, k)
        return True
    per_arm, _ = jobs.choose_arms(todo, dur={"place": (80, 7, 18)})
    yield from jobs.run_workers(ctx, per_arm, job, st)
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import calib
from . import skills as S
from .kin import hand_rot

TZ = calib.TABLE_Z
MARGIN = 3  # control steps between two state changes that must happen one after the other


def new_state(n_jobs, **more):
    """Shared state of one ordered run: commit[k] = the control step at which job k made its state change (None: not yet); abort = the
    run was given up. A script adds its own entries (what is where, what is free) with keyword arguments."""
    return {"commit": [None] * n_jobs, "abort": False, "done": 0, **more}


def commit(ctx, st, k):
    """Job k has just made its state change."""
    st["commit"][k] = ctx.t


def gate(ctx, st, k, margin=MARGIN):
    """Wait until every job before k has made its state change, the last one at least `margin` steps ago. -> False if the run was given up."""
    while True:
        if st["abort"]:
            return False
        if all(c is not None for c in st["commit"][:k]) and (k == 0 or ctx.t >= st["commit"][k - 1] + margin):
            return True
        yield


def clear_of_other(ctx, arm, xy, dist=0.13, max_steps=60):
    """Hold still (up to max_steps) while the other hand is within `dist` of the table point xy."""
    for _ in range(max_steps):
        if S.other_far(ctx, arm, xy, dist):
            return True
        yield
    ctx.note("other hand still near", np.round(xy, 3).tolist())
    return False


def choose_arms(jobs, margin=MARGIN, dur=None, default=(70, 7, 25)):
    """An arm for every job (from job.arms: those that reach both of its ends) with the shortest simulated episode. Each arm does its
    jobs one after the other in the given order; a job's state change waits for the previous job's change + margin.
    dur: {job.kind: (steps before the change, during it, after it)} (from held-out logs; only used to compare assignments).
    A job may have `after` = the index of an earlier job that must be completely finished first (the arm free again, + 8 steps if it
    was the other arm): e.g. taking a cover off again needs the hand that put it on to have let go.
    Ties: the arm on the job's side of the table (job.src, job.dst: xy of where its thing comes from and goes to).
    -> (per-arm job index lists, simulated steps)."""
    dur = dur or {}
    best = None
    for combo in itertools.product(*[j.arms for j in jobs]):
        free, last, end, by = [0.0, 0.0], -math.inf, {}, {}
        for k, (j, a) in enumerate(zip(jobs, combo)):
            pre, com, post = dur.get(getattr(j, "kind", None), default)
            start = free[a]
            dep = getattr(j, "after", None)
            if dep is not None and dep in end:
                start = max(start, end[dep] + (0 if by[dep] == a else 8))
            c0 = max(start + pre, last + margin)
            last = c0 + com
            free[a] = last + post
            end[k], by[k] = free[a], a
        side = sum(int((a == 0) != (0.5 * (j.src[0] + j.dst[0]) < 0)) for j, a in zip(jobs, combo))
        key = (max(free), side)
        if best is None or key < best[0]:
            best = (key, combo)
    combo = best[1]
    return tuple(tuple(k for k, a in enumerate(combo) if a == arm) for arm in (0, 1)), best[0][0]


def reach_arms(arms, q_now, ends, heights):
    """Which arms reach both ends of each job with the hand straight down, closing axis along y, at its grasp and carry heights.
    ends [(src_xy, dst_xy)], heights [(TCP z, ...)] per job -> [tuple of arms]."""
    out = []
    for (src, dst), zs in zip(ends, heights):
        ok = []
        for a in (0, 1):
            good = True
            for xy in (src, dst):
                for z in zs:
                    _, s = arms.solve(a, (float(xy[0]), float(xy[1]), z), hand_rot(math.pi / 2), q_now[a], seeds=16, iters=50)
                    good &= bool(s)
            if good:
                ok.append(a)
        out.append(tuple(ok))
    return out


def seg_dist(a, b, p):
    a, b, p = (np.asarray(v, dtype=np.float64)[:2] for v in (a, b, p))
    d = b - a
    t = 0.0 if float(d @ d) < 1e-12 else min(1.0, max(0.0, float((p - a) @ d) / float(d @ d)))
    return float(np.linalg.norm(a + t * d - p))


def carry_bottom(things, a, b, r_held, clear=0.025, floor=0.04):
    """Bottom height (absolute z) at which a held thing of footprint radius r_held can be carried straight from a to b over the table:
    above the tallest of `things` [(xy, radius, height)] whose footprint comes near the path, + `clear`; at least `floor` up."""
    need = 0.0
    for xy, r, h in things:
        if seg_dist(a, b, xy) < r_held + r + 0.01:
            need = max(need, h)
    return TZ + max(floor, need + clear)


def run_workers(ctx, per_arm, job, st, home=True):
    """Both arms work through their shares (per_arm = (left's job indices, right's), in order) side by side. job(ctx, arm, k) is the
    script's generator for one job (-> True when done). On a failure the whole run is given up (later state changes could only come
    out of order): st["abort"]. Each arm goes back to where it started when its share is done (home=False: stays)."""

    def worker(arm):
        for k in per_arm[arm]:
            if st["abort"]:
                break
            ok = yield from job(ctx, arm, k)
            if not ok:
                st["abort"] = True
                ctx.note("job failed", k, "arm", arm)
                break
            st["done"] += 1
        if home:
            yield from S.go_home(ctx, arms=(arm,))

    yield from ctx.parallel(worker(0), worker(1))
    return not st["abort"]
