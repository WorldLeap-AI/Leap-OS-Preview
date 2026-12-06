"""Two arms working along a row at once without crossing: each arm owns the part of the table on its side of a moving frontier.

The left arm works left of its frontier, the right arm right of its own; an arm may take the stretch [lo, hi] (x) only if the two
frontiers then stay 2 x ZONE_MARGIN apart. An arm that cannot take what it needs first backs out to its observation pose (where it
blocks nothing) and then waits: an arm never waits while it holds a zone, so the two cannot block each other.

  acquire(ctx, arm, lo, hi)           take the arm's zone for work between lo and hi (keeping the hand's present place inside it). -> bool
  Job(jid, arm, lo, hi, deps, make)   one piece of work: its arm, its x stretch, the jobs that must be done first, and make() -> a
                                      generator that returns True when it worked
  arm_jobs(ctx, arm, jobs, done, failed)   one arm's jobs: the first whose dependencies are done and whose zone it can take now (out of
                                      plan order if need be); a job whose dependency failed fails; ends backed out
  run_jobs(ctx, jobs, parallel)       both arms at once under ctx.parallel when both have jobs. -> (number done, done ids, failed ids)
jobs.py (from cover_blocks) orders work whose effects must happen one after the other; this module keeps two arms apart in space.

Merged 2026-11-11 from acct2-sort_nesting_dolls_by_size's `_sort_nesting_dolls_by_size_row.py` (these definitions only, unchanged), after
its validation in simulation: official V1R 86.7 (standard) / 69.3 (random); held-out 10/10, 5/5 and 7/10 with this scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

from . import skills as S


PARALLEL = bool(int(os.environ.get("RDSK_ROW_PARALLEL", "1")))
IDLE_FRONT = 0.50  # an arm at its observation pose: hand high (35 cm over the table) and out at its side
ZONE_MARGIN = 0.08


def _zone(ctx):
    return ctx.mem.setdefault("row_zone", {0: -IDLE_FRONT, 1: IDLE_FRONT})


def _claim(ctx, arm, lo, hi):
    """The left arm works left of its frontier, the right arm right of its own; the arm may work between lo and hi (x) if the two
    frontiers stay 2 ZONE_MARGIN apart. Check and take in one call (no other sub-script runs in between)."""
    z = _zone(ctx)
    if arm == 0:
        f = hi + ZONE_MARGIN
        if f < z[1] - ZONE_MARGIN:
            z[0] = f
            return True
        return False
    f = lo - ZONE_MARGIN
    if f > z[0] + ZONE_MARGIN:
        z[1] = f
        return True
    return False


def _free(ctx, arm):
    _zone(ctx)[arm] = -IDLE_FRONT if arm == 0 else IDLE_FRONT


def _idle(ctx, arm):
    return float((ctx.q[arm] - ctx.shell.q_wide[arm]).abs().max()) < 0.06


def _back_out(ctx, arm):
    if not _idle(ctx, arm):
        yield from S.retreat(ctx, arm, v=0.16)
    _free(ctx, arm)


def acquire(ctx, arm, lo, hi, max_wait=700):
    """Take `arm`'s zone for work between lo and hi (x), keeping the hand's present place inside it. If that is not possible the arm
    first backs out to its observation pose (where it blocks nothing) and then waits: an arm never waits while it holds a zone, so the
    two cannot block each other. -> whether it got the zone."""
    if not _idle(ctx, arm):
        hx = float(S.tcp_xy(ctx, arm)[0])
        if _claim(ctx, arm, min(lo, hx), max(hi, hx)):
            return True
        yield from _back_out(ctx, arm)
    elif _claim(ctx, arm, lo, hi):
        return True
    return (yield from S.wait_until(ctx, lambda: _claim(ctx, arm, lo, hi), max_steps=max_wait))


@dataclass
class Job:
    jid: object
    arm: int
    lo: float
    hi: float
    deps: tuple
    make: object  # () -> generator returning True when it worked


def arm_jobs(ctx, arm, jobs, done, failed):
    """One arm's jobs: the first job (in plan order) whose dependencies are done and whose zone the arm can take now; if none can
    start, back out (the arm then blocks nothing) and wait until one can. A job whose dependency failed fails. Ends backed out."""
    pending, n = list(jobs), 0

    def ready():
        return [j for j in pending if all(d in done for d in j.deps)]

    def dead():
        return [j for j in pending if any(d in failed for d in j.deps)]

    while pending:
        for j in dead():
            failed.add(j.jid)
            pending.remove(j)
        if not pending:
            break
        hx = None if _idle(ctx, arm) else float(S.tcp_xy(ctx, arm)[0])
        job = None
        for j in ready():
            lo, hi = (j.lo, j.hi) if hx is None else (min(j.lo, hx), max(j.hi, hx))
            if _claim(ctx, arm, lo, hi):
                job = j
                break
        if job is None:
            yield from _back_out(ctx, arm)
            got = yield from S.wait_until(ctx, lambda: bool(dead()) or any(_claim(ctx, arm, j.lo, j.hi) for j in ready()), max_steps=800)
            if not got:
                ctx.note("arm", arm, "gave up waiting", [j.jid for j in pending])
                for j in pending:
                    failed.add(j.jid)
                break
            continue
        ok = yield from job.make()
        (done if ok else failed).add(job.jid)
        n += bool(ok)
        pending.remove(job)
    yield from _back_out(ctx, arm)
    return n


def run_jobs(ctx, jobs, parallel=PARALLEL):
    """Run the jobs: with both arms at once when both have some, else one after the other (the idle arm backed out)."""
    done, failed = set(), set()
    arms = sorted({j.arm for j in jobs})
    for a in (0, 1):
        _free(ctx, a)
    if parallel and len(arms) == 2:
        res = yield from ctx.parallel(arm_jobs(ctx, 0, [j for j in jobs if j.arm == 0], done, failed),
                                      arm_jobs(ctx, 1, [j for j in jobs if j.arm == 1], done, failed))
        return sum(res), done, failed
    n, last = 0, None
    for j in jobs:
        if last is not None and j.arm != last:
            yield from _back_out(ctx, last)
        last = j.arm
        if any(d in failed or d not in done for d in j.deps):
            failed.add(j.jid)
            continue
        ok = yield from j.make()
        (done if ok else failed).add(j.jid)
        n += bool(ok)
    if last is not None:
        yield from _back_out(ctx, last)
    return n, done, failed
