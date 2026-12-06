"""CPU check of Agent.parallel and Agent.call without a simulator: two sub-scripts, one waiting for a slow job.
  CUDA_VISIBLE_DEVICES= PYTHONPATH=/root/robodojo/skills python tests/test_parallel.py"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rdskills.policy import Agent, Pool, _Wait  # noqa: E402


class Shell:
    arms = rig = head = None

    def __init__(self):
        self.gpu, self.cpu = Pool(1, "g"), Pool(2, "c")


ag = Agent(Shell(), 0)
log = []


def slow(x):
    time.sleep(0.3)
    return x * 2


def left(ctx):
    for k in range(3):
        log.append(("L", ctx.t, k))
        yield
    r = yield from ctx.call(slow, 21, pool="cpu")
    log.append(("L", ctx.t, "job", r))
    yield
    return "left done"


def right(ctx):
    r = yield from ctx.call(slow, 5, pool="gpu")
    log.append(("R", ctx.t, "job", r))
    for k in range(4):
        log.append(("R", ctx.t, k))
        yield
    return "right done"


def top(ctx):
    out = yield from ctx.parallel(left(ctx), right(ctx))
    log.append(("done", ctx.t, out))


ag.gen = top(ag)
steps = 0
while not ag.finished and steps < 50:  # what Policy.get_action_batch does for one agent
    ag.t += 1
    steps += 1
    ag.tick()
    t_end = time.time() + 5
    while ag.waiting is not None and time.time() < t_end:
        if ag.waiting.done.is_set():
            ag.tick()
        else:
            time.sleep(0.005)
for r in log:
    print(r)
acted = {}
for r in log:
    if isinstance(r[2], int):
        acted.setdefault((r[0], r[1]), 0)
        acted[(r[0], r[1])] += 1
assert all(v == 1 for v in acted.values()), "a sub-script acted twice in one control step"
assert log[-1][0] == "done" and log[-1][2] == ["left done", "right done"], log[-1]
print("OK", steps, "control steps")
