"""CPU checks of skills.work_until_done (the end of a script: check -> reset when done / repair when not, for ever) with a fake ctx:
no simulator, no camera. Also head_sees / at_home with the real robot model.
python tests/test_until_done.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(2)
from rdskills import calib, skills as S  # noqa: E402
from rdskills.cameras import head_cam  # noqa: E402
from rdskills.kin import Arms  # noqa: E402


class Ctx:
    """Only what the skill may use: the step counter, joints, the start joints, the finger commands, notes, mem, result, steps().
    Anything else (an episode length, a 'still running' flag, simulator state) does not exist here: reading it raises."""

    __slots__ = ("t", "q", "q_start", "tg", "mem", "result", "log", "world")

    def __init__(self, world):
        self.t = 0
        self.q_start = np.zeros((2, 6))
        self.q = self.q_start + 0.4  # the hands are out at work
        self.tg = np.ones(2)
        self.mem, self.result, self.log, self.world = {}, {}, [], world

    def note(self, *what):
        self.log.append((self.t,) + what)

    def steps(self, n=1):
        for _ in range(n):
            yield


class World:
    """A scene with one flag (is everything in its place) and counters of what was done to it."""

    def __init__(self, right=False):
        self.right = right
        self.checks, self.repairs, self.homes, self.touches = [], [], [], []


def drive(gen, ctx, n):
    """The shell: one control step = t += 1, then the script runs to its next yield."""
    for _ in range(n):
        ctx.t += 1
        try:
            next(gen)
        except StopIteration:
            raise AssertionError(f"the skill returned at step {ctx.t}: it must never end")


def make(world, check_steps=2, repair_steps=5, home_steps=4, fix=True, can=True):
    def check(ctx):
        world.checks.append(ctx.t)
        yield from ctx.steps(check_steps)
        return world.right, None if world.right else "the thing is off its place"

    def repair(ctx, what):
        world.repairs.append((ctx.t, what))
        if not can:
            return False
        ctx.q = ctx.q_start + 0.4  # the hands leave home to work
        world.touches.append(ctx.t)
        yield from ctx.steps(repair_steps)
        if fix:
            world.right = True
        return True

    def home(ctx):
        world.homes.append(ctx.t)
        yield from ctx.steps(home_steps)
        ctx.q = ctx.q_start.copy()
        ctx.tg = np.ones(2)

    return check, repair, home


def gaps(ts):
    return [b - a for a, b in zip(ts, ts[1:])]


# 1. done at the first check: reset once, then only looks from home that thin out; the scene is never touched; it never returns
w = World(right=True)
ctx = Ctx(w)
check, repair, home = make(w)
drive(S.work_until_done(ctx, check, repair, home=home), ctx, 3000)
assert len(w.homes) == 1 and not w.repairs and not w.touches, (w.homes, w.repairs)
g = gaps(w.checks)
assert g[0] == 2 + 4 + 6, g  # the check's own 2 steps, the reset's 4, the pause of 6
assert g[1:6] == [2 + 12, 2 + 24, 2 + 48, 2 + 96, 2 + 192] and all(x == 2 + 200 for x in g[6:]), g  # twice as long each time, capped
assert ctx.mem["until_done"]["done"] == len(w.checks) and ctx.result["until_done"]["repairs"] == 0
print("1 done first: 1 reset, 0 repairs, looks at", w.checks[:7], "... ok")

# 2. not done -> repair (gets the check's `what`) -> done -> reset; no reset before the check said done
w = World(right=False)
ctx = Ctx(w)
check, repair, home = make(w)
drive(S.work_until_done(ctx, check, repair, home=home), ctx, 400)
assert w.repairs == [(3, "the thing is off its place")], w.repairs
assert len(w.homes) == 1 and w.homes[0] > w.repairs[0][0] and w.checks[1] < w.homes[0], (w.checks, w.homes)
assert len(w.touches) == 1
print("2 repair then done: check", w.checks[:2], "repair", w.repairs[0][0], "reset", w.homes, "ok")

# 3. repair cannot do anything (returns False): no reset, the looks go on for ever but with rests that double (8, 16, .. 200)
w = World(right=False)
ctx = Ctx(w)
check, repair, home = make(w, can=False)
drive(S.work_until_done(ctx, check, repair, home=home), ctx, 3000)
assert not w.homes and not w.touches
g = gaps(w.checks)
assert g[:5] == [2 + 8, 2 + 16, 2 + 32, 2 + 64, 2 + 128] and all(x == 2 + 200 for x in g[5:]), g
assert len(w.repairs) == len(w.checks) or len(w.repairs) == len(w.checks) - 1
print("3 cannot repair: no reset, checks at", w.checks[:6], "... (", len(w.checks), "in 3000 steps ) ok")

# 4. repair tries every time but the check never says done: a doubling rest after every 3rd repair in a row; never a reset
w = World(right=False)
ctx = Ctx(w)
check, repair, home = make(w, fix=False)
drive(S.work_until_done(ctx, check, repair, home=home), ctx, 3000)
assert not w.homes
rt = [t for t, _ in w.repairs]
g = gaps(rt)
assert g[:9] == [7, 7, 7 + 8, 7, 7, 7 + 16, 7, 7, 7 + 32], g
rests = [x for x in ctx.log if x[1:3] == ("until_done", "rest")]
assert [x[3] for x in rests[:6]] == [8, 16, 32, 64, 128, 200], rests[:6]
full_rate = 3000 // 7
assert len(rt) < 0.2 * full_rate, (len(rt), full_rate)  # the same failing repair is not repeated at full rate
print("4 repair never works:", len(rt), "repairs in 3000 steps (", full_rate, "without backing off ), rests", [x[3] for x in rests[:6]], "ok")

# 5. done, hands home; later the scene changes: the look from home sees it, repair, reset again; the rests start afresh
w = World(right=True)
ctx = Ctx(w)
check, repair, home = make(w)
gen = S.work_until_done(ctx, check, repair, home=home)
drive(gen, ctx, 150)
n_before = len(w.checks)
assert len(w.homes) == 1 and not w.repairs and S.at_home(ctx)
w.right = False  # something fell over by itself
drive(gen, ctx, 400)
assert len(w.repairs) == 1 and len(w.homes) == 2 and w.homes[1] > w.repairs[0][0], (w.repairs, w.homes)
after = [t for t in w.checks if t > w.homes[1]]
assert gaps([w.homes[1]] + after)[:3] == [4 + 6, 2 + 12, 2 + 24], after
print("5 change after the reset: repair at", w.repairs[0][0], "second reset at", w.homes[1], "ok;", n_before, "looks before")

# 6. errors inside check / repair do not end the loop: noted, a rest, then on
w = World(right=False)
ctx = Ctx(w)
calls = {"check": 0, "repair": 0}


def bad_check(ctx):
    calls["check"] += 1
    if calls["check"] == 1:
        raise RuntimeError("camera job failed")
    yield
    return w.right, "off"


def bad_repair(ctx, what):
    calls["repair"] += 1
    yield
    if calls["repair"] == 1:
        raise ValueError("no IK")
    w.right = True


_, _, home = make(w)
import contextlib  # noqa: E402
import io  # noqa: E402

with contextlib.redirect_stderr(io.StringIO()) as err:
    drive(S.work_until_done(ctx, bad_check, bad_repair, home=home), ctx, 300)
assert "camera job failed" in err.getvalue() and "no IK" in err.getvalue()  # the tracebacks are printed, not swallowed
assert calls["repair"] == 2 and len(w.homes) == 1 and ctx.mem["until_done"]["rests"] == 2, (calls, w.homes, ctx.mem)
assert sum(1 for x in ctx.log if x[1:3] == ("until_done", "error in")) == 2
print("6 errors in check and repair: loop went on, reset at", w.homes, "ok")

# 7. plain functions that take no control step (a check from gripper readings alone): the loop still gives a step every round
w = World(right=False)
ctx = Ctx(w)
count = {"n": 0}


def instant_check(ctx):
    count["n"] += 1
    return False


def instant_repair(ctx, what):
    assert what is None
    return True


drive(S.work_until_done(ctx, instant_check, instant_repair, home=home), ctx, 200)
assert 0 < count["n"] <= 200, count
print("7 zero-step check and repair:", count["n"], "rounds in 200 steps, no spin ok")

# 8. the default reset is go_home(ctx, arms), and it is skipped when the hands are already home
w = World(right=True)
ctx = Ctx(w)
went = []


def fake_go_home(c, arms=(0, 1), grip=1.0, v=0.13):
    went.append((c.t, tuple(arms)))
    yield
    c.q = c.q_start.copy()


real = S.go_home
S.go_home = fake_go_home
try:
    drive(S.work_until_done(ctx, lambda c: (True, None), None, arms=(0, 1)), ctx, 300)
finally:
    S.go_home = real
assert went == [(1, (0, 1))], went
print("8 default reset = go_home, once:", went, "ok")

# 8b. an unsure check (done None): no repair, no reset, doubling rests; a sure 'done' later resets once
w = World(right=False)
ctx = Ctx(w)
answers = [None, None, None, True]


def unsure_check(ctx):
    w.checks.append(ctx.t)
    yield
    a = answers.pop(0) if answers else True
    return a, None if a else "hidden behind the hand"


_, repair_u, home_u = make(w)
drive(S.work_until_done(ctx, unsure_check, repair_u, home=home_u), ctx, 200)
assert not w.repairs and len(w.homes) == 1, (w.repairs, w.homes)
assert gaps(w.checks)[:3] == [1 + 8, 1 + 16, 1 + 32], gaps(w.checks)
assert [x[3] for x in ctx.log if x[1:3] == ("until_done", "rest")][:3] == [8, 16, 32]
assert sum(1 for x in ctx.log if x[1:3] == ("until_done", "check") and x[4] == "unsure") == 3 and ctx.mem["until_done"]["unsure"] == 0
w2 = World(right=False)
ctx2 = Ctx(w2)
_, repair_u2, home_u2 = make(w2)
drive(S.work_until_done(ctx2, lambda c: (None, "never sure"), repair_u2, home=home_u2), ctx2, 2000)
assert not w2.repairs and not w2.homes and ctx2.mem["until_done"]["unsure"] >= 10
print("8b unsure: no repair, no reset, rests 8/16/32, reset once when sure; forever unsure ->", ctx2.mem["until_done"]["unsure"], "looks, nothing touched ok")

# 9. the old finish() is unchanged in behaviour (other scripts still use it): home, wait, one repair, home, hold
src = open(S.__file__).read()
assert "work_until_done" in S.finish.__doc__ and "for k in range(rounds + 1):" in src

# 10. head_sees with the real robot model: a table place under a hand is hidden, one far from both arms is seen
arms, cam = Arms(), head_cam()


class RealCtx:
    pass


rc = RealCtx()
rc.head, rc.arms = cam, arms
rc.q = torch.zeros(2, 6)
p, _ = arms.fk(0, rc.q[0])
u, v, d = cam.project(p.numpy().astype(np.float64))
under = np.asarray(cam.to_plane(u, v, calib.TABLE_Z + 0.02), dtype=np.float64).reshape(-1)[:3]  # the table place behind the left hand
box = lambda c: np.array([[c[0] + dx, c[1] + dy, calib.TABLE_Z + z] for dx in (-0.015, 0.015) for dy in (-0.015, 0.015) for z in (0.0, 0.03)])  # noqa: E731
ok_hidden, share_hidden = S.head_sees(rc, box(under))
far = None
for y in (-0.15, -0.10, -0.20, -0.05):
    ok_far, share_far = S.head_sees(rc, box((0.0, y)))
    if ok_far:
        far = y
        break
assert not ok_hidden and share_hidden < 0.5, (under, share_hidden)
assert far is not None, "no place on the midline is seen with the arms at the zero pose"
rc.q_start, rc.tg = rc.q.clone(), torch.ones(2)
assert S.at_home(rc)
rc.tg = torch.tensor([1.0, 0.3])
assert not S.at_home(rc)
print("10 head_sees: under the left hand", np.round(under, 3).tolist(), "share", round(share_hidden, 2), "hidden; midline y", far, "seen ok")
print("test_until_done: all ok")
