"""p_infra: rdskills.two_hands. CPU only (no simulator: a real policy Agent, the arm follows its references exactly).
    python -m pytest -q tests/test_two_hands.py      (from a library copy)
Checks (v1.1 adds the last four): path_gap sees two hands that meet in the middle at the same time and not one that stays away; with go() the later hand waits
until the other's announced path has left and the bodies keep MARGIN all the way (without go() the same two motions come closer than
MARGIN); take() lets one hand at a time into a named region; wait_room() holds a hand whose goal is near the other hand until that one
leaves; NativeMotion's cruise factor shortens the announced path; nothing in the library imports the module; hand(): an existing
sub-script written with plain ctx.run keeps MARGIN when wrapped (and does not when not), a run for the other arm is announced, ctx
attribute writes and ctx.call reach the agent; two holding hands that block each other: exactly one go() gives up with "no room"
and the other then goes; both() frees only the regions taken inside it; a motion's k_load shortens its announced path."""

import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rdskills import calib, flat  # noqa: E402
from rdskills import policy as P  # noqa: E402
from rdskills import s1_native as N  # noqa: E402
from rdskills import two_hands as TH  # noqa: E402
from rdskills.kin import Arms  # noqa: E402
from rdskills.motion import Hold, JointMove, Line  # noqa: E402

TZ = calib.TABLE_Z


class Shell:
    pass


@pytest.fixture(scope="module")
def world():
    arms = Arms()
    R = arms.rot_down(0.0)

    def q(arm, x, y, z):
        sol, ok = arms.solve(arm, (x, y, z), R, torch.zeros(6), seeds=48, iters=80)
        assert ok, (arm, x, y, z)
        return sol

    W = {"arms": arms,
         "s0": q(0, -0.25, -0.20, TZ + 0.15), "m0": q(0, -0.01, -0.20, TZ + 0.12),
         "s1": q(1, 0.25, -0.20, TZ + 0.15), "m1": q(1, 0.03, -0.19, TZ + 0.12),
         "l0": q(0, -0.15, -0.20, TZ + 0.15), "r1": q(1, 0.15, -0.20, TZ + 0.15),
         "x0": q(0, 0.05, -0.20, TZ + 0.12), "x1": q(1, -0.05, -0.20, TZ + 0.12)}
    x, y, z = calib.WIDE_TCP
    _, Rh = arms.fk(0, torch.zeros(6))
    W["wide"] = torch.stack([arms.solve(a, (-x if a == 0 else x, y, z), Rh, torch.zeros(6), seeds=48, iters=80)[0] for a in (0, 1)])
    return W


def _agent(W):
    sh = Shell()
    sh.arms, sh.rig, sh.head, sh.q_wide = W["arms"], None, None, W["wide"]
    sh.gpu, sh.cpu = P.Pool(1, "gpu"), P.Pool(1, "cpu")
    ag = P.Agent(sh, 0)
    ag.q = torch.stack([W["s0"], W["s1"]]).float()
    ag.grip = torch.ones(2)
    ag.tq, ag.tg = ag.q.clone(), torch.ones(2)
    return ag


def _drive(ag, gen, n=600):
    """Step the agent like Policy.get_action_batch, the arms following exactly; -> smallest arms_gap seen."""
    ag.gen = gen
    gaps = []
    for _ in range(n):
        ag.t += 1
        ag.tick()
        ag.q = ag.tq.clone()
        gaps.append(flat.arms_gap(ag.arms, ag.q[0], ag.q[1]))
        if ag.finished:
            break
    assert ag.finished
    return min(gaps)


def test_path_gap_sees_a_meeting(world):
    arms = world["arms"]
    p0 = TH.planned_path(JointMove(world["m0"], 1.0), world["s0"])
    p1 = TH.planned_path(JointMove(world["m1"], 1.0), world["s1"])
    assert TH.path_gap(arms, 1, p1, p0) < TH.MARGIN  # both reach the middle at the same time
    assert TH.path_gap(arms, 1, p1, [world["s0"]]) >= TH.MARGIN  # the left hand stays where it is


def test_go_waits_and_keeps_margin(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    W = world

    def run(use_go):
        ag = _agent(W)
        pr = TH.Pair()

        def left(ctx):
            for m in (JointMove(W["m0"], 1.0), Hold(None, 1.0, n=15), JointMove(W["s0"], 1.0)):
                if use_go:
                    yield from TH.go(ctx, pr, 0, m, "left")
                else:
                    yield from ctx.run({0: m}, "left")

        def right(ctx):
            yield from ctx.steps(2)
            for m in (JointMove(W["m1"], 1.0), JointMove(W["s1"], 1.0)):
                if use_go:
                    yield from TH.go(ctx, pr, 1, m, "right")
                else:
                    yield from ctx.run({1: m}, "right")

        def script(ctx):
            yield from TH.both(ctx, pr, left(ctx), right(ctx))

        return _drive(ag, script(ag)), pr

    g_plain, _ = run(False)
    g_go, pr = run(True)
    assert g_plain < TH.MARGIN
    assert g_go >= TH.MARGIN - 0.01
    assert pr.waited[1] > 0 and pr.waited[0] == 0


def test_take_one_hand_at_a_time(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    ag = _agent(world)
    pr = TH.Pair()
    inside = []

    def hand(ctx, arm):
        ok = yield from TH.take(ctx, pr, arm, "box")
        assert ok
        for _ in range(10):
            inside.append((ctx.t, arm))
            yield
        TH.free(ctx, arm, "box")

    def script(ctx):
        yield from TH.both(ctx, pr, hand(ctx, 0), hand(ctx, 1))

    _drive(ag, script(ag))
    by_t = {}
    for t, arm in inside:
        by_t.setdefault(t, set()).add(arm)
    assert all(len(v) == 1 for v in by_t.values())
    assert {a for _, a in inside} == {0, 1}


def test_wait_room_until_the_other_leaves(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    W = world
    ag = _agent(W)
    ag.q[0] = W["m0"].float()
    ag.tq = ag.q.clone()
    pr = TH.Pair()
    t_go = {}

    def left(ctx):
        yield from ctx.steps(20)
        yield from TH.go(ctx, pr, 0, JointMove(W["s0"], 1.0), "away")

    def right(ctx):
        pt, _ = ctx.arms.fk(1, W["m1"])
        yield from TH.wait_room(ctx, pr, 1, pt.numpy(), holding=True)
        t_go[1] = ctx.t

    def script(ctx):
        yield from TH.both(ctx, pr, left(ctx), right(ctx))

    _drive(ag, script(ag))
    assert t_go[1] > 20


def test_native_factor_shortens_announced_path(world, monkeypatch):
    m = JointMove(world["m0"], 1.0, v=0.08)
    monkeypatch.setattr(N, "ENABLED", False)
    slow = TH.planned_path(m, world["s0"])
    monkeypatch.setattr(N, "ENABLED", True)
    fast = TH.planned_path(JointMove(world["m0"], 1.0, v=0.08), world["s0"])
    assert len(fast) < len(slow)
    assert torch.allclose(fast[-1], slow[-1], atol=1e-5)


def test_nothing_imports_it():
    import glob

    lib = os.path.dirname(os.path.abspath(TH.__file__))
    for f in glob.glob(os.path.join(lib, "*.py")):
        if os.path.basename(f) != "two_hands.py":
            assert "two_hands" not in open(f).read(), f


class _Track:  # a script's Cartesian servo, as the planner sees it
    def __init__(self, arm, p_goal, R_goal, v, grip=1.0):
        self.arm, self.p_goal, self.R_goal, self.v, self.grip = arm, p_goal, R_goal, v, grip


def test_track_path_estimate(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    arms = world["arms"]
    p_goal, R = arms.fk(0, world["m0"])
    path = TH.planned_path(_Track(0, p_goal.numpy(), R.numpy(), v=0.01), world["s0"], arms=arms)
    p_start, _ = arms.fk(0, world["s0"])
    n_expect = float((p_goal - p_start).norm()) / 0.01
    assert abs(len(path) - n_expect) <= 2
    p_end, _ = arms.fk(0, path[-1])
    assert float((p_end - p_goal).norm()) < 0.005
    assert TH.path_gap(arms, 1, TH.planned_path(JointMove(world["m1"], 1.0), world["s1"]), path) < TH.MARGIN


def _crossing_scripts(W):
    """Two sub-scripts written the usual way (plain ctx.run): the left hand goes to the middle, stays, comes back; the right hand
    goes to the middle two steps later and comes back."""

    def left(ctx):
        yield from ctx.run({0: JointMove(W["m0"], 1.0)}, "left_in")
        yield from ctx.run({0: Hold(None, 1.0, n=15)})
        yield from ctx.run({0: JointMove(W["s0"], 1.0)}, "left_out")

    def right(ctx):
        yield from ctx.steps(2)
        yield from ctx.run({1: JointMove(W["m1"], 1.0)}, "right_in")
        yield from ctx.run({1: JointMove(W["s1"], 1.0)}, "right_out")

    return left, right


def test_hand_wraps_plain_scripts(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    W = world
    left, right = _crossing_scripts(W)
    for wrap in (False, True):
        ag = _agent(W)
        pr = TH.Pair()

        def script(ctx):
            if wrap:
                yield from TH.both(ctx, pr, TH.as_hand(ctx, pr, 0, left), TH.as_hand(ctx, pr, 1, right))
            else:
                yield from TH.both(ctx, pr, left(ctx), right(ctx))

        g = _drive(ag, script(ag))
        if wrap:
            assert g >= TH.MARGIN - 0.01 and pr.waited[1] > 0
        else:
            assert g < TH.MARGIN


def test_hand_other_arm_run_attrs_and_call(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    W = world
    ag = _agent(W)
    pr = TH.Pair()
    seen = {}

    def job():
        return 7

    def sub(ctx):
        ctx.obstacles = "set through the hand"
        seen["call"] = yield from ctx.call(job, pool="cpu")
        seen["t0"] = ctx.t
        yield from ctx.run({1: JointMove(W["m1"], 1.0)}, "other_arm")  # moves the OTHER arm: run as it is, announced
        seen["path1_t0"] = pr.path[1][0]

    def script(ctx):
        yield from TH.both(ctx, pr, TH.as_hand(ctx, pr, 0, sub), _idle(ctx))

    _drive(ag, script(ag))
    assert ag.obstacles == "set through the hand" and seen["call"] == 7
    assert any(isinstance(x, tuple) and len(x) > 1 and x[1] == "two_hands: run for arms" for x in ag.log)
    assert torch.allclose(ag.q[1], W["m1"].float(), atol=0.03)


def _idle(ctx):
    yield


def test_two_holding_hands_one_gives_up(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    W = world
    ag = _agent(W)
    ag.q[0], ag.q[1] = W["l0"].float(), W["r1"].float()  # apart; each wants to go to where the other stands
    ag.tq = ag.q.clone()
    assert flat.arms_gap(W["arms"], ag.q[0], ag.q[1]) >= TH.MARGIN
    ag.grip = torch.tensor([0.4, 0.4])  # both hold something
    pr = TH.Pair()
    res = {}

    def hand_side(ctx, arm, goal_mid, home):
        # each wants to go through the other's place; while it waits it keeps its thing where it is
        why = yield from TH.go(ctx, pr, arm, JointMove(goal_mid, 0.0, v=0.13), f"cross{arm}", holding=True)
        res[arm] = why
        if why == "no room":  # the script's own way out: out of the way to the observation pose
            yield from TH.park(ctx, pr, arm, grip=0.0)

    def script(ctx):
        yield from TH.both(ctx, pr, hand_side(ctx, 0, W["x0"], W["s0"]), hand_side(ctx, 1, W["x1"], W["s1"]))

    _drive(ag, script(ag), n=900)
    gave_up = [a for a in (0, 1) if res.get(a) == "no room"]
    assert len(gave_up) == 1 and gave_up[0] == 1  # same start: arm 1 gives way
    assert res[0] is None and pr.no_room[1] == 1
    assert torch.allclose(ag.q[0], W["x0"].float(), atol=0.03)  # and then the left hand got there


def test_both_frees_only_its_regions(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    ag = _agent(world)
    pr = TH.Pair()
    ag.ws.claim(0, "rack")

    def sub(ctx):
        ok = yield from TH.take(ctx, pr, 1, "box")
        assert ok

    def script(ctx):
        yield from TH.both(ctx, pr, _idle(ctx), sub(ctx))

    _drive(ag, script(ag))
    assert ag.ws.held == {"rack": 0}


def test_k_load_in_announced_path(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", True)
    a = JointMove(world["m0"], 0.0, v=0.08)
    b = JointMove(world["m0"], 0.0, v=0.08)
    b.k_load = 1.5
    assert len(TH.planned_path(b, world["s0"])) < len(TH.planned_path(a, world["s0"]))


def test_too_close_may_back_off(world, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    W = world
    arms = W["arms"]
    R = arms.rot_down(0.0)
    near = None
    for x in np.arange(0.04, 0.32, 0.01):  # the right hand a little too close to the left one (0 < gap < MARGIN)
        q1, ok = arms.solve(1, (float(x), -0.20, TZ + 0.12), R, torch.zeros(6), seeds=48, iters=80)
        if ok and 0.0 < flat.arms_gap(arms, W["m0"], q1) < TH.MARGIN:
            near = q1
            break
    assert near is not None
    ag = _agent(W)
    ag.q[0], ag.q[1] = W["m0"].float(), near.float()
    ag.tq = ag.q.clone()
    pr = TH.Pair()
    res = {}
    p1, R1 = arms.fk(1, near)
    p1 = p1.numpy().astype(np.float64)
    closer = Line(arms, 1, near, p1, p1 + np.array([-0.06, 0.0, 0.0]), R1, 1.0, v=0.012)  # towards the other hand
    away = Line(arms, 1, near, p1, p1 + np.array([0.08, 0.0, 0.04]), R1, 1.0, v=0.012)  # straight away from it
    assert closer.ok and away.ok

    def sub(ctx):
        res["closer"] = yield from TH.go(ctx, pr, 1, closer, "closer", max_wait=5)
        res["away"] = yield from TH.go(ctx, pr, 1, away, "away", max_wait=5)

    def script(ctx):
        yield from TH.both(ctx, pr, _idle(ctx), sub(ctx))

    _drive(ag, script(ag))
    assert res["closer"] == "no room" and res["away"] is None
    assert flat.arms_gap(arms, ag.q[0], ag.q[1]) >= TH.MARGIN
