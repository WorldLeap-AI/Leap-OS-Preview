"""p_infra: rdskills.flow (continuous motion). CPU only.   python -m pytest -q tests/test_flow.py   (from a library copy)
Checks: retime=False is exactly the pieces' waypoints one after the other (p_fill's carry_join by hand) and steps like a Path of them;
re-timed: never more steps than that (perfect tracking: the gain in the simulator is the settling at the joins), every step within the pieces' own joint-step and hand-speed limits, ends exactly at the last waypoint, moves
forward along the same waypoints, slows down at a sharp turn; JointMove pieces; the gripper opens on the way when asked; the library's
own motion classes are untouched."""

import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rdskills import calib  # noqa: E402
from rdskills import motion as M  # noqa: E402
from rdskills import s1_native as N  # noqa: E402
from rdskills.flow import Flow  # noqa: E402

ARM = 1


@pytest.fixture(scope="module")
def setup():
    arms = N.arms()
    R = arms.rot_down(0.0)
    q0, ok = arms.solve(ARM, (0.20, -0.25, calib.TABLE_Z + 0.20), R, torch.zeros(6), seeds=48, iters=80)
    assert ok
    p0, R0 = arms.fk(ARM, q0)
    return arms, q0, p0.numpy().astype(np.float64), R0


def _chain(arms, q0, p0, R0, moves, v=0.013, lim=0.06, eased=True, grip=0.0):
    segs, q, p = [], q0, p0
    for d in moves:
        L = M.Line(arms, ARM, q, p, p + np.asarray(d), R0, grip, v=v, lim=lim, eased=eased, cap=200)
        assert L.ok
        segs.append(L)
        q, p = L.goal_q, p + np.asarray(d)
    return segs


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(torch.as_tensor(x).float(), torch.as_tensor(y).float()) for x, y in zip(a, b))


def _tcp(arms, Q):
    return arms.fk_batch(ARM, torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in Q]))[0].numpy().astype(np.float64)


def test_noretime_is_concatenation_and_steps_like_path(setup, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    arms, q0, p0, R0 = setup
    segs = _chain(arms, q0, p0, R0, [(0.0, 0.08, 0.0), (0.06, 0.0, 0.0), (0.0, 0.0, 0.05)])
    F = Flow(arms, ARM, segs, retime=False)
    cat = [x for s in segs for x in s.traj]
    assert _same(F.traj, cat)
    P = M.Path([t.clone() for t in cat], 0.0)
    q = q0.clone()
    while True:  # perfect tracking: both give the same references and gripper commands every step
        a, b = F.step(q, 0.4), P.step(q, 0.4)
        assert torch.equal(torch.as_tensor(a[0]).float(), torch.as_tensor(b[0]).float()) and float(a[1]) == float(b[1]) and a[2] == b[2]
        q = torch.as_tensor(a[0]).float()
        if a[2]:
            break


def _limits_ok(arms, q0, F, segs, lim):
    Q = [q0] + list(F.traj)
    dj = [float((torch.as_tensor(Q[i + 1]) - torch.as_tensor(Q[i])).abs().max()) for i in range(len(Q) - 1)]
    assert max(dj) <= lim + 1e-5  # the pieces' joint limit
    cat = [x for s in segs for x in s.traj]
    X, Xc = _tcp(arms, Q), _tcp(arms, [q0] + cat)
    dx = np.linalg.norm(X[1:] - X[:-1], axis=1)
    built = np.linalg.norm(Xc[1:] - Xc[:-1], axis=1)
    assert dx.max() <= built.max() * 1.02 + 2e-4  # never faster than the fastest step the pieces were built with
    assert torch.allclose(torch.as_tensor(F.traj[-1]).double(), torch.as_tensor(cat[-1]).double(), atol=1e-6)  # ends exactly there
    for x in X:  # the same Cartesian path: every reference within 15 mm of a built waypoint (they are <= 13 mm apart)
        assert np.min(np.linalg.norm(Xc - x, axis=1)) < 0.015
    return dj


def test_retime_straight_chain_shorter(setup):
    arms, q0, p0, R0 = setup
    segs = _chain(arms, q0, p0, R0, [(0.0, 0.06, 0.0), (0.0, 0.06, 0.0), (0.0, 0.06, 0.0)])  # three eased pieces in one line
    F = Flow(arms, ARM, segs, q0=q0)
    assert len(F.traj) <= sum(len(s.traj) for s in segs)  # eased Lines keep their step count (easing only respaces): never longer
    _limits_ok(arms, q0, F, segs, 0.06)


def test_retime_corners_never_longer(setup):
    arms, q0, p0, R0 = setup
    segs = _chain(arms, q0, p0, R0, [(0.0, 0.08, 0.0), (0.06, 0.0, 0.0), (0.0, 0.0, 0.05)])
    F = Flow(arms, ARM, segs, q0=q0)
    assert len(F.traj) <= sum(len(s.traj) for s in segs)
    _limits_ok(arms, q0, F, segs, 0.06)


def test_reversal_slows_down(setup):
    arms, q0, p0, R0 = setup
    segs = _chain(arms, q0, p0, R0, [(0.0, 0.10, 0.0), (0.0, -0.08, 0.0)], v=0.02, lim=0.09, eased=False)  # straight back
    F = Flow(arms, ARM, segs, q0=q0)
    dj = _limits_ok(arms, q0, F, segs, 0.09)
    X = _tcp(arms, [q0] + list(F.traj))
    turn = int(np.argmax(X[:, 1]))
    assert min(dj[max(0, turn - 2): turn + 2]) <= 0.02 and max(dj) > 2 * 0.02


def test_jointmove_pieces(setup, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    arms, q0, p0, R0 = setup
    g1 = q0 + torch.tensor([0.4, -0.2, 0.1, 0.0, 0.2, 0.0])
    g2 = g1 + torch.tensor([0.3, 0.1, -0.1, 0.1, 0.0, 0.2])
    F = Flow(arms, ARM, [M.JointMove(g1, 1.0, v=0.13), M.JointMove(g2, 1.0, v=0.13)], q0=q0)
    assert torch.allclose(torch.as_tensor(F.traj[-1]).double(), g2.double(), atol=1e-6)
    dj = [float((torch.as_tensor(b) - torch.as_tensor(a)).abs().max()) for a, b in zip([q0] + F.traj[:-1], F.traj)]
    assert max(dj) <= 0.13 + 1e-6
    sp = np.array(dj)
    assert np.all(np.abs(np.diff(sp)) <= 0.04 + 1e-6)  # speed changes stay near the limits (the step-wise braking overshoots a little)


def test_open_on_the_way(setup, monkeypatch):
    monkeypatch.setattr(N, "ENABLED", False)
    arms, q0, p0, R0 = setup
    segs = _chain(arms, q0, p0, R0, [(0.0, 0.10, 0.0), (0.05, 0.0, 0.0)], grip=0.0)
    F = Flow(arms, ARM, segs, q0=q0, open_to=(0.8, 0.5))
    q, cmds = q0.clone(), []
    while True:
        r, c, done = F.step(q, 0.0)
        cmds.append(float(c))
        q = torch.as_tensor(r).float()
        if done:
            break
    n = len(F.traj)
    assert all(c == 0.0 for c in cmds[: n // 2 - 1])
    steps = np.diff(cmds)
    assert steps.max() <= 0.1 + 1e-9 and abs(cmds[-1] - 0.8) < 1e-9


def test_library_classes_untouched():
    import importlib

    src = importlib.util.find_spec("rdskills.motion").origin
    assert "Flow" not in open(src).read()
    assert M.Path.step is not Flow.step and M.Line.__init__ is not Flow.__init__
