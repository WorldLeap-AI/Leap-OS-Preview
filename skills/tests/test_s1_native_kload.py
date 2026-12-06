"""NativeMotion per-thing k_load (p_infra 12-02, MAIN_RULINGS 30). Compares this library's s1_native with the v5.1 module (library md5
1f41dbd7, kept next to this file as s1_native_v51.py).      python -m pytest -q tests/test_s1_native_kload.py   (CPU only)
Checks: without k_load every prepared motion is exactly v5.1's (loaded / empty Lines, joint paths, JointMoves); a held fast Line with
k_load 1.5 runs ~1.5x fewer steps to the same end with no joint step above Q_STEP_MAX; a held JointMove with k_load gets v x k (capped)
and acc x k; an empty hand ignores k_load (K_FREE); a Chain passes its k_load to parts without their own; factor() keeps its old
two-argument form."""

import importlib.util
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

_spec = importlib.util.spec_from_file_location("rdskills.s1_native_v51", os.environ.get("NAT_V51", os.path.join(HERE, "s1_native_v51.py")))
O = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(O)
ARM = 1
HELD = (0.0, 0.4)  # gripper command closed, reading 0.4: something between the fingers
EMPTY = (1.0, 1.0)


class _Ag:
    s1n_end = None
    tq = None
    q = None


@pytest.fixture(scope="module")
def setup():
    arms = N.arms()
    R = arms.rot_down(0.0)
    q0, ok = arms.solve(ARM, (0.20, -0.25, calib.TABLE_Z + 0.20), R, torch.zeros(6), seeds=48, iters=80)
    assert ok
    p0, R0 = arms.fk(ARM, q0)
    return arms, q0, p0.numpy().astype(np.float64), R0


def _line(arms, q0, p0, R0, d, v, grip, k_load=None):
    L = M.Line(arms, ARM, q0, p0, p0 + np.asarray(d), R0, grip, v=v, lim=0.06)
    assert L.ok
    if k_load is not None:
        L.k_load = k_load
    L._nx = (_Ag(), ARM, False)
    return L


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(torch.as_tensor(x), torch.as_tensor(y)) for x, y in zip(a, b))


def _steps(q0, traj):
    Q = torch.stack([torch.as_tensor(q0)] + [torch.as_tensor(t) for t in traj])
    return (Q[1:] - Q[:-1]).abs().max(dim=1).values


def test_unset_is_v51(setup):
    arms, q0, p0, R0 = setup
    for (cmd, rd) in (HELD, EMPTY):
        for v in (0.004, 0.012):
            a, b = _line(arms, q0, p0, R0, (0.0, 0.10, -0.04), v, cmd), _line(arms, q0, p0, R0, (0.0, 0.10, -0.04), v, cmd)
            N.traj_prepare(a, q0, rd, line=True)
            O.traj_prepare(b, q0, rd, line=True)
            assert _same(a.traj, b.traj)
            pa, pb = M.Path([t.clone() for t in a.traj], cmd), M.Path([t.clone() for t in a.traj], cmd)
            pa._nx = pb._nx = (_Ag(), ARM, False)
            N.traj_prepare(pa, q0, rd)
            O.traj_prepare(pb, q0, rd)
            assert _same(pa.traj, pb.traj)
        g = q0 + torch.tensor([0.3, -0.2, 0.1, 0.0, 0.1, 0.2])
        ja, jb = M.JointMove(g, cmd, v=0.10), M.JointMove(g, cmd, v=0.10)
        N.jm_init(ja, q0.clone(), rd)
        O.jm_init(jb, q0.clone(), rd)
        assert (ja.v, ja.acc, ja._k) == (jb.v, jb.acc, jb._k)


def test_held_line_k_load(setup):
    arms, q0, p0, R0 = setup
    base = _line(arms, q0, p0, R0, (0.0, 0.12, 0.0), 0.012, HELD[0])
    fast = _line(arms, q0, p0, R0, (0.0, 0.12, 0.0), 0.012, HELD[0], k_load=1.5)
    n_built = len(base.traj)
    N.traj_prepare(base, q0, HELD[1], line=True)
    N.traj_prepare(fast, q0, HELD[1], line=True)
    assert len(base.traj) == n_built  # K_LOAD 1.0: as built
    assert len(fast.traj) <= int(np.ceil(n_built / 1.5)) + 1 and len(fast.traj) < n_built
    assert float(_steps(q0, fast.traj).max()) <= N.Q_STEP_MAX + 1e-6
    assert torch.allclose(torch.as_tensor(fast.traj[-1]), torch.as_tensor(base.traj[-1]), atol=1e-6)


def test_held_jointmove_k_load_and_empty_ignores_it(setup):
    arms, q0, p0, R0 = setup
    g = q0 + torch.tensor([0.3, -0.2, 0.1, 0.0, 0.1, 0.2])
    m = M.JointMove(g, HELD[0], v=0.10)
    m.k_load = 1.5
    N.jm_init(m, q0.clone(), HELD[1])
    assert abs(m.v - min(N.Q_STEP_MAX, 0.15)) < 1e-9 and abs(m.acc - 1.5 * M.JointMove.ACC) < 1e-9 and m._k == 1.5
    e = M.JointMove(g, EMPTY[0], v=0.10)
    e.k_load = 3.0
    N.jm_init(e, q0.clone(), EMPTY[1])
    assert e._k == N.K_FREE


def test_chain_passes_k_load():
    a, b = M.JointMove(torch.zeros(6), 0.0), M.JointMove(torch.ones(6) * 0.1, 0.0)
    b.k_load = 1.2
    ch = M.Chain([a, b])
    ch.k_load = 1.5
    N.chain_prepare(ch)
    assert a.k_load == 1.5 and b.k_load == 1.2
    c, d = M.JointMove(torch.zeros(6), 0.0), M.JointMove(torch.ones(6) * 0.1, 0.0)
    N.chain_prepare(M.Chain([c, d]))
    assert "k_load" not in c.__dict__ and "k_load" not in d.__dict__


def test_factor_two_arguments():
    assert N.factor(*HELD) == O.factor(*HELD) == N.K_LOAD
    assert N.factor(*EMPTY) == O.factor(*EMPTY) == N.K_FREE
