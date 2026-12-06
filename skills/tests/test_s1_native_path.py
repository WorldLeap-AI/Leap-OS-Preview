"""NativeMotion v5.1 (p_infra 12-02): joint paths are sped up only where the TCP moves fast. Compares this library's s1_native with the
v5.0 module (library md5 5099082f, kept next to this file as s1_native_v50.py) on joint paths built like task scripts build them.
    python -m pytest -q tests/test_s1_native_path.py          (from a library copy; CPU only)
Checks: a path that is fast throughout (a Line-built path with its short last remainder step) gets exactly v5.0's commands; a slow
path is left as it is (v5.0 sped it up); a fast-then-slow path keeps the slow stretch's speed and speeds up the rest; free=True /
RDSK_NATIVE_PATH=all give v5.0's commands, free=False none; lines and held loads are unchanged."""

import importlib.util
import math
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from rdskills import calib  # noqa: E402
from rdskills import motion as M  # noqa: E402
from rdskills import s1_native as N  # noqa: E402

_spec = importlib.util.spec_from_file_location("rdskills.s1_native_v50", os.environ.get("NAT_V50", os.path.join(HERE, "s1_native_v50.py")))
O = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(O)
ARM = 1


class _Ag:
    s1n_end = None
    tq = None
    q = None


@pytest.fixture(scope="module")
def setup():
    arms = N.arms()
    R = arms.rot_down(0.0)  # hand straight down over the table, as before a grasp
    q0, ok = arms.solve(ARM, (0.20, -0.25, calib.TABLE_Z + 0.20), R, torch.zeros(6), seeds=48, iters=80)
    assert ok
    p0, R0 = arms.fk(ARM, q0)
    return arms, q0, p0.numpy().astype(np.float64), R0


def _line(arms, q0, p0, R0, d, v, **kw):
    L = M.Line(arms, ARM, q0, p0, p0 + np.asarray(d), R0, 1.0, v=v, **kw)
    assert L.ok
    return L.traj


def _prep(mod, traj, q0, grip_cmd=1.0, reading=1.0, free=None, line=False):
    m = M.Path([t.clone() for t in traj], grip_cmd)
    if free is not None:
        m.free = free
    m._nx = (_Ag(), ARM, False)
    mod.traj_prepare(m, q0, reading, line=line)
    return m.traj


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(torch.as_tensor(x), torch.as_tensor(y)) for x, y in zip(a, b))


def _tcp_steps(arms, q0, traj):
    Q = torch.stack([torch.as_tensor(q0)] + [torch.as_tensor(t) for t in traj])
    P = arms.fk_batch(ARM, Q)[0]
    return (P[1:] - P[:-1]).norm(dim=-1).numpy()


def test_fast_path_is_v50_exactly(setup):
    arms, q0, p0, R0 = setup
    traj = _line(arms, q0, p0, R0, (0.0, 0.10, -0.05), 0.012)  # 11.18 cm at 12 mm/step: a 3.8 mm last step
    d = _tcp_steps(arms, q0, traj)
    assert d.min() < N.PATH_FAST <= np.median(d)  # it does have a slow remainder step
    new, old = _prep(N, traj, q0), _prep(O, traj, q0)
    assert len(old) < len(traj)  # v5.0 sped it up
    assert _same(new, old)


def test_slow_path_kept(setup):
    arms, q0, p0, R0 = setup
    traj = _line(arms, q0, p0, R0, (0.0, 0.0, -0.06), 0.004)  # a 4 mm/step approach (pressing.py V_SEEK)
    new, old = _prep(N, traj, q0), _prep(O, traj, q0)
    assert _same(new, traj)
    assert len(old) < len(traj)


def test_fast_then_slow(setup):
    arms, q0, p0, R0 = setup
    fast = _line(arms, q0, p0, R0, (0.0, 0.12, 0.0), 0.012)
    pm = arms.fk(ARM, fast[-1])[0].numpy().astype(np.float64)
    slow = M.Line(arms, ARM, fast[-1], pm, pm + np.array([0.0, 0.0, -0.05]), R0, 1.0, v=0.004).traj
    traj = fast + slow
    new = _prep(N, traj, q0)
    assert len(slow) + 0.6 * len(fast) <= len(new) < len(traj)
    dn = _tcp_steps(arms, q0, new)
    tail = dn[-len(slow) + 1:]
    assert tail.max() <= 0.0045  # the approach keeps its 4 mm/step
    assert np.median(dn[: len(fast) // 2]) >= 1.4 * 0.012  # the transit is sped up 1.5x
    assert torch.equal(torch.as_tensor(new[-1]), torch.as_tensor(traj[-1]))


def test_path_built_at_fast_line_is_kept(setup):
    arms, q0, p0, R0 = setup
    traj = _line(arms, q0, p0, R0, (0.0, 0.0, -0.08), N.FAST_LINE)  # built at exactly 8 mm/step (store_laptop's lid descent): not sped up
    assert _same(_prep(N, traj, q0), traj)


def test_marks_and_switch(setup, monkeypatch):
    arms, q0, p0, R0 = setup
    slow = _line(arms, q0, p0, R0, (0.0, 0.0, -0.06), 0.004)
    old = _prep(O, slow, q0)
    assert _same(_prep(N, slow, q0, free=True), old)
    fast = _line(arms, q0, p0, R0, (0.0, 0.10, -0.06), 0.012)
    assert _same(_prep(N, fast, q0, free=False), fast)
    monkeypatch.setattr(N, "PATH_RULE", "all")
    assert _same(_prep(N, slow, q0), old)


def test_loaded_hand_and_lines_unchanged(setup):
    arms, q0, p0, R0 = setup
    slow = _line(arms, q0, p0, R0, (0.0, 0.0, -0.06), 0.004)
    fast = _line(arms, q0, p0, R0, (0.0, 0.10, -0.06), 0.012)
    for traj in (slow, fast):
        assert _same(_prep(N, traj, q0, grip_cmd=0.0, reading=0.4), traj)  # something held: K_LOAD = 1
        assert _same(_prep(N, traj, q0, grip_cmd=0.0, reading=0.4), _prep(O, traj, q0, grip_cmd=0.0, reading=0.4))
    for v in (0.004, 0.012):
        L1 = M.Line(arms, ARM, q0, p0, p0 + np.array([0.0, 0.10, -0.06]), R0, 1.0, v=v)
        L2 = M.Line(arms, ARM, q0, p0, p0 + np.array([0.0, 0.10, -0.06]), R0, 1.0, v=v)
        for L in (L1, L2):
            L._nx = (_Ag(), ARM, False)
        N.traj_prepare(L1, q0, 1.0, line=True)
        O.traj_prepare(L2, q0, 1.0, line=True)
        assert _same(L1.traj, L2.traj)


def test_resample_var_constant_matches_resample():
    q0 = torch.zeros(6)
    traj = [torch.full((6,), 0.01 * (k + 1)) for k in range(40)]
    a = N.resample(traj, q0, 1.5)
    b = N.resample_var(traj, q0, [1.5] * 40)
    assert len(a) == len(b) and all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))
    c = N.resample_var(traj, q0, [1.0] * 40)
    assert len(c) == 40 and all(torch.allclose(x, y) for x, y in zip(c, traj))
    assert math.isclose(float(b[-1][0]), 0.40, abs_tol=1e-7)
