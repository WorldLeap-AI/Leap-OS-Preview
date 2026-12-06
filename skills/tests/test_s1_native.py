"""S1 v3 SuperMimic-native execution layer tests (run from the overlay root with ROBODOJO_ROOT set):
    python -m pytest -q tests/test_s1_native.py
Env: NAT_UPSTREAM = a frozen upstream copy (default versions/make_toast_V4R_base), NAT_PATCHED = the native copy of it (default
versions/make_toast_V4R_native, NATIVE_ON), RDSK_S1_MODEL = weights (default: the patched copy's rdskills/data/s1_supermimic.pt)."""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
W = "/root/robodojo/tasks/agy_s0s1_supermimic"
UP = os.environ.get("NAT_UPSTREAM", f"{W}/backups/pre_v5_library")  # the library before the v5 merge (or any upstream copy)
NAT = os.environ.get("NAT_PATCHED", "/root/robodojo/skills")  # the library (layer off by default) or a native copy
HAS = os.path.isdir(UP) and os.path.isdir(NAT)
TOAST = os.path.exists(os.path.join(UP, "rdskills", "scripts", "_make_toast_move.py")) and \
    "_nativize" in open(os.path.join(NAT, "rdskills", "scripts", "_make_toast_move.py")).read()  # only copies that opted their Track in
NAT_ON = "1"  # the 'on' tests switch the layer on explicitly (the shared library has no NATIVE_ON)

from rdskills import motion as M  # noqa: E402
from rdskills import s1_native as N  # noqa: E402


def _loop(code, out, s1, native=None, scenario="mixed", model=None, steps=420):
    env = dict(os.environ, RDSK_S1=s1, PYTHONPATH=code, ROBODOJO_ROOT=os.environ.get("ROBODOJO_ROOT", "/root/robodojo/RoboDojo"))
    env.pop("RDSK_NATIVE", None)
    if native is not None:
        env["RDSK_NATIVE"] = native
    if model:
        env["RDSK_S1_MODEL"] = model
    r = subprocess.run([sys.executable, os.path.join(HERE, "fake_loop.py"), code, out, str(steps), scenario], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return np.load(out, allow_pickle=True), r.stdout


def _model():
    m = os.environ.get("RDSK_S1_MODEL", os.path.join(NAT, "rdskills", "data", "s1_supermimic.pt"))
    return m if os.path.exists(m) else None


SCEN = ["mixed", "legacy"] + (["toast"] if TOAST else [])


@pytest.mark.skipif(not HAS, reason="needs the upstream and native copies")
@pytest.mark.parametrize("scenario", SCEN)
def test_native_off_bit_identical(scenario, tmp_path):
    """RDSK_NATIVE=0 (and RDSK_S1=0): the native copy sends exactly upstream's actions and logs."""
    a, _ = _loop(UP, str(tmp_path / "up.npz"), "0", scenario=scenario)
    b, _ = _loop(NAT, str(tmp_path / "nat_off.npz"), "0", scenario=scenario)  # the copy's own default with S1 off
    if os.path.exists(os.path.join(NAT, "rdskills", "data", "NATIVE_ON")):
        b, _ = _loop(NAT, str(tmp_path / "nat_off.npz"), "0", native="0", scenario=scenario)
    assert a["acts"].shape == b["acts"].shape
    assert np.array_equal(a["acts"], b["acts"]), float(np.abs(a["acts"] - b["acts"]).max())
    assert list(a["log"]) == list(b["log"])


@pytest.mark.skipif(not HAS, reason="needs the upstream and native copies")
@pytest.mark.parametrize("scenario", SCEN)
@pytest.mark.parametrize("s1", ["0", "1"])
def test_native_on_runs_faster_and_finds_contact(scenario, s1, tmp_path):
    """RDSK_NATIVE=1 (the copy's default), S1 off and on: finite and bounded, the scenario ends sooner than upstream's, the fake table is
    still met (mixed: lower_until_contact; toast: the descend track stalls on it), free tracks reach their goals."""
    if s1 == "1" and _model() is None:
        pytest.skip("no S1 weights")
    a, _ = _loop(UP, str(tmp_path / "up.npz"), "0", scenario=scenario)
    b, so = _loop(NAT, str(tmp_path / f"nat_on{s1}.npz"), s1, native=NAT_ON, scenario=scenario, model=_model() if s1 == "1" else None)
    acts = b["acts"]
    assert np.isfinite(acts).all()
    assert float(np.abs(np.diff(acts[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]], axis=0)).max()) < 0.5  # no jumps
    if scenario != "legacy":
        assert int(b["end"]) > 0 and int(a["end"]) > 0
        assert int(b["end"]) < int(a["end"]), (int(b["end"]), int(a["end"]))
    if scenario == "mixed":
        assert "held up" in so
    if scenario == "toast":
        log = [str(e) for e in b["log"]]
        assert any("'descend', False, True" in e for e in log), log  # stalled on the table, not reached
        assert sum("'pre'" in e and "True, False" in e for e in log) == 3, log  # all three free tracks reached


def test_resample_endpoints_and_step_cap():
    q0 = torch.zeros(6)
    traj = [torch.full((6,), 0.01 * (k + 1)) for k in range(40)]
    out = N.resample(traj, q0, 1.5)
    assert torch.allclose(out[-1], traj[-1])
    assert len(out) == int(np.ceil(40 / 1.5))
    steps = [float((b - a).abs().max()) for a, b in zip([q0] + out[:-1], out)]
    assert max(steps) <= 0.015 + 1e-6
    fast = [torch.full((6,), 0.15 * (k + 1)) for k in range(10)]
    out2 = N.resample(fast, q0, 1.5)  # 0.15 x 1.5 > Q_STEP_MAX: the factor is cut to the cap
    steps2 = [float((b - a).abs().max()) for a, b in zip([q0] + out2[:-1], out2)]
    assert max(steps2) <= N.Q_STEP_MAX + 1e-6 and torch.allclose(out2[-1], fast[-1])


def _run(m, q, n=400, alpha=0.88):
    refs = []
    for _ in range(n):
        r, _, done = m.step(q, 1.0)
        refs.append(torch.as_tensor(r).clone())
        q = q + alpha * (torch.as_tensor(r) - q)
        if done:
            break
    return refs, q


def test_jm_peek_matches_and_chain_blends(monkeypatch):
    monkeypatch.setattr(N, "ENABLED", True)
    q = torch.zeros(6)
    m = M.JointMove(torch.full((6,), 0.6), 1.0, v=0.1, tol=0.02, cap=200)
    r0, _, _ = m.step(q, 1.0)
    pk = m.peek(5)
    nxt = [m.step(q, 1.0)[0].clone() for _ in range(5)]
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(pk, nxt))
    assert m.v == pytest.approx(0.15)  # K_FREE x 0.1 (an open hand, reading at its command)
    # a chain through a collinear waypoint: the reference does not stop at it, and passes through it
    via, goal = torch.full((6,), 0.3), torch.full((6,), 0.9)
    ch = M.Chain([M.JointMove(via, 1.0, v=0.1, tol=0.05, cap=200), M.JointMove(goal, 1.0, v=0.1, tol=0.02, cap=200)])
    refs, _ = _run(ch, torch.zeros(6))
    d = [float((b - a).abs().max()) for a, b in zip(refs[:-1], refs[1:])]
    k = min(range(len(refs)), key=lambda i: float((refs[i] - via).abs().max()))
    assert float((refs[k] - via).abs().max()) < 1e-5
    assert min(d[max(0, k - 2):k + 2]) > 0.05  # cruising through the corner
    # the same chain upstream (layer off) stops at the waypoint
    monkeypatch.setattr(N, "ENABLED", False)
    ch0 = M.Chain([M.JointMove(via, 1.0, v=0.1, tol=0.05, cap=200), M.JointMove(goal, 1.0, v=0.1, tol=0.02, cap=200)])
    refs0, _ = _run(ch0, torch.zeros(6))
    assert len(refs) < len(refs0)


def test_hold_trim_only_after_a_move(monkeypatch):
    monkeypatch.setattr(N, "ENABLED", True)

    class Ag:
        pass

    ag = Ag()
    ag.tq, ag.tg, ag.t = torch.zeros(2, 6), torch.ones(2), 0
    jm = M.JointMove(torch.full((6,), 0.2), 1.0, v=0.1)
    N.attach(ag, 0, jm, False)
    N.ended(ag, 0, jm)
    h = M.Hold(None, 1.0, n=10)
    N.attach(ag, 0, h, False)
    q = torch.zeros(6)
    n = 0
    for n in range(1, 11):
        _, _, done = h.step(q, 1.0)
        if done:
            break
    assert n < 10  # trimmed: still and where it is held
    g = M.Grip(None, 0.0, min_t=4, cap=8)
    N.attach(ag, 0, g, False)
    N.ended(ag, 0, g)
    h2 = M.Hold(None, 0.0, n=6)
    N.attach(ag, 0, h2, False)
    for n in range(1, 7):
        _, _, done = h2.step(q, 0.0)
        if done:
            break
    assert n == 6  # after a Grip: the full hold (finger force builds up)


def test_post_stall_reanchor(monkeypatch):
    """v4: a stalled (or guard-stopped) motion leaves no target inside the obstacle: the next Hold(None) holds the measured pose."""
    monkeypatch.setattr(N, "ENABLED", True)

    class Ag:
        pass

    ag = Ag()
    ag.q, ag.tq, ag.tg, ag.t = torch.full((2, 6), 0.1), torch.full((2, 6), 0.5), torch.ones(2), 5
    m = M.JointMove(torch.full((6,), 0.5), 1.0)
    m.stalled = True
    N.attach(ag, 0, m, False)
    N.ended(ag, 0, m)
    assert torch.allclose(ag.tq[0], ag.q[0]) and torch.allclose(ag.tq[1], torch.full((6,), 0.5))
    h = M.Hold(None, 1.0, n=4)
    N.attach(ag, 0, h, False)
    target, _, _ = h.step(ag.q[0], 1.0)
    assert torch.allclose(target, ag.q[0])
    m2 = M.JointMove(torch.full((6,), 0.5), 1.0)
    N.attach(ag, 1, m2, True)
    N.ended(ag, 1, m2, stopped=True)
    assert torch.allclose(ag.tq[1], ag.q[1])


if __name__ == "__main__":  # the library's convention: python tests/<name>.py
    sys.exit(pytest.main([__file__, "-q"]))
