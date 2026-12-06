"""S1 SuperMimic unit tests (CPU; from the library root): CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD python tests/test_s1_supermimic.py
Env: S1_UPSTREAM = a frozen upstream copy (default versions/make_toast_V4R_base), S1_PATCHED = the same copy with the S1 patch
(default versions/make_toast_V4R_s1); RDSK_S1_MODEL = weights (default: rdskills/data/s1_supermimic.pt of the overlay)."""

import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
W = "/root/robodojo/tasks/agy_s0s1_supermimic"
UP = os.environ.get("S1_UPSTREAM", f"{W}/backups/pre_v5_library")  # the library before the v5 merge (or any upstream copy)
PATCHED = os.environ.get("S1_PATCHED", "/root/robodojo/skills")  # the library with the S1 hooks (S1 off by default)

from rdskills import calib  # noqa: E402
from rdskills import s1_supermimic as S1  # noqa: E402
from rdskills.kin import Arms  # noqa: E402


def _rand_q(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    lo, hi = torch.tensor(calib.Q_LO), torch.tensor(calib.Q_HI)
    return lo + (hi - lo) * torch.rand(n, 6, generator=g)


def test_diff_fk_matches_kin():
    arms = Arms()
    fk = S1.DiffFK(arms)
    for a in (0, 1):
        Q = _rand_q(2000, seed=a)
        p_ref, R_ref, _ = arms.fk_batch(a, Q)
        p, R = fk(Q, a, with_rot=True)
        err_mm = float((p - p_ref).norm(dim=-1).max()) * 1000
        assert err_mm < 0.05, err_mm
        assert float((R - R_ref).abs().max()) < 1e-4
    q = _rand_q(4).requires_grad_(True)
    fk(q, 0).sum().backward()
    assert torch.isfinite(q.grad).all() and float(q.grad.abs().sum()) > 0


def _blob(path):
    wm, tr = S1.WorldModel(), S1.Tracker()
    with torch.no_grad():
        wm.a_logit.fill_(float(torch.logit(torch.tensor(0.88))))
        for p in tr.parameters():  # a non-trivial tracker: random last layer
            p.normal_(0, 0.3)
    torch.save({"wm": wm.state_dict(), "tr": tr.state_dict(), "meta": {"block_mm": 6.0, "contact_mm": 2.0}}, path)


class _Ag:
    def __init__(self, q):
        self.q, self.grip, self.tq, self.tg, self.t, self.i = q.clone(), torch.zeros(2), q.clone(), torch.zeros(2), 0, 0


@pytest.mark.parametrize("weights", ["random", "trained"])
def test_jammed_arm_no_nan_and_bounded(weights, tmp_path):
    path = os.environ.get("RDSK_S1_MODEL", os.path.join(ROOT, "rdskills", "data", "s1_supermimic.pt"))
    if weights == "random" or not os.path.exists(path):
        path = str(tmp_path / "rand.pt")
        _blob(path)
    rt = S1.S1Runtime(path)
    q = torch.zeros(2, 6) + 0.3
    ag = _Ag(q)
    ys, ks = [], []
    for t in range(60):
        ag.t = t + 1
        ag.tq = q + 0.01 * (t + 1)  # the target runs away: the arm is jammed (q never moves)
        ag.s1_ahead, ag.s1_ahead_t, ag.s1_mode = [[ag.tq[0].clone()], [ag.tq[1].clone()]], [ag.t, ag.t], ["track", "track"]
        ag.u_sent = ag.tq.clone()
        rt.command([ag])
        u = ag.u_sent
        assert torch.isfinite(u).all()
        lim = torch.maximum(S1.LEAD_GAIN * (ag.tq - ag.q).abs(), torch.full_like(q, S1.LEAD_MAX))
        assert bool(((u - ag.q).abs() <= lim + 1e-6).all())
        ys.append(float(np.linalg.norm(ag.s1_info["res"][0])))
        ks.append(min(ag.s1["kp_scale"]))
    # a NaN reading must not poison the command
    ag.q = torch.full((2, 6), float("nan"))
    ag.t += 1
    ag.u_sent = ag.tq.clone()
    rt.command([ag])
    assert torch.isfinite(ag.u_sent).all()
    # a jammed arm shows up in the observer residual and S1 yields (kp scale 0)
    assert max(ys) > rt.BLOCK_MM
    assert min(ks) == 0.0


def _loop(code, out, s1, model=None, scenario="mixed"):
    env = dict(os.environ, RDSK_S1=s1, PYTHONPATH=code, ROBODOJO_ROOT=os.environ.get("ROBODOJO_ROOT", "/root/robodojo/RoboDojo"))
    if model:
        env["RDSK_S1_MODEL"] = model
    r = subprocess.run([sys.executable, os.path.join(HERE, "fake_loop.py"), code, out, "320", scenario], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return np.load(out, allow_pickle=True), r.stdout


@pytest.mark.skipif(not (os.path.isdir(UP) and os.path.isdir(PATCHED)), reason="needs the upstream and patched copies")
def test_rdsk_s1_off_bit_identical(tmp_path):
    a, so_a = _loop(UP, str(tmp_path / "up.npz"), "0")
    b, so_b = _loop(PATCHED, str(tmp_path / "patched_off.npz"), "0")
    assert a["acts"].shape == b["acts"].shape
    assert np.array_equal(a["acts"], b["acts"]), float(np.abs(a["acts"] - b["acts"]).max())
    assert list(a["log"]) == list(b["log"])
    assert "held up" in so_a  # the fake table was met


@pytest.mark.skipif(not os.path.isdir(PATCHED), reason="needs the patched copy")
def test_rdsk_s1_on_runs_bounded(tmp_path):
    model = os.environ.get("RDSK_S1_MODEL", os.path.join(PATCHED, "rdskills", "data", "s1_supermimic.pt"))
    if not os.path.exists(model):
        model = str(tmp_path / "rand.pt")
        _blob(model)
    b, so = _loop(PATCHED, str(tmp_path / "patched_on.npz"), "1", model)
    acts = b["acts"]
    assert np.isfinite(acts).all()
    a, _ = _loop(UP, str(tmp_path / "up.npz"), "0")
    assert not np.array_equal(a["acts"], acts)  # S1 does change what is sent
    assert "held up" in so  # and the contact is still found


@pytest.mark.skipif(not (os.path.isdir(UP) and os.path.isdir(PATCHED)), reason="needs the upstream and patched copies")
def test_v2_legacy_motions_untouched_by_s1(tmp_path):
    """v2 strict opt-in: a script that uses only its own servo class (no peek) and holds sends exactly upstream's actions with RDSK_S1=1."""
    model = os.environ.get("RDSK_S1_MODEL", os.path.join(PATCHED, "rdskills", "data", "s1_supermimic.pt"))
    if not os.path.exists(model):
        model = str(tmp_path / "rand.pt")
        _blob(model)
    a, _ = _loop(UP, str(tmp_path / "up_legacy.npz"), "0", scenario="legacy")
    b, _ = _loop(PATCHED, str(tmp_path / "on_legacy.npz"), "1", model, scenario="legacy")
    assert np.array_equal(a["acts"], b["acts"]), float(np.abs(a["acts"] - b["acts"]).max())


if __name__ == "__main__":  # the library's convention: python tests/<name>.py
    sys.exit(pytest.main([__file__, "-q"]))
