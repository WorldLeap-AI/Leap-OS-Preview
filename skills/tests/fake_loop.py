"""Closed loop of an rdskills copy against a fake first-order arm (q' = q + 0.88 (u - q)) with a rigid table plane under the left hand:
  python tests/fake_loop.py <code dir> <out.npz> [steps]
Records every 14-D action the Policy sends. Used to prove RDSK_S1=0 is bit-identical to the frozen upstream copy, and that RDSK_S1=1
stays finite and bounded. No simulator, no XPolicyLab (stubbed: identity state packing)."""

import os
import sys
import types

import numpy as np

CODE = os.path.abspath(sys.argv[1])
OUT = sys.argv[2]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 320
SCENARIO = sys.argv[4] if len(sys.argv) > 4 else "mixed"  # mixed | legacy (only a task-style custom servo + holds, no core primitive)
# | toast (v3: make_toast's own Cartesian Track, free and contact moves, holds, grips, a via chain; toast copies only)
sys.path.insert(0, CODE)
m = types.ModuleType("XPolicyLab.utils.process_data")
m.get_robot_action_dim_info = lambda t: None
m.pack_robot_state = lambda obs, kind, info, source_type=None: np.asarray(obs["state14"], dtype=np.float64)
m.unpack_robot_state = lambda out, kind, info, source_type=None: np.asarray(out[0], dtype=np.float64)
for name in ("XPolicyLab", "XPolicyLab.utils"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["XPolicyLab.utils.process_data"] = m

import torch  # noqa: E402

from rdskills import calib  # noqa: E402
from rdskills.kin import hand_rot  # noqa: E402
from rdskills.motion import JointMove, Line  # noqa: E402
from rdskills.policy import Policy  # noqa: E402

TABLE_TCP = calib.TABLE_Z + calib.TIP  # straight-down fingertips meet the table at this TCP height


def script(ctx):
    from rdskills import skills as S

    yield from S.observe_pose(ctx)
    R = hand_rot(0.3, 0.0)
    q0, ok = ctx.arms.solve(0, torch.tensor([-0.25, -0.12, 0.86]), R, ctx.q[0], seeds=24, iters=60)
    q1, ok1 = ctx.arms.solve(1, torch.tensor([0.25, -0.05, 1.00]), hand_rot(-0.4, 0.2), ctx.q[1], seeds=24, iters=60)
    yield from ctx.run({0: JointMove(q0, 1.0, v=0.13), 1: JointMove(q1, 1.0, v=0.2)}, "to_top")
    p, Rm = ctx.arms.fk(1, ctx.q[1])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({1: Line(ctx.arms, 1, ctx.q[1], p, p + np.array([0.0, 0.12, -0.05]), Rm, 1.0, v=0.015)}, "line")
    _, R0 = ctx.arms.fk(0, ctx.q[0])
    why, z = yield from S.lower_until_contact(ctx, 0, R0, TABLE_TCP - 0.03, 1.0)
    ctx.note("touch result", why, round(z, 4))
    yield from S.retreat(ctx, 0)
    ctx.note("scenario end")
    yield from S.hold(ctx)


def toast_script(ctx):
    """make_toast's execution vocabulary on the fake arm: free Tracks (pre / back_off), a contact Track into the fake table (descend),
    settle holds, a grip, a joint move through a via waypoint (Chain)."""
    from rdskills import skills as S
    from rdskills.motion import Grip, Hold, JointMove, safe_joint_move
    from rdskills.scripts._make_toast_move import Track

    yield from S.observe_pose(ctx)
    R = hand_rot(0.3, 0.0)
    q0, _ = ctx.arms.solve(0, torch.tensor([-0.25, -0.12, 0.90]), R, ctx.q[0], seeds=24, iters=60)
    yield from ctx.run({0: JointMove(q0, 0.33, v=0.12, tol=0.02, cap=90, what="pre_grasp")}, "pre_grasp")
    yield from ctx.run({0: Hold(None, 0.33, n=4)})
    p, Rm = ctx.arms.fk(0, ctx.q[0])
    p = p.numpy().astype(np.float64)
    for k, d in enumerate(((0.04, 0.05, 0.03), (-0.06, -0.02, 0.01), (0.02, -0.03, -0.02))):
        m = Track(ctx.arms, 0, p + np.array(d), Rm, 0.33, v=0.006, cap=60, stall=8, what="pre")
        yield from ctx.run({0: m}, "pre")
        ctx.note("track result", "pre", k, bool(m.reached), bool(m.stalled), round(float(m.left), 4))
        yield from ctx.run({0: Hold(None, 0.33, n=4)})
    p, Rm = ctx.arms.fk(0, ctx.q[0])
    p = p.numpy().astype(np.float64)
    m = Track(ctx.arms, 0, np.array([p[0], p[1], TABLE_TCP - 0.02]), Rm, 0.33, v=0.004, tol=0.0015, cap=80, stall=8, what="descend")
    yield from ctx.run({0: m}, "descend")
    ctx.note("track result", "descend", bool(m.reached), bool(m.stalled), round(float(m.left), 4))
    yield from ctx.run({0: Grip(None, 0.0, min_t=10, cap=18, ramp=0.05, what="close")}, "close")
    yield from ctx.run({0: Hold(None, 0.0, n=5)})
    p, Rm = ctx.arms.fk(0, ctx.q[0])
    p = p.numpy().astype(np.float64)
    m = Track(ctx.arms, 0, p + np.array([0.0, 0.0, 0.08]), Rm, 0.0, v=0.006, cap=40, stall=10, what="back_off")
    yield from ctx.run({0: m}, "back_off")
    ctx.note("track result", "back_off", bool(m.reached), bool(m.stalled), round(float(m.left), 4))
    q1, _ = ctx.arms.solve(1, torch.tensor([0.25, -0.05, 1.00]), hand_rot(-0.4, 0.2), ctx.q[1], seeds=24, iters=60)
    via = ctx.shell.q_wide[1] + torch.tensor([0.0, -0.3, 0.2, 0.0, 0.0, 0.0])
    from rdskills.motion import Chain

    yield from ctx.run({1: Chain([JointMove(via, 1.0, v=0.13, tol=0.05, cap=70, what="home_via"), JointMove(q1, 1.0, v=0.13, tol=0.02, cap=70, what="home")])}, "via")
    yield from ctx.run({1: Hold(None, 1.0, n=6)})
    ctx.note("scenario end")
    yield from S.hold(ctx)


class LegacyServo:
    """A task script's own servo (like make_toast's Track): target recomputed from the MEASURED joints, no peek(), stall-guarded."""

    def __init__(self, goal, v=0.01, stall=6, cap=120):
        self.goal, self.v, self.stall, self.cap, self.t, self.what = torch.as_tensor(goal, dtype=torch.float32), v, stall, cap, 0, "legacy"

    def step(self, q, grip):
        self.t += 1
        d = self.goal - q
        n = float(d.abs().max())
        return q + d * min(1.0, self.v / max(n, 1e-6)), 0.3, n < 0.004 or self.t >= self.cap


def legacy_script(ctx):
    from rdskills.motion import Hold

    for k in range(3):
        g0 = ctx.q[0] + torch.tensor([0.2, -0.15, 0.1, 0.05, 0.1, -0.2]) * (1 if k % 2 == 0 else -1)
        g1 = ctx.q[1] + torch.tensor([-0.1, 0.1, 0.15, -0.1, 0.05, 0.3]) * (1 if k % 2 == 0 else -1)
        yield from ctx.run({0: LegacyServo(g0), 1: LegacyServo(g1, v=0.02)}, "legacy")
        yield from ctx.run({0: Hold(None, 0.3, n=6), 1: Hold(None, 0.3, n=6)})
    while True:
        yield


def main():
    pol = Policy({"env_cfg_type": "arx_x5", "planner": {"mixed": script, "legacy": legacy_script, "toast": toast_script}[SCENARIO]})
    q = torch.zeros(2, 6)
    g = torch.ones(2)
    acts, qs = [], []
    for t in range(STEPS):
        st = np.concatenate([q[0].numpy(), [float(g[0])], q[1].numpy(), [float(g[1])]])
        pol.update_obs_batch([{"env_idx": 0, "state14": st, "instruction": "fake loop"}])
        a = pol.get_action_batch([0])[0]
        acts.append(np.asarray(a, dtype=np.float64))
        u = torch.as_tensor(np.stack([a[:6], a[7:13]]), dtype=torch.float32)
        qn = q + 0.88 * (u - q)
        p, _ = pol.arms.fk(0, qn[0])
        if float(p[2]) < TABLE_TCP:  # the table holds the left hand up: it stays where it was
            qn[0] = q[0]
        q = qn
        qs.append(q.numpy().copy())
        g = torch.as_tensor([a[6], a[13]], dtype=torch.float32)
    ag = pol.agents[0]
    end = [e[0] for e in ag.log if len(e) > 1 and e[1] == "scenario end"]
    np.savez(OUT, acts=np.stack(acts), log=np.array([str(e) for e in ag.log], dtype=object),
             s1=np.array(os.environ.get("RDSK_S1", "0")), end=np.array(end[0] if end else -1), qs=np.stack(qs))
    print("touch:", [e for e in ag.log if len(e) > 1 and e[1] in ("touch result", "track result")], "steps", STEPS, "end", end, flush=True)
    os._exit(0)


main()
