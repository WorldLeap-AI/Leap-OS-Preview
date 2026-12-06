"""CPU dry run of the push planner on a synthetic T: for random poses and goals, is there a next stroke, can an arm run it, how many
steps.  python tests/test_push.py"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(4)
from rdskills import planar as PL, push as PU  # noqa: E402
from rdskills.kin import Arms  # noqa: E402
from tests.test_planar import t_shape  # noqa: E402

A = Arms()
q = torch.zeros(2, 6)
rng = np.random.default_rng(1)
n_ok = 0
for k in range(12):
    c0 = np.array([rng.uniform(-0.45, 0.45), rng.uniform(-0.25, -0.10)])
    y0 = rng.uniform(-math.pi, math.pi)
    c1 = np.array([rng.uniform(-0.45, 0.45), rng.uniform(-0.25, -0.10)])
    y1 = rng.uniform(-math.pi, math.pi)
    cur, pad = t_shape(c0, y0), t_shape(c1, y1, grow=0.002)
    goal = PL.register(cur, pad)
    line = [f"{k}: c0 {np.round(c0, 2)} -> c1 {np.round(c1, 2)} dth {math.degrees(goal['theta']):+.0f}"]
    last = None
    for it in range(12):
        nxt = PU.choose(cur, goal, approaching=last in ("aim at target", "turn at waypoint", "final push", "final turn", "nudge"))
        if nxt is None:
            line.append("aligned")
            break
        t0 = time.time()
        order = (1, 0) if cur.centroid()[0] > 0 else (0, 1)
        st, amount = None, nxt["amount"]
        for _ in range(4):
            st = PU.plan_stroke(A, q, nxt["kind"], nxt["contact"], nxt["direction"], amount, nxt["gap"], nxt["centre"], order, curve=nxt.get("curve", 0.0) * amount / nxt["amount"],
                                travel=nxt.get("travel"))
            if st is not None:
                break
            amount *= 0.7
        if st is None:
            line.append(f"{nxt['kind']} {nxt['amount']:.3f} gap {nxt['gap']:.3f}: NO PLAN ({time.time() - t0:.1f}s)")
            break
        line.append(f"{nxt['why']}:{st.kind[:2]} {st.amount:+.2f} cv {nxt.get('curve', 0.0):+.2f} g{nxt['gap']:.3f} a{st.arm} n{st.info['steps']}")
        # pretend the stroke did what was asked
        last = nxt["why"]
        if st.kind == "translate" and nxt.get("travel") is not None:
            T = {"theta": 0.0, "t": st.amount * np.asarray(nxt["travel"]), "c": cur.centroid()}
        elif st.kind == "translate":
            cv = nxt.get("curve", 0.0) * st.amount / nxt["amount"]
            h = 0.5 * cv
            chord = st.amount * (math.sin(h) / h if abs(h) > 1e-4 else 1.0)
            T = {"theta": cv, "t": chord * (np.array([[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]]) @ st.direction), "c": cur.centroid()}
        else:
            T = {"theta": math.copysign(max(abs(st.amount) * PU.TURN_GAIN - PU.TURN_DEAD, 0.0), st.amount), "t": PU.turn_shift(st.direction, st.amount), "c": cur.centroid()}
        T["centre"] = T["c"] + T["t"]
        cur = PL.move_raster(cur, T)
        goal = PL.register(cur, pad, PL.wrap(goal["theta"] - T["theta"]), math.radians(12))
        n_ok += 1
    print(" | ".join(line))
print("strokes planned", n_ok)
