"""CPU check of planar.register / hull_edges on a synthetic T shape.  python tests/test_planar.py"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rdskills import planar as PL  # noqa: E402


def t_shape(centre, yaw, grow=0.0, res=0.0005, span=0.24, at=None):
    at = centre if at is None else at
    n = int(round(span / res))
    cs, rs = np.meshgrid(np.arange(n), np.arange(n))
    x = at[0] - span / 2 + (cs + 0.5) * res - centre[0]
    y = at[1] - span / 2 + (rs + 0.5) * res - centre[1]
    c, s = math.cos(-yaw), math.sin(-yaw)
    bx, by = c * x - s * y, s * x + c * y
    bar = (bx > -0.04 - grow) & (bx < -0.02 + grow * 0) & (np.abs(by) < 0.03 + grow)
    stem = (bx >= -0.02 - grow) & (bx < 0.04 + grow) & (np.abs(by) < 0.01)
    return PL.Raster(bar | stem, np.asarray(at, dtype=float), span, res)


rng = np.random.default_rng(0)
errs = []
t0 = time.time()
for k in range(8):
    c0, y0 = rng.uniform(-0.02, 0.02, 2), rng.uniform(-math.pi, math.pi)
    c1, y1 = c0 + rng.uniform(-0.03, 0.03, 2) + np.array([0.3, 0.1]), rng.uniform(-math.pi, math.pi)
    A, B = t_shape(c0, y0), t_shape(c1, y1, grow=0.002)
    T = PL.register(A, B)
    P = PL.apply(T, np.array([c0]))[0]
    errs.append((1000 * np.linalg.norm(P - c1), math.degrees(abs(PL.wrap(T["theta"] - (y1 - y0)))), T["iou"]))
print("register: [pos mm, yaw deg, iou]", np.round(errs, 2).tolist(), f"{(time.time() - t0) / 8:.2f}s each")
A = t_shape((0.0, 0.0), 0.0)
edges, c = PL.hull_edges(A)
print("centroid", np.round(c, 4))
for e in edges:
    print("edge", np.round(e.a, 3), np.round(e.b, 3), "n_in", np.round(e.n_in, 2), "L", round(e.length, 3), "s_c", round(e.s_c, 2), "solid", round(e.solid, 2))
print("outline", np.round(PL.outline(A), 3).tolist())
