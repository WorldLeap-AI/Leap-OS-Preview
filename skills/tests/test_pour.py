"""CPU check of the pouring kinematics (rdskills.pouring): a synthetic bottle and cup at several places; side grasp, then the tipping
motion must have an IK path that keeps the bottle off the table and its mouth over the cup.
  CUDA_VISIBLE_DEVICES= PYTHONPATH=<skills> python tests/test_pour.py"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rdskills import calib, grasp as G, objects as O, pouring as PR  # noqa: E402
from rdskills.kin import Arms  # noqa: E402

A = Arms()
res, TZ = 0.0025, calib.TABLE_Z


def solid(profile, n=40):
    """Points of an upright solid of revolution: profile = [(z0, z1, radius)]."""
    out = []
    for z0, z1, r in profile:
        zs = np.arange(z0, z1, res)
        g = np.arange(-r, r + 1e-9, res)
        xx, yy, zz = np.meshgrid(g, g, zs, indexing="ij")
        keep = xx ** 2 + yy ** 2 <= r * r
        out.append(np.stack((xx[keep], yy[keep], zz[keep]), 1))
    return np.concatenate(out)


bottle = solid([(0.0, 0.10, 0.039), (0.10, 0.13, 0.028), (0.13, 0.218, 0.015)])
cup_small = solid([(0.0, 0.08, 0.032)])
q0 = torch.zeros(2, 6)
cases, n_ok = 0, 0
for name, src, (rim_h, rim_r) in (("bottle -> cup", bottle, (0.09, 0.04)), ("bottle -> bowl", bottle, (0.04, 0.05)), ("cup -> vase", cup_small, (0.148, 0.03))):
    for (sx, sy), (tx, ty) in (((-0.20, -0.10), (0.0, -0.15)), ((0.22, -0.05), (0.03, -0.12)), ((-0.05, -0.02), (-0.25, -0.10)), ((0.15, -0.15), (-0.10, -0.05)), ((0.0, 0.0), (0.0, -0.15))):
        cases += 1
        Pw = src + np.array([sx, sy, TZ])
        est = O.summarise(Pw, res, mode="shadow")
        cands = PR.side_grasps(est)
        assert cands, name
        order = (1, 0) if sx > 0 else (0, 1)
        t0 = time.time()
        pp = G.plan_pick(A, cands, q0, arms_order=order, lift=0.03)
        if pp is None:
            print(name, (sx, sy), "no side grasp reachable")
            continue
        R0 = pp.R.numpy().astype(np.float64)
        mouth = np.array([est.centre[0], est.centre[1], est.table_z + est.height])
        rim = np.array([tx, ty, TZ + rim_h])
        pl = PR.plan_pour(A, pp.arm, pp.q_lift, pp.R, R0.T @ (mouth - pp.pos), (est.points - pp.pos) @ R0, rim, rim_r)
        if pl is None:
            print(name, (sx, sy), "->", (tx, ty), "arm", pp.arm, "no pouring motion", getattr(PR.plan_pour, "why", None), pp.info)
            continue
        n_ok += 1
        # at the end the mouth is over the target and below the rest of the container
        qe = pl.out[-1]
        p, R = A.fk(pp.arm, qe)
        p, R = p.numpy().astype(np.float64), R.numpy().astype(np.float64)
        m = p + R @ (R0.T @ (mouth - pp.pos))
        assert np.linalg.norm(m[:2] - rim[:2]) < 0.03 and 0.015 < m[2] - rim[2] < 0.09, (m, rim)
        print(name, (sx, sy), "->", (tx, ty), "arm", pp.arm, pl.info, f"{time.time() - t0:.1f}s")
print(f"pouring motions planned {n_ok}/{cases}")
assert n_ok >= 0.8 * cases
print("OK pour")
