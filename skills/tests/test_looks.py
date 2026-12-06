"""CPU check of the look planners: for a grid of table points, is there a low look, a second look and a top look for the nearer arm, how
long does planning take, and how close does the body come to the table.  python tests/test_looks.py"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(4)
from rdskills import calib  # noqa: E402
from rdskills.cameras import WristRig  # noqa: E402
from rdskills.kin import Arms  # noqa: E402

A = Arms()
rig = WristRig(A)
P, rad = A.body(0, torch.zeros(1, 6))
print("home body min z above table", float((P[..., 2] - rad).min() - calib.TABLE_Z), "cam in tcp", np.round(A.cam_in_tcp[0][:3, 3], 4))
print("clear(home)", A.clear(0, torch.zeros(6)), "clear(q_clear)", A.clear(0, A.q_clear))
rows = []
t00 = time.time()
for x in (0.05, 0.2, 0.35, 0.5):
    for y in (-0.25, -0.1, 0.05, 0.2):
        for arm in (1,):
            tgt = np.array([x, y, calib.TABLE_Z + 0.03])
            t0 = time.time()
            p1 = rig.plan_look(arm, tgt, torch.zeros(6))
            t1 = time.time()
            qn = p1["q"] if p1 else torch.zeros(6)
            p2 = rig.plan_look(arm, tgt, qn, dists=(0.24, 0.3, 0.2), elevs_deg=(50.0, 60.0, 40.0), azims_deg=(60.0, 45.0, 90.0, -45.0, -60.0))
            t2 = time.time()
            p3 = rig.plan_top_look(arm, tgt, qn)
            t3 = time.time()
            def d(p):
                if p is None:
                    return "none"
                B, r = A.body(arm, p["q"])
                return f"e{p['elev']:.0f} a{p['azim']:.0f} d{p['dist']:.2f} minz {float((B[..., 2] - r).min() - calib.TABLE_Z) * 100:.1f}cm pathclear {A.path_clear(arm, torch.zeros(6), p['q'])}"
            print(f"({x:.2f},{y:.2f}) look[{t1 - t0:.2f}s] {d(p1)} | look2[{t2 - t1:.2f}s] {d(p2)} | top[{t3 - t2:.2f}s] {d(p3)}")
print("total", round(time.time() - t00, 1), "s")
