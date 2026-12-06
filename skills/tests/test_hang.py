"""CPU check of the hanging handover's kinematics (rdskills.handover.hang_plan) and of sweeping with a tool taken that way:
  CUDA_VISIBLE_DEVICES= PYTHONPATH=<skills> python tests/test_hang.py
A synthetic brush lies on its side at several places; one hand takes it by the end of its handle and hangs it working part down,
the other takes the handle; then the tool is modelled as laid on the table (tooluse.laid_tool) and a sideways stroke is planned."""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rdskills import calib, grasp as G, handover as HO, objects as O, skills as S, tooluse as TU  # noqa: E402
from rdskills.kin import Arms, hand_rot  # noqa: E402

A = Arms()
res = 0.0025
TZ = calib.TABLE_Z
hx = np.stack(np.meshgrid(np.arange(0.0, 0.15, res), np.arange(-0.01, 0.01, res), np.arange(-0.01, 0.01, res), indexing="ij"), -1).reshape(-1, 3)
hd = np.stack(np.meshgrid(np.arange(0.15, 0.235, res), np.arange(-0.01, 0.045, res), np.arange(-0.012, 0.012, res), indexing="ij"), -1).reshape(-1, 3)
brush = np.concatenate((hx, hd))  # handle along +x, bristles to +y, lying on its side
q0 = torch.zeros(2, 6)
n_ok, n_sweep, cases = 0, 0, 0
for giver in (0, 1):
    sx = -1.0 if giver == 0 else 1.0
    for (x0, y0) in ((sx * 0.30, -0.15), (sx * 0.20, -0.05), (sx * 0.10, -0.20), (sx * 0.35, 0.02)):
        for yaw_deg in (0.0, 60.0, 135.0, 210.0, 300.0):
            cases += 1
            yaw = math.radians(yaw_deg)
            Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
            Pw = brush @ Rz.T + np.array([x0, y0, TZ + 0.012])
            est = O.summarise(Pw, res, mode="shadow")
            origin = np.array([est.centre[0], est.centre[1], est.table_z])
            lying = TU.analyse(est.points - origin)
            assert lying is not None, (x0, y0, yaw_deg)
            assert lying.axis @ Rz[:, 0] > 0.9 and lying.down @ Rz[:, 1] > 0.9, (np.round(lying.axis, 2), np.round(lying.down, 2))
            junction = lying.spine - lying.axis * (0.5 * lying.row)
            # held by the end of the handle, the working part hanging down (what the receiver needs: a pendulum, not an inverted one)
            at = junction - lying.handle_axis * (lying.info["handle_cm"] / 100.0 - 0.025)
            ang = yaw + math.pi / 2  # closing axis across the handle (the other way round gives the same hanging pose)
            R = hand_rot(ang, 0.0)
            pos = np.array([at[0] + origin[0], at[1] + origin[1], TZ + 0.012 + calib.TIP - 0.01])
            pl = HO.hang_plan(A, giver, R, lying.axis, lying.down, q0, head_up=False, cam_up=True)
            if pl is None:
                print("no hanging plan", giver, (x0, y0), yaw_deg)
                continue
            n_ok += 1
            g = G.Grasp(pos, ang, 0.03, 0.02, 0.0, 0.01)
            held = S.Held(giver, G.PickPlan(giver, g, R, pos, pos, pos, torch.zeros(6), torch.zeros(6), torch.zeros(6), 0.0, 0.0), est, 0.2, 1)
            P = pl["tcp"] + HO.shape_in_hand(held) @ pl["R"].T
            assert P[:, 2].min() > TZ + 0.03, "the hanging brush would touch the table"
            band = P[np.abs(P[:, 2] - pl["p_take"][2]) < 0.012]
            assert len(band) > 12 and np.linalg.norm(band[:, :2].mean(0) - pl["tcp"][:2]) < 0.02, "the handle is not below the giver's fingers"
            head = P[P[:, 2] < P[:, 2].min() + 0.03]
            assert head[:, 2].max() < pl["p_take"][2] - 0.02, "the working part is not below the receiver's fingers"
            r = 1 - giver
            Rr = torch.tensor(pl["R_take"], dtype=torch.float32)
            est_r = O.summarise(P, res, source="in hand", seen=1.0, table_z=float(P[:, 2].min()) - 0.5 * res, mode="shadow")
            gr = G.Grasp(pl["p_take"], 0.0, 0.04, 0.02, 0.0, 0.2)
            recv = S.Held(r, G.PickPlan(r, gr, Rr, pl["p_take"], pl["p_take"], pl["p_take"], pl["q_take"], pl["q_pre"], pl["q_take"], 0.0, 0.0), est_r, 0.2, 1)
            laid = TU.laid_tool(recv, pl["towards"])
            assert laid is not None
            tool, R_v, ell = laid
            # laid down under a hand that points straight down: the working side along the fingers (x), the working part behind the
            # hand on the side opposite to where the working side pointed while it hung
            assert tool.down[0] > 0.9 and abs(R_v[2, 0] + 1.0) < 1e-6, (np.round(tool.down, 2), np.round(R_v[:, 0], 2))
            e_w = R_v @ tool.edge
            assert e_w[:2] @ pl["towards"][:2] < -0.03 and -0.08 < e_w[2] < -0.02, np.round(e_w, 3)
            sgn = 1.0 if r == 1 else -1.0
            sp = TU.plan_sweep_laid(A, r, pl["q_take"], tool, R_v, pl["towards"], ell, np.array([sgn * 0.22, -0.20]), np.array([-sgn * 0.03, -0.20]))
            why_s = getattr(TU.plan_sweep_laid, "why", None)
            rest = TU.plan_sweep_laid(A, r, pl["q_take"], tool, R_v, pl["towards"], ell, np.array([sgn * 0.34, -0.18]), np.array([sgn * 0.34, -0.18]), up=False)
            n_sweep += sp is not None and rest is not None
            if cases <= 3 or sp is None or rest is None:
                print("giver", giver, (x0, y0), yaw_deg, "room", round(pl["room"], 3), "towards", np.round(pl["towards"][:2], 2), "ell", round(ell, 3),
                      "sweep", None if sp is None else sp.info, why_s, None if rest is None else "rest ok", getattr(TU.plan_sweep_laid, "why", None), "edge", np.round(e_w, 3))
print(f"hanging handover plans (working part down) {n_ok}/{cases}; laid sideways sweep + rest planned {n_sweep}/{n_ok}")
assert n_ok >= 0.9 * cases and n_sweep >= 0.8 * n_ok
print("OK hang")
