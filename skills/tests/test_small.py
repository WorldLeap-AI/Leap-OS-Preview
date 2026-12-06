"""CPU checks of small library pieces: Arms.body(half), Arms.gap, grasp.candidates(axis_yaw, aim), round_top_grasps, handover.free_points.
python tests/test_small.py"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(2)
from rdskills import calib, grasp as G, handover as HO, objects as O  # noqa: E402
from rdskills.kin import Arms  # noqa: E402

A = Arms()
q = torch.zeros(6)
P0, r0 = A.body(0, q)
P1, r1 = A.body(0, q, half=0.012)
w0 = float((P0[0, 0] - P0[0, 1]).norm())
w1 = float((P1[0, 0] - P1[0, 1]).norm())
assert abs(w0 - calib.OPEN_GAP) < 1e-4 and abs(w1 - (0.024 + calib.FINGER_THICK)) < 1e-4, (w0, w1)
g = A.gap(q, q)
gb = A.gap(torch.zeros(3, 6), torch.zeros(3, 6))
assert isinstance(g, float) and gb.shape == (3,) and abs(float(gb[0]) - g) < 1e-6
print("body/gap ok: finger span", round(w0, 4), "->", round(w1, 4), "home gap", round(g, 3))

# a box 12 x 3 x 3 cm turned by 23 deg: with axis_yaw the best top grasp closes square across it
res = 0.0025
xs, ys, zs = np.arange(-0.06, 0.06, res), np.arange(-0.015, 0.015, res), np.arange(0.0, 0.03, res)
B = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
yaw = math.radians(23.0)
Rz = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
Pw = np.concatenate((B[:, :2] @ Rz.T + np.array([0.2, -0.1]), B[:, 2:] + calib.TABLE_Z), 1)
est = O.summarise(Pw, res, mode="shadow")
off = lambda c: abs((c[0].ang - (yaw + math.pi / 2) + math.pi / 2) % math.pi - math.pi / 2)  # noqa: E731
c_a, c_b = G.candidates(est, side=False), G.candidates(est, side=False, axis_yaw=est.yaw)
print("box yaw", round(math.degrees(est.yaw), 1), "closing-axis error deg: grid", round(math.degrees(off(c_a)), 1), "aligned", round(math.degrees(off(c_b)), 1))
assert math.degrees(off(c_b)) < 1.0
aim = Pw.mean(0) + np.array([0.04 * math.cos(yaw), 0.04 * math.sin(yaw), 0.0])
c_c = G.candidates(est, side=False, axis_yaw=est.yaw, aim=aim)
print("aimed grasp is", round(1000 * float(np.linalg.norm(c_c[0].pos[:2] - aim[:2])), 1), "mm from the aim point")
assert np.linalg.norm(c_c[0].pos[:2] - aim[:2]) < 0.012
# free points on a 25 cm stick held 4 cm from one end
S_ = np.stack(np.meshgrid(np.arange(-0.04, 0.21, res), np.arange(-0.01, 0.01, res), np.arange(-0.01, 0.01, res), indexing="ij"), -1).reshape(-1, 3)
fp = HO.free_points(S_[:, [2, 1, 0]])  # the stick along the hand's z axis
print("free points", [(np.round(p, 3).tolist(), round(r, 3)) for p, r in fp])
assert len(fp) == 1 and fp[0][0][2] > 0.07
rt = G.round_top_grasps(est)
assert len(rt) == 9 and abs(rt[0].ang - math.pi / 2) < 1e-6 and abs(rt[0].zt - 0.45 * est.height) < 1e-6 and len(rt[0].tilts) == 3
print("OK")

# a brush: handle 12 cm x 2 cm, head 13 cm with bristles 4.5 cm to one side, held 3 cm from the handle's end
from rdskills import tooluse as TU  # noqa: E402

hx = np.stack(np.meshgrid(np.arange(0.0, 0.12, res), np.arange(-0.01, 0.01, res), np.arange(-0.01, 0.01, res), indexing="ij"), -1).reshape(-1, 3)
hd = np.stack(np.meshgrid(np.arange(0.12, 0.25, res), np.arange(-0.01, 0.055, res), np.arange(-0.012, 0.012, res), indexing="ij"), -1).reshape(-1, 3)
brush = np.concatenate((hx, hd)) - np.array([0.03, 0.0, 0.0])
Rr = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # some hand orientation
tool = TU.analyse(brush @ Rr.T)
print("tool", tool.info, "axis", np.round(Rr.T @ tool.axis, 2), "down", np.round(Rr.T @ tool.down, 2))
assert tool is not None and (Rr.T @ tool.axis)[0] > 0.97 and (Rr.T @ tool.down)[1] > 0.97 and 0.11 < tool.row < 0.14 and 0.045 < tool.reach < 0.06
Rs = TU.tool_rot(tool, (0.0, 1.0))
assert np.allclose(Rs @ tool.down, [0, 0, -1], atol=1e-6) and np.allclose(Rs @ tool.axis, [0, 1, 0], atol=1e-6) and abs(np.linalg.det(Rs) - 1) < 1e-6
# the brush as the second hand holds it after a handover: from above by the back of its head, bristles straight below the hand
#   hand frame: x = approach (down), y = closing (across the head's thickness), z = along the bristle row
hb = np.stack(np.meshgrid(np.arange(-0.01, 0.045, res), np.arange(-0.012, 0.012, res), np.arange(-0.045, 0.045, res), indexing="ij"), -1).reshape(-1, 3)  # head: 5.5 cm tall
hh = np.stack(np.meshgrid(np.arange(-0.01, 0.01, res), np.arange(-0.01, 0.01, res), np.arange(-0.19, -0.045, res), indexing="ij"), -1).reshape(-1, 3)  # handle on along -z
held_tool = TU.analyse(np.concatenate((hb, hh)))
print("tool in the second hand", None if held_tool is None else held_tool.info, "down", None if held_tool is None else np.round(held_tool.down, 2))
n_ok, total = 0, 0
if held_tool is not None:
    for (sx, sy), (ex, ey) in (((0.35, -0.05), (0.05, -0.05)), ((0.30, -0.15), (0.0, -0.15)), ((0.25, 0.05), (-0.05, 0.0)), ((0.30, -0.25), (0.05, -0.2)), ((0.2, 0.1), (0.0, -0.05))):
        pl = TU.plan_sweep(A, 1, torch.zeros(6), held_tool, (sx, sy), (ex, ey))
        total += 1
        n_ok += pl is not None
        print("   sweep", (sx, sy), "->", (ex, ey), pl.info if pl is not None else TU.plan_sweep.why)
print("sweep strokes with IK (tool held from above):", n_ok, "of", total)
print("OK tooluse")

# handover planning (kinematics only): a 25 cm stick picked top-down at 1/3 of its length, left arm -> right arm; and a brush with `down`
from rdskills import skills as S  # noqa: E402
from rdskills.kin import hand_rot  # noqa: E402


def held_of(points_w, grasp_xy, ang, arm, z):
    est = O.summarise(points_w, res, mode="shadow")
    pos = np.array([grasp_xy[0], grasp_xy[1], z])
    g = G.Grasp(pos, ang, 0.03, 0.02, 0.0, 0.01)
    R = hand_rot(ang, 0.0)
    pp = G.PickPlan(arm, g, R, pos, pos, pos, torch.zeros(6), torch.zeros(6), torch.zeros(6), 0.0, 0.0)
    return S.Held(arm, pp, est, 0.2, 1)


stick = np.stack(np.meshgrid(np.arange(-0.08, 0.17, res), np.arange(-0.01, 0.01, res), np.arange(0.0, 0.02, res), indexing="ij"), -1).reshape(-1, 3)
stick_w = stick + np.array([-0.2, -0.1, calib.TABLE_Z])
h = held_of(stick_w, (-0.2, -0.1), math.pi / 2, 0, calib.TABLE_Z + 0.01 + calib.TIP)
import time  # noqa: E402

t0 = time.time()
pl = HO.plan(A, h, torch.zeros(2, 6))
print("handover plan (stick)", None if pl is None else pl.info, f"{time.time() - t0:.1f}s")
assert pl is not None and pl.info["hands_apart"] > 0.06
bw = (brush + np.array([0.03, 0.0, 0.0])) @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) + np.array([-0.3, -0.12, calib.TABLE_Z + 0.012])
h2 = held_of(bw, (-0.3 + 0.10, -0.12), math.pi / 2, 0, calib.TABLE_Z + 0.012 + calib.TIP)  # picked on the handle near the head
tg = TU.analyse(HO.shape_in_hand(h2))
print("brush in the giver's hand: down", np.round(tg.down, 2), "axis", np.round(tg.axis, 2))
t0 = time.time()
pl2 = HO.plan(A, h2, torch.zeros(2, 6), down=tg.down)
print("handover plan (brush, bristles down)", None if pl2 is None else pl2.info, f"{time.time() - t0:.1f}s")
if pl2 is not None:
    Pw = pl2.est.points
    low = Pw[Pw[:, 2] < Pw[:, 2].min() + 0.01]
    print("  lowest part spans (cm)", np.round(100 * np.ptp(low, 0), 1), "receiver grasp kind", pl2.pick.g.kind)
print("OK handover")

# plan_pick with a reach that returns turned placing poses
from rdskills.handover import _rz  # noqa: E402

cands = G.candidates(est, side=False, axis_yaw=est.yaw)
calls = []


def reach2(pos, R):
    calls.append(1)
    return [(np.array([0.0, -0.15, pos[2] + 0.05]), _rz(math.radians(60.0)) @ R), np.array([0.0, -0.15, pos[2] + 0.10])]


pp = G.plan_pick(A, cands, torch.zeros(2, 6), arms_order=(1,), reach=reach2)
pp1 = G.plan_pick(A, cands, torch.zeros(2, 6), arms_order=(1,), reach=lambda pos: [np.array([0.0, -0.15, pos[2] + 0.05])], accept=lambda g, R: R[2, 0] < -0.9)
print("plan_pick with turned reach:", None if pp is None else pp.info["tilt_deg"], "calls", len(calls), "| old-style reach:", None if pp1 is None else pp1.info["tilt_deg"])
assert pp is not None and pp1 is not None and calls
print("OK reach")
