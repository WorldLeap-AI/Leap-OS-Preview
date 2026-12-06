"""Top grasps with a chosen closing direction (store_tools_in_toolbox).

The library's search (grasp_search.grasps) tries closing directions 10 deg apart and then keeps, of the candidates at one place whose
directions are less than 15 deg apart, only the cheapest. The direction square to a handle is often the one that is dropped, and flat
finger pads that close askew turn the thing in the hand (skills.flush_turn). This module runs the same search for chosen directions
only: `lines` is a copy of the inner loop of grasp_search.grasps with the list of directions as an argument; the gripper's
dimensions and the helper functions are the library's own.
"""

import math

import numpy as np

from .. import grasp as G
from .. import grasp_search as GS


def lines(P, com, phis, max_n=12):
    """Top-down grasp candidates for points P (resting frame, z above the table) with the closing axis at the angles `phis` only.
    Rows as grasp_search.grasps: (gx, gy, phi, tip_z, open_half, contact_w, depth, cost), cheapest first, one per place."""
    rows = []
    for phi in phis:
        u = np.array([math.cos(phi), math.sin(phi)])
        v = np.array([-math.sin(phi), math.cos(phi)])
        pu, pv = P[:, :2] @ u, P[:, :2] @ v
        cv = float(com[:2] @ v)
        ds = cv + 0.004 * np.arange(-80, 81)
        for d in ds[(ds > pv.min() + 0.003) & (ds < pv.max() - 0.003)]:
            pad = np.abs(pv - d) < GS.PAD_HALF
            if pad.sum() < 20:
                continue
            col = np.abs(pv - d) < GS.FINGER_HALF
            beam = np.abs(pv - d) < GS.BEAM_HALF_V
            ztop = float(P[pad, 2].max())
            for depth in (0.012, 0.018, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.07):
                zt = max(GS.TIP_MIN if ztop > 0.009 else GS.TIP_MIN_THIN, ztop - depth)
                zone = pad & (P[:, 2] >= zt) & (P[:, 2] <= zt + GS.PAD_H)
                if zone.sum() < 10:
                    continue
                a = col & (P[:, 2] >= zt) & (P[:, 2] <= zt + GS.FINGER_LEN)
                au = pu[a]
                hit_beam = beam & (P[:, 2] > zt + GS.FINGER_LEN)
                merged = []
                for r in GS.runs(pu[zone]):
                    if merged:
                        gap = pad & (pu > merged[-1][1]) & (pu < r[0])
                        if (gap & (P[:, 2] > zt + GS.PAD_H)).any() and (gap & (P[:, 2] < zt)).any():
                            merged[-1] = (merged[-1][0], r[1])
                            continue
                    merged.append(r)
                for glo, ghi in merged:
                    cu = 0.5 * (glo + ghi)
                    half, clear = GS.open_half(au - cu, 0.5 * (ghi - glo))
                    if half is None:
                        continue
                    if (hit_beam & (np.abs(pu - cu) < GS.BEAM_HALF_U)).any():
                        continue
                    g = zone & (pu > glo - 1e-6) & (pu < ghi + 1e-6)
                    if g.sum() < 10:
                        continue
                    cdepth = min(GS.PAD_H, float(P[g, 2].max()) - zt)
                    below = pad & (P[:, 2] < zt) & (P[:, 2] > zt - GS.TAPER_DZ) & (pu > glo - 0.03) & (pu < ghi + 0.03)
                    taper = 0.0
                    if below.sum() >= 5:
                        taper = max(0.0, float(pu[below].max()) - ghi) + max(0.0, glo - float(pu[below].min()))
                    if taper > GS.TAPER_MAX:
                        continue
                    cost = (12.0 * abs(cv - d) + 3.0 * abs(float(com[:2] @ u) - cu) - 2.0 * cdepth - 0.5 * (GS.OPEN_GAP / 2 - half)
                            + 0.3 * max(0.0, ztop - zt - GS.PAD_H) + GS.TAPER_W * taper + 6.0 * max(0.0, GS.CLEAR - clear)
                            + (0.02 if ghi - glo < 0.004 else 0.0))
                    gxy = cu * u + d * v
                    rows.append((float(gxy[0]), float(gxy[1]), float(phi), zt, half, ghi - glo, cdepth, cost))
    rows.sort(key=lambda r: r[-1])
    out = []
    for r in rows:  # one per place and direction
        if any(abs(r[0] - o[0]) < 0.003 and abs(r[1] - o[1]) < 0.003 and abs((r[2] - o[2] + math.pi / 2) % math.pi - math.pi / 2) < math.radians(5) for o in out):
            continue
        out.append(r)
        if len(out) >= max_n:
            break
    return out


def square_grasps(est, axis_yaw, aim=None, max_n=12, max_points=12000, seed=0, turns=(0.5 * math.pi,)):
    """Top grasps of a perceived shape whose closing axis is square to the heading `axis_yaw` (turns: the closing axis's angles from
    that heading; (pi/2,) = square to it, (0, pi/2) = along either side of a compact outline), near `aim` (env frame; default: the
    centroid). -> [grasp.Grasp], cheapest first (the search's own cost)."""
    L = est.local()
    if len(L) > max_points:
        L = L[np.random.default_rng(seed).choice(len(L), max_points, replace=False)]
    com = L.mean(0) if aim is None else np.asarray(aim, dtype=np.float64) - np.array([est.centre[0], est.centre[1], est.table_z])
    yaw0 = float(axis_yaw)
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    Rz = np.array([[c0, s0], [-s0, c0]])
    L = np.concatenate((L[:, :2] @ Rz.T, L[:, 2:]), 1)
    com = np.concatenate((Rz @ com[:2], com[2:]))
    cx, cy = est.centre
    out = []
    for gx, gy, phi, zt, half, cw, depth, cost in lines(L, com, tuple(turns), max_n=max_n):
        x, y = cx + c0 * gx - s0 * gy, cy + s0 * gx + c0 * gy
        out.append(G.Grasp(np.array([x, y, est.table_z + zt + GS.TIP]), float(phi) + yaw0, float(half), float(cw), float(cost), float(zt), False, "top"))
    return out
