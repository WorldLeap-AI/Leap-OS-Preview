"""Grasps and moves for thin flat pieces lying on the table (a numeral, a letter, a thin block): where two fingers meet the outline
squarely, the planar motion that puts a piece upright on a spot, and a hand-off spot on the table when one hand cannot do both ends.
Everything from the piece's metric outline (planar.Raster from a top-down wrist look); the moves themselves are planned by
flat.plan_move(..., cands=...).

  flat_grasps(raster, up_deg, others=(), grip_z=0.003)   top grasps by how squarely the fingers meet the outline: over all closing headings
                        (5 deg) and offsets (2 mm), the contact at each end = the outline's farthest point along the closing direction
                        inside the finger pad's width, its length = the millimetres within 1.5 mm of that point (a straight edge square to
                        the closing direction: long; a slanted or round edge: a point). The fingers must not land on the piece or on
                        `others`. Cost = -contact length + distance of the grasp point from the centroid.
  grasps_along(est, up_heading)     top grasps closing along the piece's up axis (the older rule; the port falls back to it when
                                    flat_grasps finds nothing)
  box_centre, place_T, moved_raster   where a piece 'sits'; the planar motion that turns it upright onto a spot; its outline afterwards
  free_spots(taken_xy)              table spots between the hands, clear of everything given: where one hand puts a piece down for the other
  wrap(a)                           angle to [-pi, pi)

Why not grasp_search.grasps: it only asks whether there is material inside the pad's width, not which way the contact edge faces. A thin
(1.4 cm) flat piece has little friction; fingers that meet a slanted or round edge push it away or let it turn between them.

Merged 2026-11-11 from acct2-arrange_largest_number's `_arrange_largest_number_move.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: the frozen V1R on new layouts: standard 40/40 episodes (s101 0-9, s102 0-9,
s103 0-19), 212 grasps with no miss, slip or drop in transport; cluttered mode 20 episodes, 103 grasps, 1 failure. Before it (closing
along the numeral's up axis only) the same s101 layouts had 2 misses, 1 slip in transport and 1 piece that turned 90 deg when put down.
"""

from __future__ import annotations

import math

import numpy as np

from . import calib, flat, grasp as G, planar as PL

TZ = calib.TABLE_Z


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def grasps_along(est, up_heading, n=8):
    """Top grasps whose closing axis runs along the numeral's up axis (heading up_heading, rad from +x): the fingers close on the top
    and the foot of the numeral. Closing across its width turns or drops tiles like 2, 3, 5, 7 (an earlier mesh-based expert's note)."""
    cands = flat.grasps_aligned(est, up_heading, n=2 * n)
    keep = [g for g in cands if abs(math.sin(g.ang - up_heading)) < math.sin(math.radians(2.0))]
    return (keep or cands)[: 2 * n]


PAD_HALF = 0.008  # half width of a finger pad across the closing axis (gripper geometry, as grasp_search)
FINGER_T = 0.012  # finger thickness along the closing axis
CLEAR = 0.007  # free space each side when the open fingers come down


def flat_grasps(raster, up_deg, others=(), grip_z=0.003, n=8, other_r=0.03):
    """Top grasps for a flat tile from its outline alone, by how squarely the two fingers meet it: for closing lines over all
    headings (5 deg) and offsets (2 mm) near the centroid, the two contacts are the outline's extremes along the line inside the pad's
    width; each contact counts the millimetres of pad width over which the edge lies within 1.5 mm of that extreme (a straight edge
    square to the closing axis: long; a slanted or round edge: a point). A slanted contact pushes a thin tile sideways and it squirts out
    of the closing fingers (held-out: a 4 closed on its pointed top, an 8 on its round ends). Fingers must come down clear of the
    material and of other tiles (others: their centres, discs of other_r). -> [grasp.Grasp] best first."""
    P = raster.points()
    if len(P) < 30:
        return []
    step = max(1, int(round(0.001 / raster.res)))
    P = P[:: step * step] if len(P) > 4000 else P
    c = P.mean(0)
    up_h = math.radians(90.0 + up_deg)
    others = [np.asarray(o, dtype=np.float64) for o in others]
    out = []
    for phi in np.radians(np.arange(0.0, 180.0, 5.0)):
        u = np.array([math.cos(phi), math.sin(phi)])
        v = np.array([-math.sin(phi), math.cos(phi)])
        pu, pv = (P - c) @ u, (P - c) @ v
        for d in np.arange(-0.02, 0.0201, 0.002):
            band = np.abs(pv - d) < PAD_HALF
            if band.sum() < 15:
                continue
            col = np.abs(pv - d) < PAD_HALF + 0.005
            bu, bv = pu[band], pv[band]
            hi, lo = float(bu.max()), float(bu.min())
            if float(pu[col].max()) > hi + 0.002 or float(pu[col].min()) < lo - 0.002:  # material under a finger as it comes down
                continue
            half = 0.5 * (hi - lo) + CLEAR
            if half > 0.5 * calib.OPEN_GAP - 0.001:
                continue
            sl = np.floor((bv - d + PAD_HALF) / 0.001).astype(int)
            c_hi = c_lo = 0
            for k in np.unique(sl):
                m = sl == k
                c_hi += float(bu[m].max()) > hi - 0.0015
                c_lo += float(bu[m].min()) < lo + 0.0015
            mid = c + u * 0.5 * (hi + lo) + v * d
            fingers = [mid + u * (half + 0.5 * FINGER_T), mid - u * (half + 0.5 * FINGER_T)]
            if any(np.linalg.norm(f - o) < other_r for f in fingers for o in others):
                continue
            q = min(c_hi, c_lo)
            cost = -0.05 * q - 0.01 * (c_hi + c_lo) + 10.0 * float(np.linalg.norm(mid - c)) + 0.15 * abs(math.sin(phi - up_h))  # off-centre: turns in the fingers
            out.append((cost, mid, phi, half, hi - lo, q, c_hi, c_lo))
    out.sort(key=lambda r: r[0])
    keep = []
    for r in out:
        if any(np.linalg.norm(r[1] - k[1]) < 0.004 and abs(math.sin(r[2] - k[2])) < math.sin(math.radians(10)) for k in keep):
            continue
        keep.append(r)
        if len(keep) >= n:
            break
    gs = []
    for cost, mid, phi, half, cw, q, c_hi, c_lo in keep:
        gs.append(G.Grasp(np.array([mid[0], mid[1], TZ + grip_z + G.TIP]), float(phi), float(half), float(cw), float(cost), float(grip_z),
                          False, "flat", info={"contact_mm": [int(c_lo), int(c_hi)]}))
    return gs


def box_centre(raster, up_deg):
    """Centre of the tile's box in its own upright frame (its up = heading up_deg, ccw from +y), in env xy: where a tile 'sits'."""
    P = raster.points()
    if len(P) < 10:
        return raster.centroid()
    c = P.mean(0)
    a = math.radians(up_deg)
    R = flat.rot2(-a)  # world -> upright frame
    L = (P - c) @ R.T
    mid = 0.5 * (L.min(0) + L.max(0))
    return c + flat.rot2(a) @ mid


def place_T(raster, up_deg, pad_xy, symmetric=False):
    """The planar motion (planar.register convention) that turns the tile upright (its up to +y) and puts its box centre on pad_xy.
    symmetric: the numeral reads the same turned half a turn (0), so the shorter of the two turns is taken."""
    th = wrap(-math.radians(up_deg))
    if symmetric and abs(wrap(th + math.pi)) < abs(th):
        th = wrap(th + math.pi)
    c = box_centre(raster, up_deg)
    return {"theta": th, "t": np.asarray(pad_xy, dtype=np.float64) - c, "c": c, "centre": np.asarray(pad_xy, dtype=np.float64), "iou": 1.0}


def moved_raster(raster, T):
    """The tile's outline after the planar motion T (where it will lie)."""
    return PL.move_raster(raster, T)


def free_spots(taken_xy, clear=0.075, xs=(0.0, -0.04, 0.04, -0.08, 0.08), ys=(-0.20, -0.16, -0.24, -0.12, -0.28)):
    """Table spots between the hands (nearest the middle first) at least `clear` from everything in taken_xy [(x, y)]: where one hand
    can put a tile down for the other one."""
    T = np.asarray(taken_xy, dtype=np.float64).reshape(-1, 2)
    out = []
    for y in ys:
        for x in xs:
            p = np.array([x, y])
            if len(T) == 0 or float(np.min(np.linalg.norm(T - p, axis=1))) >= clear:
                out.append(p)
    out.sort(key=lambda p: abs(p[0]) + 0.5 * abs(p[1] + 0.2))
    return out
