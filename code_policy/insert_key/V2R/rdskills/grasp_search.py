"""Generic two-finger grasp search on a point set (no mesh needed): top-down grasps on lines near the centre of mass and level side
grasps, ported verbatim from general_pickup V1 (tools/gp_export_objects.py), which ran it on mesh samples. Here it runs on a visual
hull (mfskills.hull). Constants are gripper geometry (robot calibration). Points: z = 0 at the table top, x/y about the object."""

import math

import numpy as np

TIP = 0.0126  # fingertip below the TCP
PAD_HALF = 0.008  # half width of the pad across the closing axis (5.5 mm at the tip, 11 mm 1 cm up)
FINGER_HALF = 0.013  # half width of the finger column for the clearance check
PAD_H = 0.022  # contact zone above the fingertip
FINGER_LEN = 0.085  # fingertip to cross beam
OPEN_GAP = 0.089  # fingertip gap at full opening
CLEAR = 0.007  # free space each side when the open fingers come down
BEAM_HALF_U, BEAM_HALF_V = 0.09, 0.03
FT = 0.012  # finger thickness along the closing axis
TIP_MIN = 0.002  # fingertips at least this high above the table
TIP_MIN_THIN = 0.0008  # under 9 mm thin (bottle opener 4.4 mm: missed with the tips 2 mm up)
TAPER_DZ, TAPER_MAX, TAPER_W = 0.025, 0.006, 15.0  # material up to 2.5 cm below the pads sticking out past the contact run: at most
# 6 mm in all, 1.5 mm costs as much as the closing line 2 mm off the centre of mass
SIDE_MIN_H, SIDE_ZMIN = 0.07, 0.035  # side grasps for objects at least 7 cm tall, pads at least 3.5 cm up (palm 3 cm below them)
CLEAR_MIN = 0.004  # free space each side may go down to this (penalised below CLEAR): head-camera fits are within 1-3 mm


def runs(x, gap=0.005):
    """Runs of values x (1-D) with gaps under `gap` merged -> [(lo, hi)]."""
    x = np.sort(x)
    cut = np.nonzero(np.diff(x) > gap)[0]
    starts = np.concatenate(([0], cut + 1))
    ends = np.concatenate((cut, [len(x) - 1]))
    return [(float(x[a]), float(x[b])) for a, b in zip(starts, ends) if b - a >= 3]


def open_half(au, w2):
    """Finger opening (half gap) for material at offsets au (finger-column points above the fingertips, relative to the grasp centre)
    around a run of half width w2: the smallest one with CLEAR to the material inside each finger, else the one with the most
    clearance >= CLEAR_MIN; no material in a finger's body. -> (half, clearance) or (None, 0)."""
    best = None
    for h in np.arange(w2 + CLEAR_MIN, OPEN_GAP / 2 + 1e-9, 0.001):
        if ((au > h - 1e-4) & (au < h + FT + CLEAR_MIN)).any() or ((au < -h + 1e-4) & (au > -h - FT - CLEAR_MIN)).any():
            continue
        inp, inn = au[(au >= 0) & (au < h)], au[(au < 0) & (au > -h)]
        c = min(h - (float(inp.max()) if len(inp) else 0.0), h + (float(inn.min()) if len(inn) else 0.0))
        if c < CLEAR_MIN:
            continue
        if c >= CLEAR:
            return float(h), float(c)
        if best is None or c > best[1]:
            best = (float(h), float(c))
    return best if best is not None else (None, 0.0)


def grasps(P, com, max_n=40):
    """Top-down grasp candidates for points P (resting frame, z above the table). Returns rows
    (gx, gy, phi, tip_z, open_half, contact_w, depth, cost): the TCP goes to (gx, gy, tip_z + TIP), the closing axis at angle phi."""
    rows = []
    for phi in np.radians(np.arange(0, 180, 10)):
        u = np.array([math.cos(phi), math.sin(phi)])
        v = np.array([-math.sin(phi), math.cos(phi)])
        pu, pv = P[:, :2] @ u, P[:, :2] @ v
        cv = float(com[:2] @ v)
        ds = cv + 0.004 * np.arange(-80, 81)
        for d in ds[(ds > pv.min() + 0.003) & (ds < pv.max() - 0.003)]:  # lines on a grid through the centre of mass
            pad = np.abs(pv - d) < PAD_HALF
            if pad.sum() < 20:
                continue
            col = np.abs(pv - d) < FINGER_HALF
            beam = np.abs(pv - d) < BEAM_HALF_V
            ztop = float(P[pad, 2].max())
            for depth in (0.012, 0.018, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.07):
                # one finger each side of a run of material in the pad zone (the whole slab, a wall of a cup, a handle), coming down open
                # with nothing of the object in the finger columns over the finger length
                zt = max(TIP_MIN if ztop > 0.009 else TIP_MIN_THIN, ztop - depth)
                zone = pad & (P[:, 2] >= zt) & (P[:, 2] <= zt + PAD_H)
                if zone.sum() < 10:
                    continue
                a = col & (P[:, 2] >= zt) & (P[:, 2] <= zt + FINGER_LEN)
                au = pu[a]
                hit_beam = beam & (P[:, 2] > zt + FINGER_LEN)
                rs = runs(pu[zone])
                merged = []
                for r in rs:  # two runs with material above and below the gap between them are the two walls of a closed body: one run
                    if merged:
                        gap = pad & (pu > merged[-1][1]) & (pu < r[0])
                        if (gap & (P[:, 2] > zt + PAD_H)).any() and (gap & (P[:, 2] < zt)).any():
                            merged[-1] = (merged[-1][0], r[1])
                            continue
                    merged.append(r)
                for glo, ghi in merged:
                    cu = 0.5 * (glo + ghi)
                    half, clear = open_half(au - cu, 0.5 * (ghi - glo))
                    if half is None:
                        continue
                    if (hit_beam & (np.abs(pu - cu) < BEAM_HALF_U)).any():
                        continue
                    g = zone & (pu > glo - 1e-6) & (pu < ghi + 1e-6)
                    if g.sum() < 10:
                        continue
                    cdepth = min(PAD_H, float(P[g, 2].max()) - zt)
                    # taper: material just below the contact zone sticking out further than the zone (the far side of a lying can, a car's
                    # body under its roof): the fingers squeeze it downwards and slide up off it when lifting (truth1: can, car, cactus)
                    below = pad & (P[:, 2] < zt) & (P[:, 2] > zt - TAPER_DZ) & (pu > glo - 0.03) & (pu < ghi + 0.03)
                    taper = 0.0
                    if below.sum() >= 5:
                        taper = max(0.0, float(pu[below].max()) - ghi) + max(0.0, glo - float(pu[below].min()))
                    if taper > TAPER_MAX:
                        continue
                    cost = (12.0 * abs(cv - d) + 3.0 * abs(float(com[:2] @ u) - cu) - 2.0 * cdepth - 0.5 * (OPEN_GAP / 2 - half)
                            + 0.3 * max(0.0, ztop - zt - PAD_H) + TAPER_W * taper + 6.0 * max(0.0, CLEAR - clear)
                            + (0.02 if ghi - glo < 0.004 else 0.0))
                    gxy = cu * u + d * v
                    rows.append((float(gxy[0]), float(gxy[1]), float(phi), zt, half, ghi - glo, cdepth, cost, taper))
    rows = [r[:-1] for r in rows]
    rows.sort(key=lambda r: r[-1])
    out = []
    for r in rows:  # keep a spread of lines: skip near-duplicates
        if any(abs(r[0] - o[0]) < 0.006 and abs(r[1] - o[1]) < 0.006 and abs((r[2] - o[2] + math.pi / 2) % math.pi - math.pi / 2) < math.radians(15) for o in out):
            continue
        out.append(r)
        if len(out) >= max_n:
            break
    return np.array(out, dtype=np.float64).reshape(-1, 8)


def side_grasps(P, com, max_n=24):
    """Side grasps, hand level: approach a = (cos psi, sin psi, 0), closing axis u = (-sin psi, cos psi, 0), pads centred at height zc.
    Rows (cx, cy, psi, zc, open_half, contact_w, tip_a, cost): the TCP goes to (cx, cy, zc) (pad centre, = TCP), fingertips at tip_a along a.
    The open fingers and the palm sweep in along +a from the robot's side: nothing of the object may be in their path behind the tips."""
    rows = []
    zmax = float(P[:, 2].max())
    if zmax < SIDE_MIN_H:
        return np.zeros((0, 8))
    for psi in np.radians(np.arange(0, 360, 20)):
        a = np.array([math.cos(psi), math.sin(psi)])
        u = np.array([-math.sin(psi), math.cos(psi)])
        pa, pu, pz = P[:, :2] @ a, P[:, :2] @ u, P[:, 2]
        ca, cuu = float(com[:2] @ a), float(com[:2] @ u)
        for zc in np.arange(SIDE_ZMIN, zmax - 0.012 + 1e-9, 0.01):
            band = np.abs(pz - zc) < PAD_HALF
            colz = np.abs(pz - zc) < FINGER_HALF
            if band.sum() < 20:
                continue
            for da in (-0.01, 0.0, 0.01):
                tip = ca + 0.5 * PAD_H + da  # pads centred on the centre of mass along the approach (+-1 cm)
                zone = band & (pa >= tip - PAD_H) & (pa <= tip)
                if zone.sum() < 10:
                    continue
                path = colz & (pa < tip)  # what the fingers pass on the way in
                rs = runs(pu[zone])
                merged = []
                for r in rs:  # walls of a closed body: material before and beyond the gap along the approach
                    if merged:
                        gap = band & (pu > merged[-1][1]) & (pu < r[0])
                        if (gap & (pa < tip - PAD_H)).any() and (gap & (pa > tip)).any():
                            merged[-1] = (merged[-1][0], r[1])
                            continue
                    merged.append(r)
                for glo, ghi in merged:
                    cu = 0.5 * (glo + ghi)
                    half, clear = open_half(pu[path] - cu, 0.5 * (ghi - glo))
                    if half is None:
                        continue
                    beam = (np.abs(pz - zc) < BEAM_HALF_V) & (pa < tip - FINGER_LEN) & (np.abs(pu - cu) < BEAM_HALF_U)
                    if beam.any():
                        continue
                    cost = (12.0 * abs(0.5 * PAD_H - (tip - ca)) + 3.0 * abs(cuu - cu) - 0.5 * (OPEN_GAP / 2 - half) + 6.0 * max(0.0, CLEAR - clear)
                            + 0.1 * max(0.0, zc - 0.06) + (0.02 if ghi - glo < 0.004 else 0.0))
                    c = (tip - TIP) * a + cu * u
                    rows.append((float(c[0]), float(c[1]), float(psi), float(zc), half, ghi - glo, float(tip), cost))
    rows.sort(key=lambda r: r[-1])
    out = []
    for r in rows:
        if any(abs(r[2] - o[2]) < math.radians(25) and abs(r[3] - o[3]) < 0.015 for o in out):
            continue
        out.append(r)
        if len(out) >= max_n:
            break
    return np.array(out, dtype=np.float64).reshape(-1, 8)
