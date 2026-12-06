"""Helpers of scripts/sort_nesting_dolls_by_size.py: put a set of look-alike things of different sizes in a row ordered by size.

Everything comes from the images, the joints and the robot model:
- the set: SAM 3 candidates for the noun (and common-sense synonyms) on the head image; the N candidates whose colour histograms are
  most alike (a nesting set shares its paint) and that all differ in size;
- sizes and positions: the coarse first look (skills.estimate_all: head cone + monocular height), a wrist look (skills.inspect) on each
  one just before it is grasped;
- the row: a search over row positions (y) and offsets (x) on the table the arms reach (a reach grid from batched IK on the robot model),
  keeping things that already stand where the row wants them, ordering the moves so that nothing is put where another thing still
  stands, relay spots when two things block each other or one arm cannot do a move alone;
- grasping tall round things: the hand comes straight down over the top, the fingers close on the part of the hull's width profile
  that does not taper upwards (a neck under a head, a straight waist), with the cross beam above the top;
- two arms: each arm has its own zone of the table (x frontier), a move starts when its zone is free and the things it depends on
  have been moved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import os

import cv2
import numpy as np

from .. import calib, grasp as G, objects as O, skills as S
from ..motion import Grip, JointMove, Line
from . import _sort_nesting_dolls_by_size_reach as RT

TZ = calib.TABLE_Z
TIP = calib.TIP
OPEN_GAP = calib.OPEN_GAP
FINGER_LEN = calib.FINGER_LEN
PAD_H = calib.PAD_H

LOOKS = tuple(x for x in os.environ.get("RDSK_ROW_LOOKS", "low").split(",") if x)  # wrist looks before each grasp
PARALLEL = bool(int(os.environ.get("RDSK_ROW_PARALLEL", "1")))

GAP = 0.035  # free space between neighbours in the row (widest parts): room for a finger and placing error
MIN_PITCH = 0.045  # centre to centre in the row at least (the row must read as ordered with some margin)
STAY_DX, STAY_DY = 0.012, 0.010  # a thing this close to its place in the row is left where it is
CLEAR_PLACE = 0.015  # a thing is not put closer than this to another (edge to edge)
CARRY_CLEAR = 0.015  # carried things pass this high over what they cross
# a visual hull is carved conservatively (masks dilated 1-2 px, 2.5 mm voxels counted whole): its widths come out wider than the thing.
# Held-out against simulator truth (s101, 20 things): +5 to +19 mm, median +9 mm along the best-measured axis; take off a safe part of it
HULL_WIDTH_BIAS = 0.006

# ---------------------------------------------------------------------------------------------------------------- language

SYNONYMS = {  # names SAM 3 knows better for the same things (held-out head images: 'doll' alone finds few of them, 'figurine' all)
    "doll": ("matryoshka doll", "figurine"),
}


def singular(w):
    w = w.lower()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def prompts_for(noun):
    """'nesting dolls' -> ['nesting doll', 'matryoshka doll', 'figurine', 'doll']: the phrase, synonyms of its head noun, the noun."""
    words = str(noun).lower().split()
    if not words:
        return ["object"]
    words[-1] = singular(words[-1])
    out = [" ".join(words)]
    for s in SYNONYMS.get(words[-1], ()):
        if s not in out:
            out.append(s)
    if words[-1] not in out:
        out.append(words[-1])
    return out


# ---------------------------------------------------------------------------------------------------------------- reach (robot model)

RX, RY, RZ = RT.RX, RT.RY, RT.RZ  # reach table (robot model only): _sort_nesting_dolls_by_size_reach.py
_REACH = {}


def reach_grid(arms=None):
    """(2 arms, hand poses, z, y, x) bool: the TCP reaches (x, y, table + z) with the hand pointing down (closing axis along x or y,
    upright or leaning 15 deg either way about it). From the robot model (tasks_dev/sort_nesting_dolls_by_size/make_reach.py)."""
    if "grid" not in _REACH:
        _REACH["grid"] = RT.grid()
    return _REACH["grid"]


def get_grid(ctx):
    return reach_grid()
    yield  # a generator like the other steps (no motion)


def _cell_ok(grid):
    """(2, poses, z, y-1, x-1): all four grid corners of the cell reached (conservative between grid points)."""
    if _REACH.get("cell_src") is not grid:
        _REACH["cell"] = grid[..., :-1, :-1] & grid[..., 1:, :-1] & grid[..., :-1, 1:] & grid[..., 1:, 1:]
        _REACH["cell_src"] = grid
    return _REACH["cell"]


def reach_poses(grid, arm, P, z):
    """For table points P (M, 2): per hand pose of the table, whether `arm` reaches the TCP there at height z above the table. -> (C, M)."""
    P = np.atleast_2d(np.asarray(P, dtype=np.float64))[:, :2]
    c = _cell_ok(grid)[arm]
    if z > RZ[-1] + 1e-9:
        return np.zeros((c.shape[0], len(P)), bool)
    hi = min(int(np.searchsorted(RZ, z - 1e-9)), len(RZ) - 1)
    lo = hi if (z <= RZ[0] or abs(RZ[hi] - z) < 1e-9) else hi - 1
    inside = (P[:, 0] >= RX[0]) & (P[:, 0] <= RX[-1]) & (P[:, 1] >= RY[0]) & (P[:, 1] <= RY[-1])
    xi = np.clip(np.searchsorted(RX, P[:, 0]) - 1, 0, len(RX) - 2)
    yi = np.clip(np.searchsorted(RY, P[:, 1]) - 1, 0, len(RY) - 2)
    return inside[None] & c[:, lo, yi, xi] & c[:, hi, yi, xi]


def reach_mask(grid, arm, P, z):
    """For table points P (M, 2): whether `arm` reaches the TCP there at height z with some hand pose. -> (M,) bool."""
    return reach_poses(grid, arm, P, z).any(0)


def reaches(grid, arm, xy, z):
    return bool(reach_mask(grid, arm, np.asarray(xy, dtype=np.float64)[None, :2], z)[0])


# ---------------------------------------------------------------------------------------------------------------- the things


@dataclass
class Thing:
    k: int
    found: object  # skills.Found (head mask, kept current: re-projected after a move)
    est: object  # objects.Estimate (coarse first, then the wrist-look one), points where the thing stands now
    xy: np.ndarray
    r: float  # half the widest extent of the footprint
    h: float
    size: float  # ordering key
    desc: np.ndarray  # colour histogram of the head mask
    precise: bool = False
    zt: float = 0.0  # fingertip height of its best grasp (0: not known yet)
    scene_i: int | None = None  # its item in ctx.mem['scene'] (kept current too)
    info: dict = field(default_factory=dict)


def descriptor(rgb, mask):
    """Hue-saturation histogram (+ dark and grey shares) of the masked pixels, L1-normalised."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    px = hsv[mask]
    if len(px) < 10:
        return np.full(18 * 3 + 2, 1.0 / (18 * 3 + 2), np.float32)
    dark = px[:, 2] < 45
    grey = (~dark) & (px[:, 1] < 40)
    col = px[(~dark) & (~grey)]
    h = np.zeros((18, 3), np.float32)
    if len(col):
        hi = np.minimum(col[:, 0].astype(int) * 18 // 180, 17)
        si = np.minimum((col[:, 1].astype(int) - 40) * 3 // 216, 2)
        np.add.at(h, (hi, si), 1.0)
    v = np.concatenate((h.ravel(), [dark.sum(), grey.sum()])).astype(np.float32)
    return v / max(1.0, v.sum())


def hist_dist(a, b):
    """Bhattacharyya distance of two normalised histograms (0 = same, 1 = disjoint)."""
    bc = float(np.sum(np.sqrt(np.maximum(a, 0) * np.maximum(b, 0))))
    return math.sqrt(max(0.0, 1.0 - min(1.0, bc)))


def size_key(est):
    """Size for ordering from a coarse estimate: height and widest footprint extent together (log scale)."""
    h = max(0.01, float(est.height))
    w = max(0.008, float(est.size[0]))
    return 0.6 * math.log(h) + 0.4 * math.log(w)


def choose_set(founds, descs, keys, n):
    """Indices of the n candidates that look most alike and all differ in size (a nesting set), weighing the SAM 3 scores."""
    m = len(founds)
    if m <= n:
        return list(range(m)), 0.0
    D = np.array([[hist_dist(descs[i], descs[j]) for j in range(m)] for i in range(m)])
    best = None
    for comb in itertools.combinations(range(m), n):
        pairs = list(itertools.combinations(comb, 2))
        look = float(np.mean([D[i, j] for i, j in pairs]))
        same = sum(1 for i, j in pairs if abs(keys[i] - keys[j]) < 0.05)  # two of the same size: not one nesting set
        val = float(np.mean([founds[i].score for i in comb])) - 2.0 * look - 0.15 * same
        if best is None or val > best[0]:
            best = (val, list(comb))
    return best[1], best[0]


# ---------------------------------------------------------------------------------------------------------------- grasping tall things


def width_profile(est, ang):
    """Width of the hull along the closing axis at heading `ang`, per voxel layer: (heights above the table (L,), widths (L,))."""
    P = est.points
    r = est.res
    hz = P[:, 2] - est.table_z
    s = P[:, :2] @ np.array([math.cos(ang), math.sin(ang)])
    L = max(1, int(math.ceil(max(est.height, r) / r)) + 1)
    idx = np.clip((hz / r).astype(int), 0, L - 1)
    lo, hi = np.full(L, np.inf), np.full(L, -np.inf)
    np.minimum.at(lo, idx, s)
    np.maximum.at(hi, idx, s)
    w = np.where(np.isfinite(lo), np.maximum(hi - lo + r - HULL_WIDTH_BIAS, 0.5 * r), 0.0)
    return (np.arange(L) + 0.5) * r, w


def grasp_height(est, ang, clear=0.008):
    """Fingertip height for a straight-down grasp with the closing axis at `ang`, from the hull's width profile:
    the cross beam stays 1.5 cm over the top; the fingers, opened to the widest part above the tips + `clear` each side, must fit the
    gripper; over the pads (2.2 cm) the body must not get narrower going up (a shoulder or the top of a head: the fingers squeeze the
    thing down and slide off it when lifting), a part right above the pads that is wider (a head over a neck) holds it best; lower is
    steadier and keeps the carry low. If no height fits with `clear`, smaller clearances are tried. -> dict(zt, half, cw, cost, ...) or None."""
    z, w = width_profile(est, ang)
    H = float(est.height)
    if H < 0.02 or len(z) < 4:
        return None
    above = np.maximum.accumulate(w[::-1])[::-1]  # widest at or above each layer
    z_lo = max(0.004, H - (FINGER_LEN - 0.015))
    for cl in (clear, 0.005, 0.003):
        best = None
        for zt in np.arange(z_lo, max(z_lo, H - 0.6 * PAD_H) + 1e-9, 0.004):
            i0 = int(np.searchsorted(z, zt))
            if i0 >= len(z):
                break
            half = 0.5 * float(above[i0]) + cl
            if 2 * half > OPEN_GAP - 0.002:
                continue
            pad = (z >= zt) & (z <= zt + PAD_H)
            if pad.sum() < 3:
                continue
            cw = float(w[pad].max())
            if cw < 0.012:
                continue
            lo = (z >= zt) & (z <= zt + 0.008)
            hi = (z >= zt + PAD_H - 0.008) & (z <= zt + PAD_H)
            w_lo = float(w[lo].mean()) if lo.any() else cw
            w_hi = float(w[hi].mean()) if hi.any() else cw
            narrowing = max(0.0, w_lo - w_hi)  # gets narrower going up over the pads
            top = (z > zt + PAD_H) & (z <= zt + PAD_H + 0.03)
            stopper = max(0.0, float(w[top].max()) - w_hi) if top.any() else 0.0
            cost = 40.0 * max(0.0, narrowing - 0.002) - 10.0 * min(stopper, 0.01) + 0.6 * zt + 2.0 * half
            if best is None or cost < best["cost"]:
                best = {"zt": float(zt), "half": float(half), "cw": cw, "cost": float(cost), "narrowing": round(narrowing, 4), "stopper": round(stopper, 4),
                        "clear": cl}
        if best is not None:
            return best
    return None


HEADINGS = tuple(math.radians(a) for a in (0, 30, -30, 60, -60, 90))


def grasp_cands(est, others, place_xy=None):
    """Straight-down grasps on a tall thing at several closing-axis headings (along x first: the row runs along x, so its fingers
    then come down between neighbours with the row's gap), each at its own height; headings whose fingers would come down on another
    thing (others: [(xy, r, h)]) are dropped. A hull from two views is widest across their diagonals: the heading with the smallest
    measured width is the best measured one (and gets the most clearance). -> [grasp.Grasp] best first."""
    out = []
    c = np.array(est.centre, dtype=np.float64)
    for k, ang in enumerate(HEADINGS):
        gh = grasp_height(est, ang)
        if gh is None:
            continue
        u = np.array([math.cos(ang), math.sin(ang)])
        bad = False
        for sgn in (-1.0, 1.0):
            for at in [c] + ([np.asarray(place_xy, dtype=np.float64)] if place_xy is not None else []):
                f = at + sgn * (gh["half"] + 0.006) * u
                for oxy, orad, oh in others:
                    if oh > gh["zt"] - 0.005 and np.linalg.norm(f - np.asarray(oxy)) < orad + 0.011:
                        bad = True
        if bad:
            continue
        cost = gh["cost"] + 0.02 * min(k, 3)
        g = G.Grasp(np.array([c[0], c[1], est.table_z + gh["zt"] + TIP]), float(ang), gh["half"], gh["cw"], float(cost), gh["zt"], False, "tall",
                    tuple(math.radians(t) for t in (0.0, 10.0, -10.0, 20.0, -20.0)))
        g.info.update(gh)
        out.append(g)
    out.sort(key=lambda g: g.cost)
    return out


def profile_note(est, ang=0.0):
    """The width profile along a heading every 1 cm (mm), for the log."""
    z, w = width_profile(est, ang)
    return [int(round(1000 * float(w[(z >= h) & (z < h + 0.01)].max()))) if ((z >= h) & (z < h + 0.01)).any() else 0 for h in np.arange(0.0, est.height, 0.01)]


# ---------------------------------------------------------------------------------------------------------------- the row plan


@dataclass
class Step:
    i: int  # index in the plan's order of steps
    k: int  # which thing (index into things)
    src: np.ndarray
    dst: np.ndarray
    kind: str  # "place" (to its place in the row) or "stage" (out of the way / a relay between the arms)
    arm: int = -1
    path: list = field(default_factory=list)  # carry waypoints between src and dst
    bottom: float = 0.015  # carry height of the thing's bottom above the table
    deps: tuple = ()


def _pitches(rs):
    return np.array([max(MIN_PITCH, a + b + GAP) for a, b in zip(rs[:-1], rs[1:])])


def _zt_guess(h):
    return float(np.clip(h - 0.055, 0.008, 0.08))


def _seg_height(a, b, k, pos, rs, hs, obstacles):
    """Highest thing within reach of the segment a-b for carrying thing k (its body plus the fingers beside it)."""
    ab = b - a
    L2 = float(ab @ ab)
    rad = rs[k] + 0.012
    h = 0.0
    items = [(pos[j], rs[j], hs[j]) for j in pos if j != k] + [(np.asarray(o, dtype=np.float64), r, oh) for o, r, oh in obstacles]
    for c, r, oh in items:
        f = 0.0 if L2 < 1e-9 else float(np.clip((c - a) @ ab / L2, 0.0, 1.0))
        if np.linalg.norm(a + f * ab - c) < rad + r:
            h = max(h, oh)
    return h


def _samples(wps, step=0.03):
    out = []
    for a, b in zip(wps[:-1], wps[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * (i / n) for i in range(n)]
    out.append(wps[-1])
    return np.array(out)


def move_options(k, p, q, pos, rs, hs, zts, obstacles, grid, arms=(0, 1)):
    """Ways to carry thing k from p to q with the things where `pos` says: straight, two L-shapes, and along a lane in front of or
    behind everything in between, each as low as what it passes over allows; for each arm that reaches the grasp, every point of the
    path at its carry height and the put-down. -> [(cost, arm, waypoints, bottom)] cheapest first."""
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    zt = zts[k]
    paths = [[p, q], [p, np.array([p[0], q[1]]), q], [p, np.array([q[0], p[1]]), q]]
    lo_x, hi_x = min(p[0], q[0]) - 0.08, max(p[0], q[0]) + 0.08
    near = [(pos[j], rs[j]) for j in pos if j != k and lo_x <= pos[j][0] <= hi_x] + [(np.asarray(o), r) for o, r, _ in obstacles if lo_x <= o[0] <= hi_x]
    if near:
        yf = min(c[1] - r for c, r in near) - rs[k] - 0.03
        yb = max(c[1] + r for c, r in near) + rs[k] + 0.03
        for yl in (yf, yb):
            if -0.36 <= yl <= 0.10:
                paths.append([p, np.array([p[0], yl]), np.array([q[0], yl]), q])
    direct = float(np.linalg.norm(q - p))
    out = []
    for wps in paths:
        h = max([_seg_height(a, b, k, pos, rs, hs, obstacles) for a, b in zip(wps[:-1], wps[1:]) if np.linalg.norm(b - a) > 1e-6] + [0.0])
        bottom = h + CARRY_CLEAR if h > 0 else 0.015
        length = sum(float(np.linalg.norm(b - a)) for a, b in zip(wps[:-1], wps[1:]))
        S_ = _samples(wps)
        for a in arms:  # the hand keeps its pose from the grasp to the put-down: one pose of the table must do all of it
            ok = reach_poses(grid, a, np.stack((p, q)), zt + TIP).all(1) & reach_poses(grid, a, S_, bottom + zt + TIP + 0.005).all(1)
            if ok.any():
                out.append((length - direct + 2.0 * bottom + 0.02 * (len(wps) - 2), a, wps, bottom))
    out.sort(key=lambda o: o[0])
    return out


def plan_row(xy, rs, hs, zts, order, obstacles, grid, keep_row=None, tries=80, spot_limit=12):
    """The row and the moves. xy (n, 2) where the things stand, rs/hs their radii/heights, zts their grasp heights (fingertips above
    the table), order: thing indices from left (-x) to right, obstacles [(xy, r, h)] other things on the table, grid: reach grid.
    keep_row (y, x of the first place): only that row (a repair).
    Candidate rows: every y on a 1 cm grid on the near half of the table and each thing's own y, every x offset on a 1 cm grid and the
    offsets that leave one thing where it stands; cost = moves + 0.8 per metre + small terms (row far from the middle), then for the
    best candidates the moves are ordered and given arms and carry paths (_order_moves), which adds the stops on spots and the detours.
    -> dict(targets (n, 2), steps [Step], cost, y, x0, stay [k], order) or None."""
    n = len(order)
    xy = np.asarray(xy, dtype=np.float64)
    rs, hs = np.asarray(rs, dtype=np.float64), np.asarray(hs, dtype=np.float64)
    zts = {k: float(zts[k]) for k in range(len(xy))}
    order = list(order)
    r_o = rs[order]
    offs = np.concatenate(([0.0], np.cumsum(_pitches(r_o))))
    if keep_row is not None:
        cands = [(float(keep_row[0]), float(keep_row[1]))]
    else:
        ys = sorted(set(np.round(np.arange(-0.32, 0.0001, 0.01), 3).tolist() + [round(float(xy[k, 1]), 4) for k in order]))
        x0s = set(np.round(np.arange(-0.55, 0.35, 0.01), 3).tolist())
        for j, k in enumerate(order):
            x0s.add(round(float(xy[k, 0] - offs[j]), 4))
        cands = [(y, x0) for y in ys for x0 in sorted(x0s) if x0 >= -0.55 and x0 + offs[-1] <= 0.55]
    if not cands:
        return None
    C = np.array(cands)  # (M, 2): y, x0
    M = len(C)
    Tall = np.stack((C[:, 1:2] + offs[None, :], np.repeat(C[:, 0:1], n, 1)), -1)  # (M, n, 2) places in row order
    S_ = xy[order]  # (n, 2)
    stay = (np.abs(Tall[..., 0] - S_[None, :, 0]) < STAY_DX) & (np.abs(Tall[..., 1] - S_[None, :, 1]) < STAY_DY)
    mv = ~stay
    travel = (np.linalg.norm(Tall - S_[None], axis=-1) * mv).sum(1)
    cost = mv.sum(1) + 0.8 * travel + 0.3 * np.abs(C[:, 1] + 0.5 * offs[-1]) + 0.2 * np.maximum(0.0, C[:, 0] + 0.12)
    ok = np.ones(M, bool)
    rT = np.zeros((2, M, n), bool)
    rS = np.zeros((2, n), bool)
    for j, k in enumerate(order):
        z = zts[k] + TIP
        for a in (0, 1):
            rT[a, :, j] = reach_mask(grid, a, Tall[:, j], z)
            rS[a, j] = reaches(grid, a, xy[k], z)
    ok &= ~(mv & ~((rT[0] | rT[1]) & (rS[0] | rS[1])[None])).any(1)
    for j in range(n):  # a moved thing's place must not lie on a thing that stays, nor on other things on the table
        for i in range(n):
            if i == j:
                continue
            near = np.linalg.norm(Tall[:, j] - S_[i][None], axis=-1) < r_o[j] + r_o[i] + CLEAR_PLACE
            ok &= ~(mv[:, j] & stay[:, i] & near)
        for oxy, orad, _ in obstacles:
            near = np.linalg.norm(Tall[:, j] - np.asarray(oxy)[None], axis=-1) < r_o[j] + orad + CLEAR_PLACE
            ok &= ~(mv[:, j] & near)
    best, tried = None, 0
    for m in np.argsort(np.where(ok, cost, np.inf)):
        if not ok[m] or (best is not None and cost[m] >= best["cost"]) or tried >= tries:
            break
        tried += 1
        T = {k: Tall[m, j].copy() for j, k in enumerate(order)}
        st = [k for j, k in enumerate(order) if stay[m, j]]
        moved = [k for j, k in enumerate(order) if not stay[m, j]]
        got = _order_moves(xy, rs, hs, zts, T, moved, obstacles, grid, spot_limit=spot_limit)
        if got is None:
            continue
        steps, extra = got
        c = float(cost[m]) + extra
        if best is None or c < best["cost"]:
            best = {"targets": np.array([T[k] for k in range(len(xy))]), "steps": steps, "cost": c, "y": float(C[m, 0]),
                    "x0": float(C[m, 1]), "stay": st, "order": order, "tried": tried}
    if best is not None:
        _deps(best["steps"], rs)
    return best


def _blocked(p, r, pos, rs, skip):
    """Things (indices) whose current position is too close to put something of radius r at p."""
    return [j for j, q in pos.items() if j not in skip and np.linalg.norm(p - q) < r + rs[j] + CLEAR_PLACE]


_SPOTS = np.array([[x, y] for y in np.arange(-0.30, -0.019, 0.02) for x in np.arange(-0.40, 0.401, 0.02)])


def _spots(k, pos, rs, T, obstacles, near, limit=12):
    """Free table spots for thing k (out of the way of every thing and every place in the row), nearest `near` first."""
    P = _SPOTS
    ok = np.ones(len(P), bool)
    for j, q in pos.items():
        if j != k:
            ok &= np.linalg.norm(P - q, axis=1) >= rs[k] + rs[j] + CLEAR_PLACE + 0.01
    for j, q in T.items():
        if j != k:
            ok &= np.linalg.norm(P - q, axis=1) >= rs[k] + rs[j] + CLEAR_PLACE + 0.01
    for o, orad, _ in obstacles:
        ok &= np.linalg.norm(P - np.asarray(o), axis=1) >= rs[k] + orad + CLEAR_PLACE + 0.01
    ok &= np.linalg.norm(P - pos[k], axis=1) > 0.03
    idx = np.nonzero(ok)[0]
    d = np.linalg.norm(P[idx] - near, axis=1)
    return [P[i].copy() for i in idx[np.argsort(d)][:limit]]


def _order_moves(xy, rs, hs, zts, T, moved, obstacles, grid, dbg=None, spot_limit=12):
    """Order the moves: put a thing in its place when nothing stands there any more and an arm can carry it there (the cheapest way,
    move_options); a thing no arm can take there alone goes through a free spot (first leg one arm, second leg the other); when every
    remaining place is still taken, the thing that blocks most of them goes to a free spot first.
    -> ([Step], extra cost: 1.3 per stop on a spot + the carry costs) or None."""
    pos = {k: np.array(xy[k], dtype=np.float64) for k in range(len(xy))}
    pending = list(moved)
    steps, extra = [], 0.0

    def add(k, dst, kind, opt):
        nonlocal extra
        c, arm, wps, bottom = opt
        steps.append(Step(len(steps), k, pos[k].copy(), np.array(dst, dtype=np.float64), kind, arm, [np.array(w) for w in wps[1:-1]], bottom))
        extra += c + (1.3 if kind == "stage" else 0.0)
        pos[k] = np.array(dst, dtype=np.float64)

    def via_spot(k, final):
        """k to a spot from which it can reach `final` (another arm may do the second leg); final None: just out of the way."""
        near = pos[k] if final is None else 0.5 * (pos[k] + final)
        for s in _spots(k, pos, rs, T, obstacles, near, limit=spot_limit):
            o1 = move_options(k, pos[k], s, pos, rs, hs, zts, obstacles, grid)
            if not o1:
                continue
            if final is not None:
                saved = pos[k]
                pos[k] = s
                o2 = move_options(k, s, final, pos, rs, hs, zts, obstacles, grid)
                pos[k] = saved
                if not o2:
                    continue
            return s, o1[0]
        return None

    guard = 0
    while pending:
        guard += 1
        if guard > 4 * len(xy) + 4:
            return None
        ready = [k for k in pending if not _blocked(T[k], rs[k], pos, rs, skip={k})]
        if ready:
            opts = {k: move_options(k, pos[k], T[k], pos, rs, hs, zts, obstacles, grid) for k in ready}

            def frees(k):
                return sum(1 for j in pending if j != k and k in _blocked(T[j], rs[j], pos, rs, skip={j}))

            doable = [k for k in ready if opts[k]]
            if doable:
                k = max(doable, key=lambda k: (frees(k), -opts[k][0][0]))
                add(k, T[k], "place", opts[k][0])
                pending.remove(k)
                continue
            k = ready[0]
            got = via_spot(k, T[k])
            if got is None:
                if dbg is not None:
                    dbg.append(("no relay for", k, np.round(pos[k], 3).tolist(), np.round(T[k], 3).tolist(), "ready", ready))
                return None
            add(k, got[0], "stage", got[1])
            continue
        cnt = {k: sum(1 for j in pending if j != k and k in _blocked(T[j], rs[j], pos, rs, skip={j})) for k in pending}
        for k in sorted(pending, key=lambda k: -cnt[k]):
            got = via_spot(k, T[k]) or via_spot(k, None)
            if got is not None:
                add(k, got[0], "stage", got[1])
                break
        else:
            if dbg is not None:
                dbg.append(("no spot for any blocker", pending))
            return None
    return steps, extra


def _deps(steps, rs):
    """A step waits for the earlier steps that took something away from where it puts its thing, that put something next to where
    it takes its thing from, and for the earlier step of the same thing."""
    for s in steps:
        deps = []
        for t in steps[: s.i]:
            if t.k == s.k:
                deps.append(t.i)
            elif np.linalg.norm(s.dst - t.src) < rs[s.k] + rs[t.k] + CLEAR_PLACE:
                deps.append(t.i)
            elif np.linalg.norm(s.src - t.dst) < rs[s.k] + rs[t.k] + 0.05:
                deps.append(t.i)
        s.deps = tuple(deps)


# ---------------------------------------------------------------------------------------------------------------- perception


def _scene_match(ctx, mask):
    best, bi = None, 0.0
    for i, f in enumerate(ctx.mem.get("scene", [])):
        inter = float((f.mask & mask).sum())
        v = inter / max(1.0, float(min(f.mask.sum(), mask.sum())))
        if v > bi:
            best, bi = i, v
    return best if bi > 0.5 else None


def _scene_parts(ctx, mask):
    """Scene items that are (mostly) inside this mask: the thing itself and pieces of it the generic prompts cut separately."""
    return [i for i, f in enumerate(ctx.mem.get("scene", [])) if (f.mask & mask).sum() > 0.4 * max(1, f.mask.sum())]


def find_set(ctx, prompts, n):
    """Look (hands out of the head camera's view first), find the set and measure it coarsely. -> [Thing] (unordered)."""
    yield from S.observe_pose(ctx)
    w = [1.0] * len(prompts)
    for i, p in enumerate(prompts):
        if i >= 2:
            w[i] = 0.9  # generic names count a little less than the instruction's own phrase and its proper synonym
    found = yield from S.see(ctx, prompts, threshold=0.25, max_area=20000, weights=w)
    yield from S.scene(ctx)
    found = found[:12]
    if not found:
        return []
    rgb = ctx.rgb("cam_head").copy()
    descs = [descriptor(rgb, f.mask) for f in found]
    ests = yield from S.estimate_all(ctx, found)
    keys = [size_key(e) if e.ok else -9.0 for e in ests]
    idx, val = choose_set(found, descs, keys, n)
    things = []
    for j, i in enumerate(idx):
        e = ests[i]
        if not e.ok:
            continue
        t = Thing(j, found[i], e, np.array(e.centre, dtype=np.float64), float(np.clip(0.5 * e.size[0], 0.012, 0.075)), float(e.height), keys[i], descs[i])
        t.scene_i = _scene_match(ctx, found[i].mask)
        t.info["scene_all"] = _scene_parts(ctx, found[i].mask)
        if ctx.shell.hook:
            ctx.shell.hook("estimate", ctx, {"est": e, "found": found[i]})
        things.append(t)
    ctx.note("set", round(val, 3), [(round(f.score, 2), f.prompt) for f in found], "chosen", idx,
             [(np.round(t.xy, 3).tolist(), round(t.r, 3), round(t.h, 3), round(t.size, 3)) for t in things])
    return things


def others_of(ctx, things, skip=None):
    """Other things on the table as (xy, r, h): the set's members where they now stand and the scene's other items (coarse shapes)."""
    out = []
    mine = {t.scene_i for t in things if t.scene_i is not None}
    for t in things:
        mine |= set(t.info.get("scene_all", []))
    for t in things:
        if t is not skip:
            out.append((t.xy.copy(), t.r, t.h))
    for i, f in enumerate(ctx.mem.get("scene", [])):
        if i in mine or f.coarse is None or not f.coarse.ok:
            continue
        if any((f.mask & t.found.mask).sum() > 0.5 * min(f.mask.sum(), t.found.mask.sum()) for t in things):
            continue
        e = f.coarse
        if e.height < 0.012:
            continue
        out.append((np.array(e.centre, dtype=np.float64), float(np.clip(0.5 * e.size[0], 0.01, 0.15)), float(e.height)))
    return out


def clutter_of(ctx, things):
    """Only the scene items that are not members of the set: (xy, r, h)."""
    return others_of(ctx, things, skip=None)[len(things):]


def moved_to(ctx, t, est, dst, ref_xy):
    """Book-keeping after a thing was put down: its estimate moves with it (points shifted so that ref_xy lands on dst), its head mask
    becomes the silhouette of the moved points (also in ctx.mem['scene'], whose coarse shapes the clearance checks use)."""
    d = np.asarray(dst, dtype=np.float64) - np.asarray(ref_xy, dtype=np.float64)
    P = est.points.copy()
    P[:, :2] += d
    new = O.summarise(P, est.res, source=est.source + "+moved", seen=est.height_seen, table_z=est.table_z, mode="shadow", info=dict(est.info))
    new.views = []
    t.est, t.xy = new, np.array(new.centre, dtype=np.float64)
    mask = ctx.head.silhouette(P, dilate=2)
    t.found.mask, t.found.xy = mask, np.array([t.xy[0], t.xy[1], TZ + 0.02])
    sc = ctx.mem.get("scene", [])
    if t.scene_i is not None and t.scene_i < len(sc):
        sc[t.scene_i].mask, sc[t.scene_i].coarse = mask, new


# ---------------------------------------------------------------------------------------------------------------- motion


def path_bottom(t, wps, things, clutter):
    """Carry height for thing t along the waypoints with the things where they now stand (the plan's height may be out of date)."""
    pos = {u.k: u.xy for u in things}
    rs = {u.k: u.r for u in things}
    hs = {u.k: u.h for u in things}
    h = max(_seg_height(np.asarray(a), np.asarray(b), t.k, pos, rs, hs, clutter) for a, b in zip(wps[:-1], wps[1:]) if np.linalg.norm(np.asarray(b) - np.asarray(a)) > 1e-6) if len(wps) > 1 else 0.0
    return h + CARRY_CLEAR if h > 0 else 0.015


def carry(ctx, held, wps, carry_bottom, release_bottom, ref_xy, release_cmd, v=0.015, v_down=0.012, lim=0.05, settle=2, rise=0.06):
    """Up (straight), along the waypoints (table xy of the thing's reference point; the last one is where it goes) with its bottom at
    carry_bottom, down to release_bottom, open to release_cmd, wait, rise. Like skills.transport, plus waypoints, and the hand rises
    after letting go with the fingers only as open as when it came down (the thing's top can be wider than where it was held)."""
    a, R, arms = held.arm, held.plan.R, ctx.arms
    p0, _ = arms.fk(a, ctx.q[a])
    p0 = p0.numpy().astype(np.float64)
    pts = [S.tcp_for(held, w, carry_bottom, ref_xy) for w in wps]
    zc = max(p0[2], pts[0][2])
    legs = [("carry_up", p0, np.array([p0[0], p0[1], zc]), v)]
    prev = legs[0][2]
    for i, p in enumerate(pts):
        p = np.array([p[0], p[1], zc])
        legs.append((f"carry{i}", prev, p, v))
        prev = p
    legs.append(("lower", prev, S.tcp_for(held, wps[-1], release_bottom, ref_xy), v_down))
    ok = True
    for name, pa, pb, vv in legs:
        if np.linalg.norm(pb - pa) < 1e-4:
            continue
        m = Line(arms, a, ctx.q[a], pa, pb, R, 0.0, v=vv, lim=lim, eased=name.startswith("carry") and name != "carry_up", cap=200, what=name)
        if not m.ok:
            qf, okf = arms.solve(a, tuple(pb), R, ctx.q[a], seeds=24, iters=60)
            ok &= bool(okf)
            m = JointMove(qf, 0.0, v=lim, tol=0.02, cap=120, what=name + "_joint")
        yield from ctx.run({a: m}, name)
    yield from ctx.run({a: Grip(None, release_cmd, min_t=2, cap=6, ramp=0.3, what="let_go")}, "let_go")
    yield from ctx.steps(settle)
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, rise]), R, release_cmd, 0.02, cap=25, what="rise")}, "rise")
    return ok


def move_thing(ctx, things, t, step, prompts, only_arm=True):
    """Measure thing t with a wrist look if it has no precise shape yet, grasp it from above, carry it along the step's path to its
    destination and put it down upright. -> True if it was put down there."""
    arm, dst = step.arm, np.asarray(step.dst, dtype=np.float64)
    if not t.precise:
        yield from measure(ctx, t, prompts, arm)
    est = t.est
    others = others_of(ctx, things, skip=t)
    cands = grasp_cands(est, others, place_xy=dst)
    if not cands:
        cands = grasp_cands(est, [], place_xy=None)
    if not cands:
        ctx.note("no grasp for", t.k)
        return False
    ref = np.array(est.centre, dtype=np.float64)
    wps = [ref] + [np.asarray(w, dtype=np.float64) for w in step.path] + [dst]
    cb = path_bottom(t, wps, things, clutter_of(ctx, things))
    carry_b, rel_b = TZ + cb, TZ + 0.004
    lift = cb + 0.01
    obst, other_mask = S.obstacles_except(ctx, t.found.mask)
    ob = obst if len(obst) else None

    def reach(pos):
        off = pos[:2] - ref
        return [np.r_[np.asarray(w) + off, carry_b + pos[2] - TZ] for w in wps[1:]] + [np.r_[dst + off, rel_b + pos[2] - TZ]]

    ctx.note("move", t.k, step.kind, "from", np.round(ref, 3).tolist(), "to", np.round(dst, 3).tolist(), "via", [np.round(w, 3).tolist() for w in step.path],
             "arm", arm, "carry_bottom", round(cb, 3), "planned", round(step.bottom, 3),
             "grasps", [(round(math.degrees(g.ang)), round(g.zt, 3), round(g.half, 3)) for g in cands[:4]])
    # skills.pick goes to the pre-grasp with a joint move: from a hand low over the table (after a put-down) that can sweep through a
    # neighbour, so back out first when the straight joint path is not clear of the other things
    if not _idle(ctx, arm):
        plan0 = yield from ctx.call(G.plan_pick, ctx.arms, cands, ctx.q.clone(), (arm,), (), lift=lift, cam=ctx.head, other_mask=other_mask,
                                    obstacles=ob, reach=reach, pool="cpu")
        if plan0 is not None and not ctx.arms.path_clear(arm, ctx.q[arm], plan0.q_pre, obstacles=ob, obstacle_margin=0.015):
            ctx.note("back out before the pre-grasp")
            yield from S.retreat(ctx, arm)
    held = yield from S.pick(ctx, est, arm=arm, only_arm=only_arm, cands=cands, lift=lift, retries=1, other_mask=other_mask, obstacles=ob,
                             v_move=0.16, v_down=0.016, v_end=0.008, v_lift=0.014, reach=reach, relook=prompts, regrasp=lambda e: grasp_cands(e, others_of(ctx, things, skip=t), place_xy=dst))
    if held is None:
        return False
    ref = np.array(held.est.centre, dtype=np.float64)
    wps = [ref] + wps[1:]
    zt = float(held.plan.g.zt)
    near_top = max([oh for oxy, orad, oh in others if np.linalg.norm(np.asarray(oxy) - dst) < 0.30] + [0.0])
    # the fingertips over its own top and over the things around before the hand moves sideways
    rise = max(0.05, float(held.est.height) - zt + 0.02, near_top + 0.025 - zt - 0.004)
    ok = yield from carry(ctx, held, wps[1:], carry_b, rel_b, ref, G.open_cmd(held.plan.g.half), rise=rise)
    if not ok:
        ctx.note("carry: a leg was not followed exactly (joint-move fallback)", t.k)
    moved_to(ctx, t, held.est, dst, ref)
    t.precise = True
    return True  # it was let go at dst (the final look checks where it really stands)


# ---------------------------------------------------------------------------------------------------------------- two arms, jobs

IDLE_FRONT = 0.50  # an arm at its observation pose: hand high (35 cm over the table) and out at its side
ZONE_MARGIN = 0.08


def _zone(ctx):
    return ctx.mem.setdefault("row_zone", {0: -IDLE_FRONT, 1: IDLE_FRONT})


def _claim(ctx, arm, lo, hi):
    """The left arm works left of its frontier, the right arm right of its own; the arm may work between lo and hi (x) if the two
    frontiers stay 2 ZONE_MARGIN apart. Check and take in one call (no other sub-script runs in between)."""
    z = _zone(ctx)
    if arm == 0:
        f = hi + ZONE_MARGIN
        if f < z[1] - ZONE_MARGIN:
            z[0] = f
            return True
        return False
    f = lo - ZONE_MARGIN
    if f > z[0] + ZONE_MARGIN:
        z[1] = f
        return True
    return False


def _free(ctx, arm):
    _zone(ctx)[arm] = -IDLE_FRONT if arm == 0 else IDLE_FRONT


def _idle(ctx, arm):
    return float((ctx.q[arm] - ctx.shell.q_wide[arm]).abs().max()) < 0.06


def _back_out(ctx, arm):
    if not _idle(ctx, arm):
        yield from S.retreat(ctx, arm, v=0.16)
    _free(ctx, arm)


def acquire(ctx, arm, lo, hi, max_wait=700):
    """Take `arm`'s zone for work between lo and hi (x), keeping the hand's present place inside it. If that is not possible the arm
    first backs out to its observation pose (where it blocks nothing) and then waits: an arm never waits while it holds a zone, so the
    two cannot block each other. -> whether it got the zone."""
    if not _idle(ctx, arm):
        hx = float(S.tcp_xy(ctx, arm)[0])
        if _claim(ctx, arm, min(lo, hx), max(hi, hx)):
            return True
        yield from _back_out(ctx, arm)
    elif _claim(ctx, arm, lo, hi):
        return True
    return (yield from S.wait_until(ctx, lambda: _claim(ctx, arm, lo, hi), max_steps=max_wait))


@dataclass
class Job:
    jid: object
    arm: int
    lo: float
    hi: float
    deps: tuple
    make: object  # () -> generator returning True when it worked


def arm_jobs(ctx, arm, jobs, done, failed):
    """One arm's jobs: the first job (in plan order) whose dependencies are done and whose zone the arm can take now; if none can
    start, back out (the arm then blocks nothing) and wait until one can. A job whose dependency failed fails. Ends backed out."""
    pending, n = list(jobs), 0

    def ready():
        return [j for j in pending if all(d in done for d in j.deps)]

    def dead():
        return [j for j in pending if any(d in failed for d in j.deps)]

    while pending:
        for j in dead():
            failed.add(j.jid)
            pending.remove(j)
        if not pending:
            break
        hx = None if _idle(ctx, arm) else float(S.tcp_xy(ctx, arm)[0])
        job = None
        for j in ready():
            lo, hi = (j.lo, j.hi) if hx is None else (min(j.lo, hx), max(j.hi, hx))
            if _claim(ctx, arm, lo, hi):
                job = j
                break
        if job is None:
            yield from _back_out(ctx, arm)
            got = yield from S.wait_until(ctx, lambda: bool(dead()) or any(_claim(ctx, arm, j.lo, j.hi) for j in ready()), max_steps=800)
            if not got:
                ctx.note("arm", arm, "gave up waiting", [j.jid for j in pending])
                for j in pending:
                    failed.add(j.jid)
                break
            continue
        ok = yield from job.make()
        (done if ok else failed).add(job.jid)
        n += bool(ok)
        pending.remove(job)
    yield from _back_out(ctx, arm)
    return n


def run_jobs(ctx, jobs, parallel=PARALLEL):
    """Run the jobs: with both arms at once when both have some, else one after the other (the idle arm backed out)."""
    done, failed = set(), set()
    arms = sorted({j.arm for j in jobs})
    for a in (0, 1):
        _free(ctx, a)
    if parallel and len(arms) == 2:
        res = yield from ctx.parallel(arm_jobs(ctx, 0, [j for j in jobs if j.arm == 0], done, failed),
                                      arm_jobs(ctx, 1, [j for j in jobs if j.arm == 1], done, failed))
        return sum(res), done, failed
    n, last = 0, None
    for j in jobs:
        if last is not None and j.arm != last:
            yield from _back_out(ctx, last)
        last = j.arm
        if any(d in failed or d not in done for d in j.deps):
            failed.add(j.jid)
            continue
        ok = yield from j.make()
        (done if ok else failed).add(j.jid)
        n += bool(ok)
    if last is not None:
        yield from _back_out(ctx, last)
    return n, done, failed


# ---------------------------------------------------------------------------------------------------------------- the phases


def measure(ctx, t, prompts, arm):
    """Wrist look(s) at thing t with `arm` (only that arm moves): its precise shape. -> True if the look gave one."""
    est = yield from S.inspect(ctx, t.found, prompts, looks=LOOKS, arm=arm, only_arm=True)
    if est is not None and est.ok and est.height > 0.02 and est.height_seen > 0 and np.linalg.norm(np.array(est.centre) - t.xy) < 0.05:
        t.est, t.precise = est, True
        t.xy, t.h = np.array(est.centre, dtype=np.float64), float(est.height)
        t.r = float(np.clip(0.5 * max(est.size[0], 0.8 * t.r * 2), 0.012, 0.075))
        t.size = 0.7 * math.log(max(0.01, est.height)) + 0.3 * math.log(max(0.008, est.size[0]))
        t.info["h_precise"] = round(float(est.height), 4)
        g = grasp_cands(est, [])
        t.zt = g[0].zt if g else _zt_guess(t.h)
        ctx.note("profile", t.k, "h", round(t.h, 3), "w0_mm/cm", profile_note(est, 0.0), "w90", profile_note(est, math.pi / 2),
                 "grasp", [(round(math.degrees(x.ang)), round(x.zt, 3), round(x.half, 3), round(x.cost, 3)) for x in g[:3]])
        return True
    ctx.note("measure: no precise shape for", t.k, None if est is None else [round(float(est.height), 3), np.round(est.centre, 3).tolist()])
    return False


def measure_all(ctx, things, prompts):
    """A wrist look at every thing before planning, both arms at once: the left arm takes the things left of the middle (from the
    outside in), the right arm the others."""
    xs = sorted(t.xy[0] for t in things)
    mid = 0.5 * (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) if len(xs) % 2 == 0 else xs[len(xs) // 2]
    mid = float(np.clip(mid, -0.12, 0.12))
    jobs = []
    for t in sorted(things, key=lambda t: t.xy[0]):
        arm = 0 if t.xy[0] < mid else 1
        jobs.append(Job(("m", t.k), arm, t.xy[0] - 0.05, t.xy[0] + 0.05, (), (lambda t=t, arm=arm: measure(ctx, t, prompts, arm))))
    left = [j for j in jobs if j.arm == 0]
    right = [j for j in jobs if j.arm == 1][::-1]  # the right arm also from the outside in
    n, _, _ = yield from run_jobs(ctx, left + right)
    ctx.note("measured", n, "of", len(things), [(t.k, round(t.h, 3), round(t.r, 3), round(t.size, 3), t.precise) for t in things])


def plan_jobs(ctx, plan, things, prompts):
    jobs = []
    for s in plan["steps"]:
        xs = [s.src[0], s.dst[0]] + [w[0] for w in s.path]
        jobs.append(Job(s.i, s.arm, min(xs) - 0.05, max(xs) + 0.05, s.deps, (lambda s=s: move_thing(ctx, things, things[s.k], s, prompts, True))))
    return jobs


def ordered(things, small_left):
    """Thing indices from the row's left end (-x) to its right end."""
    o = sorted(range(len(things)), key=lambda k: things[k].size)
    return o if small_left else o[::-1]


def check_row(things, order):
    """The row as it is believed to stand now: y spread, x steps between neighbours."""
    P = np.array([things[k].xy for k in order])
    return {"dy": round(float(P[:, 1].max() - P[:, 1].min()), 3), "dx": np.round(np.diff(P[:, 0]), 3).tolist()}


def make_plan(ctx, things, order, grid, keep_row=None):
    clutter = clutter_of(ctx, things)
    zts = [t.zt if t.zt > 0 else _zt_guess(t.h) for t in things]
    base = ([t.xy for t in things], [t.r for t in things], [t.h for t in things], zts, order)
    plan = yield from ctx.call(plan_row, *base, clutter, grid, keep_row, pool="cpu")
    if plan is None and keep_row is not None:
        plan = yield from ctx.call(plan_row, *base, clutter, grid, None, pool="cpu")
    if plan is None:  # look harder: more candidate rows, more relay spots
        plan = yield from ctx.call(plan_row, *base, clutter, grid, None, 500, 40, pool="cpu")
    if plan is None:
        ctx.note("no row plan; inputs", [(np.round(t.xy, 3).tolist(), round(t.r, 3), round(t.h, 3), round(z, 3)) for t, z in zip(things, zts)], order,
                 [(np.round(c, 3).tolist(), round(r, 3), round(h, 3)) for c, r, h in clutter])
        # the coarse shapes of the other things are generous (single head view + monocular height): try with them shrunk, then without
        small = [(c, 0.6 * r, h) for c, r, h in clutter]
        plan = yield from ctx.call(plan_row, *base, small, grid, None, 200, 25, pool="cpu")
        if plan is None:
            plan = yield from ctx.call(plan_row, *base, [], grid, None, 200, 25, pool="cpu")
        ctx.note("fallback plan", plan is not None)
    if plan is None:
        ctx.note("no row plan")
        return None
    ctx.note("row", {"y": round(plan["y"], 3), "x0": round(plan["x0"], 3), "cost": round(plan["cost"], 3), "stay": plan["stay"], "order": order, "tried": plan["tried"],
                     "steps": [(s.i, s.kind, s.k, np.round(s.dst, 3).tolist(), s.arm, [np.round(w, 3).tolist() for w in s.path], round(s.bottom, 3), s.deps)
                               for s in plan["steps"]]})
    return plan


def arrange(ctx, prompts, n, small_left=True):
    """The whole task: find the set, measure each, plan the row, move, go home, check and repair while the episode runs."""
    things = yield from find_set(ctx, prompts, n)
    grid = yield from get_grid(ctx)
    ctx.mem["row_things"] = things
    if len(things) < 2:
        ctx.result["fail"] = f"found {len(things)}"
        yield from S.go_home(ctx)
        return
    if len(things) < n:
        ctx.note("only", len(things), "of", n, "found")
    yield from measure_all(ctx, things, prompts)
    order = ordered(things, small_left)
    plan = yield from make_plan(ctx, things, order, grid)
    if plan is None:
        ctx.result["fail"] = "no plan"
        yield from S.go_home(ctx)
        return
    ctx.mem["row_plan"] = plan
    n_ok, done, failed = yield from run_jobs(ctx, plan_jobs(ctx, plan, things, prompts))
    ctx.note("moves", n_ok, "of", len(plan["steps"]), "failed", sorted(failed), check_row(things, order))
    ctx.result.update(moves=len(plan["steps"]), moved=n_ok, stay=len(plan["stay"]))

    def repair(c):
        return (yield from _repair(c, prompts, n, grid))

    yield from S.finish(ctx, repair=repair, wait=6, rounds=2)


def _repair(ctx, prompts, n, grid):
    """Still running with both hands home: look again, match what is seen to the things (nearest to where each is believed to be), and
    redo what is out of place, keeping the row where it was planned. -> False if nothing could be done."""
    things = ctx.mem.get("row_things") or []
    plan = ctx.mem.get("row_plan")
    if not things or plan is None:
        return False
    yield from S.observe_pose(ctx)
    found = yield from S.see(ctx, prompts, threshold=0.25, max_area=20000)
    yield from S.scene(ctx)
    found = found[:12]
    if not found:
        return False
    ests = yield from S.estimate_all(ctx, found)
    used, match = set(), {}
    # where each thing was put (within 6 cm), then things knocked further: the nearest unclaimed one of about its height (25 cm)
    for radius, dh in ((0.06, None), (0.25, 0.04)):
        for t in things:
            if t.k in match:
                continue
            best = None
            for i, e in enumerate(ests):
                if i in used or not e.ok:
                    continue
                if dh is not None and abs(float(e.height) - t.h) > dh:
                    continue
                d = float(np.linalg.norm(np.array(e.centre) - t.xy))
                if d < radius and (best is None or d < best[0]):
                    best = (d, i)
            if best is not None:
                match[t.k] = best
                used.add(best[1])
    for t in things:
        if t.k not in match:
            ctx.note("repair: lost thing", t.k, "(fallen or out of view)")
            return False
        d, i = match[t.k]
        e = ests[i]
        if e.height < 0.6 * t.h:
            ctx.note("repair: thing", t.k, "seems to lie down", round(e.height, 3), "was", round(t.h, 3))
            return False
        t.found = found[i]
        t.scene_i = _scene_match(ctx, found[i].mask)
        t.info["scene_all"] = _scene_parts(ctx, found[i].mask)
        if d > 0.01:  # not where it was put: measure it again before grasping
            ctx.note("repair: thing", t.k, "moved", round(d, 3))
            t.est, t.precise = e, False
            t.xy = np.array(e.centre, dtype=np.float64)
    order = plan["order"]
    ctx.note("repair check", check_row(things, order))
    new = yield from make_plan(ctx, things, order, grid, keep_row=(plan["y"], plan["x0"]))
    if new is None or not new["steps"]:
        return False
    for t in things:
        if not t.precise and any(s.k == t.k for s in new["steps"]):
            yield from measure(ctx, t, prompts, 0 if t.xy[0] < 0 else 1)
    ctx.mem["row_plan"] = new
    n_ok, _, failed = yield from run_jobs(ctx, plan_jobs(ctx, new, things, prompts))
    ctx.note("repair moves", n_ok, "of", len(new["steps"]), "failed", sorted(failed))
    return n_ok > 0
