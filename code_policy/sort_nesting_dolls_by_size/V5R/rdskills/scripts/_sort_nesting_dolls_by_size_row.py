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

from dataclasses import dataclass, field, replace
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

LOOKS = ("low",)  # [src:hand-set] wrist looks before each grasp
PARALLEL = True  # [src:hand-set] the two hands work at the same time (run_jobs)

GAP = 0.035  # free space between neighbours in the row (widest parts): room for a finger and placing error
MIN_PITCH = 0.045  # centre to centre in the row at least (the row must read as ordered with some margin)
STAY_DX, STAY_DY = 0.012, 0.010  # a thing this close to its place in the row is left where it is
CLEAR_PLACE = 0.015  # a thing is not put closer than this to another (edge to edge)
CARRY_CLEAR = 0.015  # carried things pass this high over what they cross
# [src:rl] a visual hull is carved conservatively (masks dilated 1-2 px, 2.5 mm voxels counted whole): its widths come out wider than
# the thing; this much is taken off every width of the grasp's width profile. Dose curve (fix_o4, 2026-11-18, development seed 101
# standard 0-19, whole episodes, outcome = the task's success and the moves made): 0 / 6 / 12 mm succeeded 13 / 15 / 15 of 20, moves
# made 89/94, 94/95, 91/93; 0 mm is worse, 6 and 12 mm level; by the rule written before the last batch (the middle, 9 mm, only if
# 12 mm was no worse in both) 6 mm. 20 episodes a level do not tell 6 from 12 mm (nor firmly 0 from 6): a dose of >= 50 a level is due.
HULL_WIDTH_BIAS = 0.006
# [src:rl] the same for a thing whose grasp is round its top (see TOP_FRAC): there the open fingers have to come down past the widest part of
# the head, and the conservative hull keeps them too high on it. Dose curve (p_dolls 2026-12-02, development seed 102 standard 0-19, whole
# episodes, one bias for every grasp): 6 / 9 / 12 mm succeeded 17 / 17 / 14 of 20; the tallest doll's picks failed 21 of 46 / 14 of 38 /
# 7 of 35; at 12 mm small dolls held round the body fell after they were put down (layouts 2, 8). So 12 mm only where the grasp is round
# the top; 6 mm (above) everywhere else.
TOP_WIDTH_BIAS = 0.012
# [src:hand-set] a safety range on a measured radius: it only catches a broken estimate (not a size prior of the things)
R_SANE = (0.005, 0.15)
# [src:hand-set] a scene item lower than this is not planned around (the carried thing passes CARRY_CLEAR over what it crosses)
FLAT = 0.012
# [src:measured] how far the head camera's look at a thing that was put down can fall from where the hand put it (its place from the
# wrist-measured shape moved with the hand). fix_o4 c1 runs (seed 100, 65 episodes, the first look after the moves; offsets under
# 1 cm were not logged): 64 of the 76 logged offsets lay at 1.0-2.3 cm, then a gap, then 2.8-12.5 cm (things that were knocked).
# A thing seen closer than this to where it was put is taken to stand where it was put; one seen further is taken to be where seen.
SEE_TOL = 0.025
# [src:measured] the time one move takes, in control steps: a fixed part (to the pre-grasp, down, close, lift, lower, let go, rise) and
# a part per metre carried: least squares over 273 moves with one clean pick in candidate N2's logs (p_dolls 2026-12-02, seed 102,
# residual sd 23 steps; V2R's 416 moves gave 58 + 178 / m)
MOVE_T0, MOVE_T_M = 59.0, 168.0
# [src:hand-set] the plan's finishing time counts in a row's cost at this weight per MOVE_T_UNIT steps (about one move, the unit of the
# other cost terms): the finishing time is simulated with both arms working at once, each move waiting for the moves it depends on and
# for the other arm's work zone to be apart from its own, as run_jobs runs them (_claim)
SPAN_W, MOVE_T_UNIT = 1.0, 75.0
# [src:measured] a thing whose best straight-down grasp holds it this high up (fingertips at >= TOP_FRAC of its height: the fingers fit
# only round its top) is often dropped: p_dolls 2026-12-02 from V2R (fix_o4 seed 102) and N2 dev logs, picks of things with such a grasp
# failed 97 of 267 times, those with a grasp at 0.5-0.7 of the height 15 of 170
TOP_FRAC = 0.7
# [src:hand-set] a row that moves such a thing costs this much more (in moves): rows that leave it where it stands are preferred
TOP_MOVE_W = 1.5
# [src:hand-set] a missed grasp (the fingers shut on nothing) puts the thing's top below the fingertips; the measured height is cut down to
# there (a contact measurement) only when that keeps at least this share of it (a bigger cut points to a miss to the side, not over the top)
TOUCH_KEEP = 0.6
# [src:rl] carry speed (m per control step, eased) of a held thing, held round its top or round its body alike. 0.020 for things held
# round the body (D3-D7) was tried: in random-mode development runs (seed 102) episodes that ended with a doll tipped over went from
# 4 of 40 (N2, 0.015) to 6 of 20 (D3-D4) and 8 of 35 (D5-D6), mostly the handled doll during lift / carry; standard mode was unchanged
# (4 / 40 -> 6 / 50). Back to the script's own 0.015.
CARRY_V = 0.015
# [src:hand-set] (a structural choice; the development counts below used truth only to label and filter tries) a thing held by its top is grasped with the hand upright (no lean about the closing axis) when that can be reached: in N1/N2
# dev logs (p_dolls 2026-12-02, seed 102; truth only to keep tries whose fingertips were >= 15 mm under the top) such grasps failed 12 of
# 178 times upright, 10 of 33 leaning 10 deg and 8 of 17 leaning 20 deg (a leaning hand pinches a round top lower on one side)
UPRIGHT_COMBOS = [i for i, c in enumerate(RT.COMBOS) if abs(c[1]) < 1e-9]
# [src:measured] lowest y (m, table frame; the robot stands at -y) of a lane a carry may detour along: lanes closer to the robot were
# -0.36. Dev logs (p_dolls 2026-12-02, N1/N2/D1-D5 and dose runs, seed 102): of 134 moves whose path went below y = -0.30, 18 carry legs
# ran into their 200-step cap (the IK line could not be followed with the arm folded in front of the body) and 7 things were dropped on
# the way; above -0.25, 0 of 1688 legs hit the cap and 17 of 1585 moves dropped
LANE_Y_MIN = -0.30
# p_dolls D9 (2026-12-02). Dev logs (N2, D1-D8, seed 102; truth tilt snaps only to find the moves): of ~2300 moves with a held doll, 97 saw
# that doll tip past 30 deg; its tilt first passed 10 deg during the carry (39) or, in random mode, the lift (12 of 13); 25 of 31 such
# dolls stayed between the fingers (gripper reading kept): they turned about the line between the fingertips. Random mode: mostly dolls
# held round their top (27 of 57); standard: mostly dolls held low on the body (21 of 40, fingertips under 0.35 of the height).
# [src:hand-set] a grasp whose pads' middle is lower than this share of the thing's height costs LOW_PINCH_W per metre below it: held low,
# a doll's weight sits above the fingers and it turns over about them when the carry speeds up or slows down. The 0.35 is the bin edge of
# the truth-labelled count above (written into the counting script before the counts were read) and was taken as this threshold after
# reading them. [src:rl] The registered four-way task-outcome comparison retained 0.35; see NOTE for the selection rule and counts.
LOW_PINCH_FRAC, LOW_PINCH_W = 0.35, 3.0
# [src:hand-set] the fingers close on the middle of the part they pinch (its extents along and across the closing axis over the pads'
# height), not on the middle of the whole footprint: a pinch off the part's middle turns the thing about the fingertips as it leaves the
# table; the shift is kept within this (m) of the footprint's middle
PINCH_SHIFT_MAX = 0.015
# [src:hand-set] the second measurement of a thing that had no grasp: a low look from other azimuths (deg, see skills.inspect) and a top look
REMEASURE_LOOKS, REMEASURE_AZIMS = ("low", "top"), (45.0, -45.0, 90.0, 30.0)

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


def reach_poses(grid, arm, P, z, upright=False):
    """For table points P (M, 2): per hand pose of the table, whether `arm` reaches the TCP there at height z above the table. -> (C, M).
    upright: only the poses without a lean."""
    P = np.atleast_2d(np.asarray(P, dtype=np.float64))[:, :2]
    c = _cell_ok(grid)[arm]
    if upright:
        c = c[UPRIGHT_COMBOS]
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
    put: np.ndarray | None = None  # where the hand last let it go (its grasp reference there), until a look sees it moved
    top: bool = False  # its best grasp is round its top (TOP_FRAC, with HULL_WIDTH_BIAS): planned with an upright hand, carried slowly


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


def width_profile(est, ang, bias=None):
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
    b = HULL_WIDTH_BIAS if bias is None else bias
    w = np.where(np.isfinite(lo), np.maximum(hi - lo + r - b, 0.5 * r), 0.0)
    return (np.arange(L) + 0.5) * r, w


def grasp_height(est, ang, clear=0.008, bias=None):
    """Fingertip height for a straight-down grasp with the closing axis at `ang`, from the hull's width profile:
    the cross beam stays 1.5 cm over the top; the fingers, opened to the widest part above the tips + `clear` each side, must fit the
    gripper; over the pads (2.2 cm) the body must not get narrower going up (a shoulder or the top of a head: the fingers squeeze the
    thing down and slide off it when lifting), a part right above the pads that is wider (a head over a neck) holds it best; lower is
    steadier and keeps the carry low. If no height fits with `clear`, smaller clearances are tried. -> dict(zt, half, cw, cost, ...) or None."""
    z, w = width_profile(est, ang, bias)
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
            cost += LOW_PINCH_W * max(0.0, LOW_PINCH_FRAC * H - (zt + 0.5 * PAD_H))
            if best is None or cost < best["cost"]:
                best = {"zt": float(zt), "half": float(half), "cw": cw, "cost": float(cost), "narrowing": round(narrowing, 4), "stopper": round(stopper, 4),
                        "clear": cl}
        if best is not None:
            return best
    return None


HEADINGS = tuple(math.radians(a) for a in (0, 30, -30, 60, -60, 90))


def pinch_centre(est, ang, zt, c):
    """The middle (xy) of the part of est's hull between the fingertips' height zt and the pads' top, along and across the closing axis
    at heading ang; c (the footprint's middle) when that part has too few points or the middle is more than PINCH_SHIFT_MAX away."""
    P = est.points
    band = (P[:, 2] >= est.table_z + zt) & (P[:, 2] <= est.table_z + zt + PAD_H)
    # [src:hand-set] fewer hull points than this in the pads' band: too few to place its middle
    if band.sum() < 20:
        return c
    u = np.array([math.cos(ang), math.sin(ang)])
    v = np.array([-u[1], u[0]])
    Q = P[band, :2]
    pu, pv = Q @ u, Q @ v
    m = u * 0.5 * (pu.min() + pu.max()) + v * 0.5 * (pv.min() + pv.max())
    middle=m if float(np.linalg.norm(m-c))<=PINCH_SHIFT_MAX else c
    if "validated_axis_offset" in est.info:
        # [src:model] 保持夹持带沿闭合方向的中点，垂直于合爪方向的抓线过实拍旋转轴。
        axis=c+est.info["validated_axis_offset"]
        middle=middle+v*np.dot(axis-middle,v)
    return middle


def is_top(g, H):
    """Whether grasp g (grasp.Grasp from grasp_cands) holds a thing of height H round its top."""
    return bool(g.info.get("top_bias")) or g.zt >= TOP_FRAC * float(H)


def grasp_cands(est, others, place_xy=None, lean_top=False, headings=HEADINGS):
    """Straight-down grasps on a tall thing at several closing-axis headings (along x first: the row runs along x, so its fingers
    then come down between neighbours with the row's gap), each at its own height; headings whose fingers would come down on another
    thing (others: [(xy, r, h)]) are dropped. A hull from two views is widest across their diagonals: the heading with the smallest
    measured width is the best measured one (and gets the most clearance). -> [grasp.Grasp] best first."""
    out = []
    c = np.array(est.centre, dtype=np.float64)
    for k, ang in enumerate(headings):
        gh = grasp_height(est, ang)
        if gh is not None and gh["zt"] >= TOP_FRAC * float(est.height):  # round its top: the top's own width bias
            gt = grasp_height(est, ang, bias=TOP_WIDTH_BIAS)
            if gt is not None:
                gh = dict(gt, top_bias=True)
        if gh is None:
            continue
        u = np.array([math.cos(ang), math.sin(ang)])
        cg = pinch_centre(est, ang, gh["zt"], c)
        # [src:model] 指体随开合沿该区间移动，夹点按所捏高度的轮廓中心放置。
        half_thick = 0.5 * calib.FINGER_THICK
        inner = 0.5 * gh["cw"] + half_thick
        outer = max(inner, gh["half"] + half_thick)
        margin = math.inf
        for at in [cg] + ([np.asarray(place_xy) + (cg-c)] if place_xy is not None else []):
            for oxy, orad, oh in others:
                if oh <= gh["zt"] - est.res:
                    continue
                d = np.asarray(oxy) - at
                along = abs(float(d @ u))
                cross = abs(float(d[0]*u[1] - d[1]*u[0]))
                gap = math.hypot(cross, along - np.clip(along, inner, outer)) - orad
                margin = min(margin, gap)
        # [src:model] kin.body 指端到指根的包络半径，另留一格轮廓量化误差。
        bad = margin < 0.012 + est.res
        if bad:
            continue
        cost = gh["cost"] + 0.02 * min(k, 3)
        top = (bool(gh.get("top_bias")) or gh["zt"] >= TOP_FRAC * float(est.height)) and not lean_top  # held by its top: the hand upright
        g = G.Grasp(np.array([cg[0], cg[1], est.table_z + gh["zt"] + TIP]), float(ang), gh["half"], gh["cw"], float(cost), gh["zt"], False, "tall",
                    (0.0,) if top else tuple(math.radians(t) for t in (0.0, 10.0, -10.0, 20.0, -20.0)))
        g.info.update(gh)
        # [src:model] 只检可能落入横梁扫过范围的邻物中轴；余下的仍走原有预抓和指体检查。
        maxreach=sum(calib.BEAM_HALF)+FINGER_LEN+.08+calib.FINGER_THICK
        g.info["beam_neighbours"]=[(np.array(xy),r,h) for xy,r,h in others if np.linalg.norm(cg-xy)<maxreach]
        g.info["beam_res"]=est.res
        out.append(g)
    if others and not out and headings is HEADINGS:
        # [src:hand-set] 普通方向全被挡住时，在相邻方向正中间再找抓法。
        extra = tuple(a + math.radians(15) for a in HEADINGS)
        return grasp_cands(est, others, place_xy, lean_top, extra)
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


def move_options(k, p, q, pos, rs, hs, zts, obstacles, grid, arms=(0, 1), upright_top=True, tops=None):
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
            if LANE_Y_MIN <= yl <= 0.10:
                paths.append([p, np.array([p[0], yl]), np.array([q[0], yl]), q])
    direct = float(np.linalg.norm(q - p))
    out = []
    for wps in paths:
        h = max([_seg_height(a, b, k, pos, rs, hs, obstacles) for a, b in zip(wps[:-1], wps[1:]) if np.linalg.norm(b - a) > 1e-6] + [0.0])
        bottom = h + CARRY_CLEAR if h > 0 else 0.015
        length = sum(float(np.linalg.norm(b - a)) for a, b in zip(wps[:-1], wps[1:]))
        S_ = _samples(wps)
        up = bool(upright_top and ((k in tops) if tops is not None else zt >= TOP_FRAC * hs[k]))  # held by its top: an upright hand
        for a in arms:  # the hand keeps its pose from the grasp to the put-down: one pose of the table must do all of it
            ok = reach_poses(grid, a, np.stack((p, q)), zt + TIP, up).all(1) & reach_poses(grid, a, S_, bottom + zt + TIP + 0.005, up).all(1)
            if ok.any():
                out.append((length - direct + 2.0 * bottom + 0.02 * (len(wps) - 2), a, wps, bottom))
    out.sort(key=lambda o: o[0])
    return out


STAGE_COST = 1.3  # [src:model] 原 _order_moves 的一次中转代价。


def plan_row(xy, rs, hs, zts, order, obstacles, grid, keep_row=None, tries=80, spot_limit=12, upright_top=True, ban=None, tops=None):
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
    top = np.array([(k in tops) if tops is not None else zts[k] >= TOP_FRAC * hs[k] for k in order])
    cost = cost + TOP_MOVE_W * (mv & top[None, :]).sum(1)
    ok = np.ones(M, bool)
    rT = np.zeros((2, M, n), bool)
    rS = np.zeros((2, n), bool)
    direct = np.zeros((M,n),bool)
    for j,k in enumerate(order):
        z=zts[k]+TIP
        for a in (0,1):
            start_poses=reach_poses(grid,a,xy[k],z)
            end_poses=reach_poses(grid,a,Tall[:,j],z)
            rT[a,:,j]=end_poses.any(0)
            rS[a,j]=start_poses.any()
            allowed=(set((0,1))-set((ban or {}).get(k,()))) or {0,1}
            if a in allowed:
                common=start_poses & end_poses
                if upright_top and top[j]:
                    common=common[UPRIGHT_COMBOS]
                direct[:,j]|=common.any(0)
    # [src:model] 真正的动作代价中每次中转已经收1.3。先加其必需次数作搜索下界，
    # 准确解出动作后仍用原有实际代价，避免同一次中转收两次。
    bound=cost+STAGE_COST*(mv & ~direct).sum(1)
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
    for m in np.argsort(np.where(ok, bound, np.inf)):
        if not ok[m] or (best is not None and bound[m] >= best["cost"]) or tried >= tries:
            break
        tried += 1
        T = {k: Tall[m, j].copy() for j, k in enumerate(order)}
        st = [k for j, k in enumerate(order) if stay[m, j]]
        moved = [k for j, k in enumerate(order) if not stay[m, j]]
        got = _order_moves(xy, rs, hs, zts, T, moved, obstacles, grid, spot_limit=spot_limit, upright_top=upright_top, ban=ban, tops=tops)
        if got is None:
            continue
        steps, extra, span = got
        c = float(cost[m]) + extra + SPAN_W * span / MOVE_T_UNIT
        if best is None or c < best["cost"]:
            best = {"targets": np.array([T[k] for k in range(len(xy))]), "steps": steps, "cost": c, "y": float(C[m, 0]),
                    "x0": float(C[m, 1]), "stay": st, "order": order, "tried": tried, "span": round(float(span), 1)}
    if best is not None:
        _deps(best["steps"], rs)
        from ..relay_occupancy import dependencies
        # [src:model] 与横梁模型同一包络余量，规划假设已腾空的中转位在执行端也须真的腾空。
        for before,after in dependencies(best["steps"],rs,hs,zts,FINGER_LEN,calib.BEAM_HALF,.012):
            step=best["steps"][after]
            step.deps=tuple(sorted((*step.deps,before)))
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


def _order_moves(xy, rs, hs, zts, T, moved, obstacles, grid, dbg=None, spot_limit=12, upright_top=True, ban=None, tops=None):
    """Order the moves: put a thing in its place when nothing stands there any more and an arm can carry it there (the cheapest way,
    move_options); a thing no arm can take there alone goes through a free spot (first leg one arm, second leg the other); when every
    remaining place is still taken, the thing that blocks most of them goes to a free spot first.
    Each move goes to the arm (and way) that ends it soonest in a simulation of both arms at work (timing).
    -> ([Step], extra cost: 1.3 per stop on a spot + the carry costs, simulated finishing time in steps) or None."""
    pos = {k: np.array(xy[k], dtype=np.float64) for k in range(len(xy))}
    pending = list(moved)
    steps, extra = [], 0.0
    ban = ban or {}
    arms_of = {k: tuple(a for a in (0, 1) if a not in ban.get(k, ())) or (0, 1) for k in range(len(xy))}  # an arm that reached no grasp on k: not k's
    free = {0: 0.0, 1: 0.0}  # when each arm is done with its moves so far (simulated, MOVE_T0 / MOVE_T_M)
    sched = []  # (arm, start, end, lo, hi, thing, src, dst) of the moves so far

    def timing(k, dst, opt):
        """Simulated start and end of carrying k to dst with option opt: after the arm's earlier moves, after the moves it depends on
        (as _deps), and when the other arm's work zone is apart from its own (as _claim: lo/hi as plan_jobs, frontiers ZONE_MARGIN)."""
        c, arm, wps, bottom = opt
        src, dst = pos[k], np.asarray(dst, dtype=np.float64)
        xs = [float(w[0]) for w in wps]
        # [src:hand-set] the work zone's 5 cm margin, as in plan_jobs
        lo, hi = min(xs) - 0.05, max(xs) + 0.05
        dur = MOVE_T0 + MOVE_T_M * sum(float(np.linalg.norm(np.asarray(b) - np.asarray(a))) for a, b in zip(wps[:-1], wps[1:]))
        t0 = free[arm]
        for a2, s0, s1, lo2, hi2, k2, src2, dst2 in sched:
            # [src:hand-set] a carry from within 5 cm (edge to edge) of where another thing is put waits for that put
            if k2 == k or np.linalg.norm(dst - src2) < rs[k] + rs[k2] + CLEAR_PLACE or np.linalg.norm(src - dst2) < rs[k] + rs[k2] + 0.05:
                t0 = max(t0, s1)
        again = True
        while again:
            again = False
            for a2, s0, s1, lo2, hi2, *_ in sched:
                if a2 == arm or s1 <= t0 or s0 >= t0 + dur:
                    continue
                if not ((hi + 3 * ZONE_MARGIN < lo2) if arm == 0 else (hi2 + 3 * ZONE_MARGIN < lo)):
                    t0, again = s1, True
        return t0, t0 + dur, lo, hi

    def add(k, dst, kind, opts):
        """Carry k to dst: of the ways (move_options), the one that ends soonest with its cost (SPAN_W per MOVE_T_UNIT steps)."""
        nonlocal extra
        best = None
        for opt in opts:
            t0, t1, lo, hi = timing(k, dst, opt)
            v = opt[0] + SPAN_W * t1 / MOVE_T_UNIT
            if best is None or v < best[0]:
                best = (v, opt, (t0, t1, lo, hi))
        _, opt, (t0, t1, lo, hi) = best
        c, arm, wps, bottom = opt
        sched.append((arm, t0, t1, lo, hi, k, pos[k].copy(), np.array(dst, dtype=np.float64)))
        free[arm] = t1
        steps.append(Step(len(steps), k, pos[k].copy(), np.array(dst, dtype=np.float64), kind, arm, [np.array(w) for w in wps[1:-1]], bottom))
        extra += c + (STAGE_COST if kind == "stage" else 0.0)
        pos[k] = np.array(dst, dtype=np.float64)

    def via_spot(k, final):
        """k to a spot from which it can reach `final` (another arm may do the second leg); final None: just out of the way."""
        near = pos[k] if final is None else 0.5 * (pos[k] + final)
        for s in _spots(k, pos, rs, T, obstacles, near, limit=spot_limit):
            o1 = move_options(k, pos[k], s, pos, rs, hs, zts, obstacles, grid, arms=arms_of[k], upright_top=upright_top, tops=tops)
            if not o1:
                continue
            if final is not None:
                saved = pos[k]
                pos[k] = s
                o2 = move_options(k, s, final, pos, rs, hs, zts, obstacles, grid, arms=arms_of[k], upright_top=upright_top, tops=tops)
                pos[k] = saved
                if not o2:
                    continue
            return s, o1
        return None

    guard = 0
    while pending:
        guard += 1
        if guard > 4 * len(xy) + 4:
            return None
        ready = [k for k in pending if not _blocked(T[k], rs[k], pos, rs, skip={k})]
        if ready:
            opts = {k: move_options(k, pos[k], T[k], pos, rs, hs, zts, obstacles, grid, arms=arms_of[k], upright_top=upright_top, tops=tops) for k in ready}

            def frees(k):
                return sum(1 for j in pending if j != k and k in _blocked(T[j], rs[j], pos, rs, skip={j}))

            doable = [k for k in ready if opts[k]]
            if doable:
                k = max(doable, key=lambda k: (frees(k), -opts[k][0][0]))
                add(k, T[k], "place", opts[k])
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
    return steps, extra, max(free.values())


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
    found = yield from S.see(ctx, prompts, consensus=True, threshold=0.25, max_area=20000, weights=w)
    yield from S.scene(ctx)
    found = found[:12]
    if not found:
        return []
    rgb = ctx.rgb("cam_head").copy()
    descs = [descriptor(rgb, f.mask) for f in found]
    ests = yield from S.estimate_all(ctx, found)
    keys = [size_key(e) if e.ok else -9.0 for e in ests]
    idx, val = choose_set(found, descs, keys, n)
    # [src:instruction] 头图对额外一个独立掩码也给出了指令名词，而且比已选成员更确信时，用一套物件的共同外观复核。
    ctx.mem.pop("extra_family_view",None)
    extra=[i for i,f in enumerate(found) if i not in idx and ests[i].ok and f.prompt in prompts[:2]
           and idx and f.score>=min(found[j].score for j in idx)]
    compare=(len(idx)==n and len(extra)==1 and all(found[j].prompt in prompts[:2] for j in idx))
    things = []
    for j, i in enumerate(idx+(extra if compare else [])):
        e = ests[i]
        if not e.ok:
            continue
        t = Thing(j, found[i], e, np.array(e.centre, dtype=np.float64), float(np.clip(0.5 * e.size[0], *R_SANE)), float(e.height), keys[i], descs[i])
        t.info["head_height"] = float(e.height)
        t.scene_i = _scene_match(ctx, found[i].mask)
        t.info["scene_all"] = _scene_parts(ctx, found[i].mask)
        if ctx.shell.hook:
            ctx.shell.hook("estimate", ctx, {"est": e, "found": found[i]})
        if j==len(idx):
            ctx.mem["extra_family_view"]=t
        else:
            things.append(t)
    ctx.note("set", round(val, 3), [(round(f.score, 2), f.prompt) for f in found], "chosen", idx,
             [(np.round(t.xy, 3).tolist(), round(t.r, 3), round(t.h, 3), round(t.size, 3)) for t in things])
    return things


def clearance_height(t):
    # [src:measured] 两个视角量得的轮廓高度都占据避障空间；手指合空测到的高度可修正顶部。
    h = max(t.h, t.info.get("head_height", t.h))
    return min(h, t.info.get("h_touch", h))


def others_of(ctx, things, skip=None):
    """Other things on the table as (xy, r, h): the set's members where they now stand and the scene's other items (coarse shapes)."""
    out = []
    mine = {t.scene_i for t in things if t.scene_i is not None}
    for t in things:
        mine |= set(t.info.get("scene_all", []))
    for t in things:
        if t is not skip:
            out.append((t.xy.copy(), t.r, clearance_height(t)))
    for i, f in enumerate(ctx.mem.get("scene", [])):
        if i in mine or f.coarse is None or not f.coarse.ok:
            continue
        if any((f.mask & t.found.mask).sum() > 0.5 * min(f.mask.sum(), t.found.mask.sum()) for t in things):
            continue
        e = f.coarse
        if e.height < FLAT:
            continue
        out.append((np.array(e.centre, dtype=np.float64), float(np.clip(0.5 * e.size[0], *R_SANE)), float(e.height)))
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
    hs = {u.k: clearance_height(u) for u in things}
    h = max(_seg_height(np.asarray(a), np.asarray(b), t.k, pos, rs, hs, clutter) for a, b in zip(wps[:-1], wps[1:]) if np.linalg.norm(np.asarray(b) - np.asarray(a)) > 1e-6) if len(wps) > 1 else 0.0
    return h + CARRY_CLEAR if h > 0 else 0.015


def local_levels(t, path, things, clutter):
    """每段各用实测净空；整段的扫掠面积都检查过才允许降低该段。"""
    legs=[]
    for start,end in zip(path,path[1:]):
        if np.linalg.norm(end-start)<=t.est.res:
            if np.linalg.norm(end-start)>1e-6:
                legs.append((start,end,path_bottom(t,[start,end],things,clutter)))
            continue
        points=_samples([start,end])  # [src:model] 与可达图的既有三厘米搜索间隔相同。
        current=[]
        for a,b in zip(points,points[1:]):
            h=path_bottom(t,[a,b],things,clutter)
            if current and current[-1][2]==h:
                current[-1]=(current[-1][0],b,h)
            else:
                current.append((a,b,h))
        legs.extend(current)
    if not legs or len(set(h for a,b,h in legs))<2:
        return None
    # [src:hand-set] 保留原本从抓点试提至走行高度时的一厘米余量，水平分段之间先原地升降。
    positions=[]
    for a,b,h in legs:
        z=h+.01
        if positions and positions[-1][1]!=z:
            positions.append((a,z))
        positions.append((b,z))
    return legs[0][2]+.01,positions


def opening_at_release(ctx, held, original, rise, things, target):
    # [src:measured] 指位能到原开口时，回升的手指仍可能托住上方的较宽截面。
    arm=held.arm
    loaded=float(ctx.grip[arm])
    from ..finger_sweep import finger_gap
    from ..release_envelope import profile
    pos,rot=ctx.arms.fk(arm,ctx.q[arm])
    point=pos.numpy()
    rotation=rot.numpy()
    res=held.est.res
    obstacles=[]
    for member in things:
        if member is target:
            continue
        shape=profile(member.est,member.xy) if member.precise and member.est is not None else None
        obstacles.append(shape if shape is not None else (member.xy,member.r,clearance_height(member)))
    obstacles.extend(clutter_of(ctx,things))
    shapes=[]
    for item in obstacles:
        if len(item)==4:
            shapes.append(item)
            continue
        xy,r,h=item
        # [src:measured] 尚无精细分层的物体按头图测得的整根外圆柱占位。
        levels=np.arange(TZ,TZ+h+res,res)
        shapes.append((np.asarray(xy),levels,np.full(len(levels),r),res))
    # [src:calib] 已夹住时的实测指垫间距；新开度从机械开口上限起，按图像的空间分辨率回退。
    present=min(OPEN_GAP/2,calib.gap_of_reading(loaded)/2)
    up=point+np.array([0.,0.,rise])
    for half in np.arange(OPEN_GAP/2,present,-res):
        if G.open_cmd(half)<=max(loaded,original):
            continue
        # [src:model] 两指从接触位张开的扫掠以及保持该开度的整段回升都须有净空。
        args=(TIP,FINGER_LEN,calib.FINGER_THICK,res)
        opening=finger_gap(point,point,rotation,shapes,present,half,*args)
        leaving=finger_gap(point,up,rotation,shapes,half,half,*args)
        if all(gap is None or gap>=0 for gap in (opening,leaving)):
            return G.open_cmd(half)
    return original


def supported_placement(ctx,held,pick,dest_xy,ref_xy,start,clearance):
    arm=held.arm
    goal_xy=np.asarray(dest_xy)+pick[:2]-ref_xy
    goal_height=pick[2]+clearance
    measured=[]
    def on_table():
        actual=ctx.arms.fk(arm,ctx.q[arm])[0].numpy().astype(float)
        command=ctx.arms.fk(arm,ctx.tq[arm])[0].numpy().astype(float)
        read=float(ctx.grip[arm])
        # [src:model] 末端须已下移过一块指垫高度，真实夹持位置回到原桌面夹紧高度带、平面偏差不超过一指厚。
        if (start[2]-actual[2]<PAD_H or abs(actual[2]-goal_height)>PAD_H/2 or
                np.linalg.norm(actual[:2]-goal_xy)>calib.FINGER_THICK or read<S.SLIP_READ or
                actual[2]-command[2]<2*held.est.res):
            measured.clear()
            return None
        measured.append((*actual,calib.gap_of_reading(read)))
        # [src:hand-set] 六个连续关节/手指读数都停在同一体素内，且给下压目标仍不动，视作底部得到支撑。
        del measured[:-6]
        if len(measured)==6 and max(np.ptp(measured,axis=0))<=held.est.res:
            return "supported at measured pickup height"
        return None
    return on_table


def carry(ctx, held, wps, carry_bottom, release_bottom, ref_xy, release_cmd, things, target, v=0.015, v_down=0.012, lim=0.05, settle=2, rise=0.06):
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
    if held.plan.loaded_route is not None:
        points = held.plan.loaded_route
        legs = []
        prev = p0
        for i, p in enumerate(points):
            last = i == len(points)-1
            legs.append(("lower" if last else f"carry{i}",prev,p,v_down if last else v))
            prev = p
    ok = True
    for name, pa, pb, vv in legs:
        if np.linalg.norm(pb - pa) < 1e-4:
            continue
        m = Line(arms, a, ctx.q[a], pa, pb, R, 0.0, v=vv, lim=lim, eased=name.startswith("carry") and name != "carry_up", cap=200, what=name)
        if not m.ok:
            qf, okf = arms.solve(a, tuple(pb), R, ctx.q[a], seeds=24, iters=60)
            ok &= bool(okf)
            m = JointMove(qf, 0.0, v=lim, tol=0.02, cap=120, what=name + "_joint")
        m = S.soften_loaded(m,ctx.q[a])
        pick=getattr(held.plan,"support_reference",None)
        if name=="lower" and pick is not None:
            check=supported_placement(ctx,held,pick,wps[-1],ref_xy,pa,release_bottom-TZ)
            supported=yield from ctx.run({a:m},name,until=check)
            if supported:
                ctx.tq[a]=ctx.q[a].clone()
                at=arms.fk(a,ctx.q[a])[0].numpy()
                ctx.note("table supports held member",target.k,np.round(pick,4).tolist(),np.round(at,4).tolist())
        else:
            yield from ctx.run({a:m},name)
    prior=release_cmd
    release_cmd=opening_at_release(ctx,held,prior,rise,things,target)
    if release_cmd!=prior:
        ctx.note("release beyond measured grasp",target.k,a,round(prior,4),round(float(ctx.grip[a]),4),round(release_cmd,4))
    yield from ctx.run({a: Grip(None, release_cmd, min_t=2, cap=6, ramp=0.3, what="let_go")}, "let_go")
    yield from ctx.steps(settle)
    p, _ = arms.fk(a, ctx.q[a])
    p = p.numpy().astype(np.float64)
    yield from ctx.run({a: Line(arms, a, ctx.q[a], p, p + np.array([0.0, 0.0, rise]), R, release_cmd, 0.02, cap=25, what="rise")}, "rise")
    return ok


def _top_below_fingers(events):
    """From the log of one skills.pick: if every try ended 'missed' (the fingers shut on nothing), the lowest fingertip height (above the
    table) at which they closed; else None."""
    plans, outs = [], []
    for e in events:
        if len(e) > 2 and e[1] == "pick plan" and isinstance(e[2], dict):
            plans.append(e[2])
        elif len(e) > 2 and isinstance(e[1], str) and e[1].startswith("pick:"):
            outs.append(e[2] if e[1] == "pick:" else "holding")
    if not plans or len(outs) != len(plans) or any(o != "missed" for o in outs):
        return None
    return min(float(p["pos"][2]) - TZ - TIP * math.cos(math.radians(float(p.get("tilt_deg", 0.0)))) for p in plans)


def touch_cut(ctx, t, top):
    """Thing t's estimate without what lies above `top` (m over the table: the fingers closed there on nothing); its height, grasp height
    and size key follow. -> whether anything was left."""
    est = t.est
    P = est.points[est.points[:, 2] <= TZ + top - 0.5 * est.res]
    # [src:hand-set] fewer hull points left than this: no shape to keep
    if len(P) < 8:
        return False
    new = O.summarise(P, est.res, source=est.source + "+touch", seen=est.height_seen, table_z=est.table_z, mode="shadow", info=dict(est.info))
    new.views = list(getattr(est, "views", []) or [])
    old_h = t.h
    t.est, t.h = new, float(new.height)
    g = grasp_cands(new, [])
    t.zt = g[0].zt if g else _zt_guess(t.h)
    t.top = bool(g) and is_top(g[0], t.h)
    t.size = 0.7 * math.log(max(0.01, new.height)) + 0.3 * math.log(max(0.008, new.size[0]))
    t.info["touch_cuts"] = t.info.get("touch_cuts", 0) + 1
    t.info["h_touch"] = round(t.h, 4)
    ctx.note("touch: top below the fingers", t.k, "height", round(old_h, 3), "->", round(t.h, 3), "grasp", [(round(math.degrees(x.ang)), round(x.zt, 3), round(x.half, 3)) for x in g[:3]])
    return True


def observe_after_empty(ctx,things,t,prompts,arm,top):
    from . import _sort_nesting_dolls_by_size_posture as posture
    yield from _back_out(ctx,arm)
    found = yield from S.see(ctx,prompts,threshold=.25,max_area=20000)
    if not found:
        return "unseen"
    yield from S.scene(ctx)
    found=found[:12]
    ests=yield from S.estimate_all(ctx,found)
    rgb=ctx.rgb("cam_head")
    descs=[descriptor(rgb,f.mask) for f in found]
    claimed=set()
    changes=[]
    for sibling in things:
        if sibling is t:
            continue
        ids=[i for i,e in enumerate(ests) if e.ok and np.linalg.norm(np.asarray(e.centre)-sibling.xy)<SEE_TOL]
        if len(ids)==1 and ids[0] not in claimed:
            claimed.add(ids[0]);changes.append(hist_dist(sibling.desc,descs[ids[0]]))
    if not changes or t.info.get("initial_standing_shape") is None:
        return "identity uncertain"
    # [src:hand-set] 沿用同帧其他已定位成员的最大涂装变化和已有近域的0.1颜色余量。
    matches=[i for i,e in enumerate(ests) if i not in claimed and e.ok and
             np.linalg.norm(np.asarray(e.centre)-t.xy)<.06 and hist_dist(t.desc,descs[i])<=max(changes)+.1]
    if len(matches)!=1:
        return "identity uncertain"
    i=matches[0]
    obs=yield from S.inspect(ctx,found[i],prompts,looks=("top","low"),arm=arm,only_arm=True,protect_subject=True)
    if obs is None or not obs.ok or obs.info.get("suspect"):
        return "no wrist evidence"
    shape=yield from ctx.call(choose_reobserved_shape,obs,np.asarray(ests[i].centre))
    if shape is None or "wrist_height_range" not in shape.info:
        return "no wrist agreement"
    pose=posture.assess(t.info["initial_standing_shape"],shape)[0]
    lo,hi=shape.info["wrist_height_range"]
    shift=np.linalg.norm(t.xy-np.asarray(shape.centre))
    ctx.note("empty grasp wrist evidence",t.k,pose,round(float(shift),4),np.round([lo,hi,top],4).tolist())
    if pose!="upright":
        return pose
    if shift<=shape.res and hi<top:
        return "top confirmed"
    if lo<=top or shift<=shape.res:
        return "no new grasp evidence"
    # [src:measured] 两份腕部外形均高过闭合平面，且中心已移出一格：在当前位置重新解同件的完整抓放。
    t.xy=np.asarray(shape.centre).copy()
    t.found=found[i];t.est=shape;t.precise=True;t.put=None
    t.scene_i=_scene_match(ctx,found[i].mask)
    t.info["scene_all"]=_scene_parts(ctx,found[i].mask)
    return "recenter"


def move_thing(ctx, things, t, step, prompts, only_arm=True, recovery_pick=None, empty_rechecked=False):
    """Measure thing t with a wrist look if it has no precise shape yet, grasp it from above, carry it along the step's path to its
    destination and put it down upright. -> True if it was put down there."""
    arm, dst = step.arm, np.asarray(step.dst, dtype=np.float64)
    if not t.precise:
        yield from measure(ctx, t, prompts, arm)
    est = t.est
    others = others_of(ctx, things, skip=t)
    cands = recovery_pick[0] if recovery_pick else grasp_cands(est, others, place_xy=dst)
    if not cands:
        cands = grasp_cands(est, [], place_xy=None)
    if not cands and not t.info.get("remeasured"):
        # no width of its hull fits the open hand: a hull carved from one low look can take in a neighbour behind it (as wide as the hand
        # all the way up). Measure it once more, from other sides and from above, before giving up on it.
        t.info["remeasured"] = 1
        ctx.note("no grasp for", t.k, "- measured again from other sides and from above")
        yield from measure(ctx, t, prompts, arm, looks=REMEASURE_LOOKS, azims=REMEASURE_AZIMS)
        est = t.est
        cands = grasp_cands(est, others, place_xy=dst) or grasp_cands(est, [], place_xy=None)
    if not cands:
        ctx.note("no grasp for", t.k)
        return False
    pre_d = 0.08  # [src:model] 通用抓取规划器的默认预抓距离
    if recovery_pick is not None:
        cands, pre_d = recovery_pick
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

    def anchor_routes(actual, current):
        from . import _sort_nesting_dolls_by_size_detour as detour
        start = np.asarray(current.centre)
        offset = actual[:2]-start
        clutter = clutter_of(ctx,things)
        def choices(name,path):
            h = path_bottom(t,path,things,clutter)+.01
            stages = [(name, h, [(p,h) for p in path[1:]])]
            shaped = local_levels(t,path,things,clutter)
            if shaped is not None:
                stages.append((name+" segmented", *shaped))
            for label, lift_by, levels in stages:
                p = [actual + [0.,0.,lift_by]]
                p.extend(np.r_[np.asarray(xy)+offset,actual[2]+hgt] for xy,hgt in levels)
                p.append(np.r_[dst+offset, actual[2]+rel_b-TZ])
                yield label,p
        yield from choices("current path",[start,*wps[1:]])
        circles = [(np.asarray(p),t.r+.012+r,h) for p,r,h in others_of(ctx,things,skip=t)]
        xb = (min(start[0],dst[0]),max(start[0],dst[0]))
        yb = (min(LANE_Y_MIN,start[1],dst[1]),max(.10,start[1],dst[1]))
        lower = detour.route(start,dst,circles,cb-CARRY_CLEAR,xb,yb,current.res)
        if lower is not None:
            yield from choices("lower detour",lower[0])

    # [src:model] 下放时横梁会扫到的已看见的同套件，使用它们最近一次放置或量测的中心。
    from ..release_envelope import profile
    neighbours = [(np.asarray(m.xy),m.r,m.h) for m in things if m is not t]
    shapes=[]
    for member in things:
        if member is t or not member.precise or member.est is None:
            continue
        item=profile(member.est,member.xy)
        if item is not None:
            shapes.append(item)
    def mark_release(grasps, reference):
        for grasp in grasps:
            grasp.info["release_sweep"] = (dst-reference.centre, rel_b-TZ, lift, reference.res, neighbours,shapes)
        return grasps
    mark_release(cands, est)
    if recovery_pick is None and cb>step.bottom+est.res and cands:
        # [src:measured] 若原行计划假定已腾开的走廊实际还有高物，先验当前高度的整条带载路径。
        old=yield from ctx.call(G.plan_pick,ctx.arms,cands,ctx.q.clone(),(arm,),(),lift=lift,cam=ctx.head,
                                other_mask=other_mask,obstacles=ob,reach=reach,pre_d=pre_d,pool="cpu")
        if old is None:
            from . import _sort_nesting_dolls_by_size_detour as detour
            prev_wps,old_bottom=wps,cb
            envelope=t.r+.012  # [src:model] 沿用 _seg_height 的带载指体外包络。
            circles=[(np.asarray(p),envelope+r,h) for p,r,h in others]
            # [src:measured] 折线不得超出已取得的工作区横向范围。
            xb=min(p[0] for p in wps),max(p[0] for p in wps)
            # [src:model] 后侧路线使用 move_options 的原桌面走廊上界；原始端点总包含在内。
            yb=min(LANE_Y_MIN,ref[1],dst[1]),max(.10,ref[1],dst[1])
            low=yield from ctx.call(detour.route,ref,dst,circles,cb-CARRY_CLEAR,xb,yb,est.res,pool="cpu")
            alt=None
            if low is not None:
                wps=low[0]
                cb=path_bottom(t,wps,things,clutter_of(ctx,things))
                carry_b,lift=TZ+cb,cb+.01  # [src:hand-set] 与原搬运动作同一离桌余量。
                if cb<old_bottom-est.res:
                    alt=yield from ctx.call(G.plan_pick,ctx.arms,cands,ctx.q.clone(),(arm,),(),lift=lift,cam=ctx.head,
                                            other_mask=other_mask,obstacles=ob,reach=reach,pre_d=pre_d,pool="cpu")
            if alt is None:
                wps,cb=prev_wps,old_bottom
                carry_b,lift=TZ+cb,cb+.01
            ctx.note("current route before grasp",t.k,arm,round(old_bottom,3),round(cb,3),bool(alt))
    mark_release(cands, est)
    ctx.note("move", t.k, step.kind, "from", np.round(ref, 3).tolist(), "to", np.round(dst, 3).tolist(), "via", [np.round(w, 3).tolist() for w in wps[1:-1]],
             "arm", arm, "carry_bottom", round(cb, 3), "planned", round(step.bottom, 3),
             "grasps", [(round(math.degrees(g.ang)), round(g.zt, 3), round(g.half, 3)) for g in cands[:4]])
    # skills.pick goes to the pre-grasp with a joint move: from a hand low over the table (after a put-down) that can sweep through a
    # neighbour, so back out first when the straight joint path is not clear of the other things
    if not _idle(ctx, arm):
        plan0 = yield from ctx.call(G.plan_pick, ctx.arms, cands, ctx.q.clone(), (arm,), (), lift=lift, cam=ctx.head, other_mask=other_mask,
                                    obstacles=ob, reach=reach, pre_d=pre_d, pool="cpu")
        if plan0 is not None and not ctx.arms.path_clear(arm, ctx.q[arm], plan0.q_pre, obstacles=ob, obstacle_margin=0.015):
            ctx.note("back out before the pre-grasp")
            yield from S.retreat(ctx, arm)
    i0 = len(ctx.log)
    held = yield from S.pick(ctx, est, arm=arm, only_arm=only_arm, cands=cands, lift=lift, retries=1, other_mask=other_mask, obstacles=ob,
                             pre_d=pre_d, v_move=0.16, v_down=0.016, v_end=0.008, v_lift=0.014, soft_lift=True, retreat_empty=True, anchor_routes=anchor_routes, reach=reach, relook=prompts, regrasp=lambda e: mark_release(grasp_cands(e, others_of(ctx, things, skip=t), place_xy=dst), e))
    if recovery_pick is not None and held is None:
        return False
    if held is None and len(ctx.log) > i0 and str(ctx.log[-1][1]).startswith("pick: no reachable grasp"):
        lean = grasp_cands(est, others, place_xy=dst, lean_top=True) or grasp_cands(est, [], place_xy=None, lean_top=True)
        mark_release(lean, est)
        if lean:  # no upright hand reaches its top: a leaning one
            ctx.note("pick: leaning hands allowed for", t.k)
            i0 = len(ctx.log)
            held = yield from S.pick(ctx, est, arm=arm, only_arm=only_arm, cands=lean, lift=lift, retries=1, other_mask=other_mask, obstacles=ob,
                                     v_move=0.16, v_down=0.016, v_end=0.008, v_lift=0.014, soft_lift=True, retreat_empty=True, anchor_routes=anchor_routes, reach=reach, relook=prompts,
                                     regrasp=lambda e: mark_release(grasp_cands(e, others_of(ctx, things, skip=t), place_xy=dst, lean_top=True), e))
    if held is None and len(ctx.log) > i0 and str(ctx.log[-1][1]).startswith("pick: no reachable grasp"):
        if recovery_pick is None:
            ctx.mem.setdefault("reach_repair", {})[t.k] = (step, ctx.log[-1][-1] is True)
            ctx.note("request reach repair", arm, t.k)
        return False
    if held is None:
        # every try missed with the fingers shut on nothing: the top is lower than where they closed (a wrist hull can come out several
        # cm too tall, and every grasp planned from it then closes over the head). Cut the height down to there and grasp again.
        top = _top_below_fingers(ctx.log[i0:])
        # [src:hand-set] a cut of less than 4 mm (about one hull voxel) is no cut
        if top is None or t.info.get("touch_cuts", 0) >= 1 or not TOUCH_KEEP * t.h <= top < t.h - 0.004:
            return False
        evidence="repeat without new evidence" if empty_rechecked else (yield from observe_after_empty(ctx,things,t,prompts,arm,top))
        ctx.note("empty grasp height decision",t.k,evidence)
        if evidence=="recenter":
            return (yield from move_thing(ctx,things,t,step,prompts,only_arm=only_arm,empty_rechecked=True))
        if evidence!="top confirmed":
            if recovery_pick is None:
                ctx.mem.setdefault("reach_repair",{})[t.k]=(step,False)
                ctx.note("request reach repair",arm,t.k)
            return False
        if not touch_cut(ctx, t, top):
            return False
        small_left = ctx.mem.get("row_small_left")
        plan = ctx.mem.get("row_plan")
        if small_left is not None and plan is not None and ordered(things, small_left) != list(plan["order"]):
            ctx.note("touch: the size order changed; the row is planned again", list(plan["order"]), "->", ordered(things, small_left))
            ctx.mem["row_abort"] = True
            return False
        est = t.est
        cands = grasp_cands(est, others_of(ctx, things, skip=t), place_xy=dst) or grasp_cands(est, [], place_xy=None)
        if not cands:
            return False
        ref = np.array(est.centre, dtype=np.float64)
        mark_release(cands, est)
        held = yield from S.pick(ctx, est, arm=arm, only_arm=only_arm, cands=cands, lift=lift, retries=1, other_mask=other_mask, obstacles=ob,
                                 v_move=0.16, v_down=0.016, v_end=0.008, v_lift=0.014, soft_lift=True, retreat_empty=True, anchor_routes=anchor_routes, reach=reach, relook=prompts,
                                 regrasp=lambda e: mark_release(grasp_cands(e, others_of(ctx, things, skip=t), place_xy=dst), e))
        if held is None:
            return False
    ref = np.array(held.est.centre, dtype=np.float64)
    wps = [ref] + wps[1:]
    zt = float(held.plan.g.zt)
    near_top = max([oh for oxy, orad, oh in others if np.linalg.norm(np.asarray(oxy) - dst) < 0.30] + [0.0])
    # the fingertips over its own top and over the things around before the hand moves sideways
    rise = max(0.05, float(held.est.height) - zt + 0.02, near_top + 0.025 - zt - 0.004)
    v_carry = CARRY_V
    ok = yield from carry(ctx, held, wps[1:], carry_b, rel_b, ref, G.open_cmd(held.plan.g.half), things, t, v=v_carry, rise=rise)
    if not ok:
        ctx.note("carry: a leg was not followed exactly (joint-move fallback)", t.k)
    moved_to(ctx, t, held.est, dst, ref)
    t.put = np.array(dst, dtype=np.float64)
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
        if ctx.mem.get("row_abort") or ctx.mem.get("reach_repair"):  # the size order changed (touch_cut): the remaining moves are for the old row
            for j in pending:
                failed.add(j.jid)
            break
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
            got = yield from S.wait_until(ctx, lambda: bool(ctx.mem.get("reach_repair")) or bool(dead()) or any(_claim(ctx, arm, j.lo, j.hi) for j in ready()), max_steps=800)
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
        if ctx.mem.get("reach_repair"):
            failed.add(j.jid)
            continue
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


def choose_reobserved_shape(est, xy, current_head=False):
    """比较当前头腕交集和两幅新腕图交集，查看外形能解释多少实测轮廓。"""
    if est is None:
        return None
    wrists = [v for v in est.views if v.name in ("top","low") and not v.truncated]
    if len(wrists) != 2 or set(v.name for v in wrists) != {"low","top"}:
        return None
    wrists.sort(key=lambda v: v.name != "top")
    # [src:measured] 顶视椎给出有限的平面范围，斜视在这个范围内测高。
    pair = O.from_views(wrists, res=est.res, guess_height=est.info.get("h_mono") or est.height)
    pair.views = wrists
    if current_head:
        head=next((v for v in est.views if v.name=="head"),None)
        if head is not None and pair.ok:
            projected=O.cone_region(head.cam,pair.points,head.mask.shape,dilate=0)
            # [src:calib] 初始头图已有标定的像素余量；检查腕腕交集的真实投影能否留在同一个名词掩码。
            common=np.count_nonzero(projected&O.dil(head.mask,head.dilate))
            fit=common/max(1,np.count_nonzero(projected))
            est.info["initial_head_support"]=(round(est.height,4),round(pair.height,4),round(fit,3))
            # [src:hand-set] 八成外形须仍在固定头相机见过的同一件内；外溢太多就保留头腕交集。
            if fit<.8:
                return est
            pair.views=[head,*wrists]
    best, best_fit = None, 0.0
    fitted_heights = []
    for e in (est, pair):
        if not e.ok or not e.height_seen or np.linalg.norm(np.asarray(e.centre)-xy) >= 0.05:  # [src:hand-set] 沿用 measure 的身份关联距离
            continue
        if not grasp_cands(e, []):
            continue
        fits = []
        for v in wrists:
            mask = O.cone_region(v.cam, e.points, v.mask.shape, dilate=v.dilate)
            fits.append(float((mask & v.mask).sum()) / max(1, (mask | v.mask).sum()))
        fit = min(fits)
        # [src:hand-set] 两幅腕图里重投影轮廓各自至少过半重合。
        if fit > 0.5:
            fitted_heights.append(e.height)
            if fit > best_fit:
                best, best_fit = e, fit
    if len(fitted_heights) == 2:
        # [src:measured] 俯腕+斜腕以及头+腕两次重建都与两张实拍重合，保留其高差和两格体素余量。
        best.info["wrist_height_range"] = (min(fitted_heights)-2*est.res,max(fitted_heights)+2*est.res)
    return best


def measured_family_look(est,xy,prompts):
    if est is None:return None
    images=est.info.pop("images",{})
    views={v.name:v for v in est.views if v.name in ("low","top") and not v.truncated}
    if set(views)!={"low","top"} or set(images)!={"low","top"}:return None
    details={r["kind"]:r for r in est.info.get("looks",[]) if "prompt" in r}
    if "low" not in details:return None
    low=views["low"]
    # [src:calib] 标定相机投影的重力轴，沿这条轴比较完整的同视角剪影，消除物件绝对大小。
    pivot=np.r_[xy,TZ+.5*est.height]
    u,v,depth=low.cam.project(np.stack([pivot,pivot+[0.,0.,.02]]))
    axis=np.array([u[1]-u[0],v[1]-v[0]])
    if min(depth)<=0 or np.linalg.norm(axis)<1:return None
    axis/=np.linalg.norm(axis);side=np.array([-axis[1],axis[0]])
    vs,us=np.nonzero(low.mask);pts=np.column_stack((us,vs));h=pts@axis;across=pts@side
    # [src:hand-set] 取可见高度的四个等分，剪去单个边缘像素的影响；每段保留色彩直方图。
    bottom,top=np.quantile(h,[.01,.99])
    if top<=bottom:return None
    boundaries=np.linspace(bottom,top,5);widths=[];colours=[]
    for lo,hi in zip(boundaries,boundaries[1:]):
        use=(h>=lo)&(h<=hi)
        if np.count_nonzero(use)<20:return None
        left,right=np.quantile(across[use],[.02,.98])
        widths.append((right-left)/(top-bottom))
        band=np.zeros_like(low.mask);band[vs[use],us[use]]=True
        colours.append(descriptor(images["low"],band))
    return (np.asarray(widths),colours,descriptor(images["top"],views["top"].mask),
            details["low"]["prompt"] in prompts,float(details["low"]["elev"]))


def family_outlier(items):
    evidence=[t.info.get("family_look") for t in items]
    if any(v is None for v in evidence) or not evidence[-1][3]:return None,[]
    # [src:calib] 斜视的投影长宽随仰角变化，只有全组按同一仰角成像时才作横向比较。
    if np.ptp([v[4] for v in evidence])>1:return None,[]
    votes=[];n=len(items)
    for channel in range(3):
        gap=np.zeros((n,n))
        for i,j in itertools.combinations(range(n),2):
            a,b=evidence[i][channel],evidence[j][channel]
            if channel==0:delta=np.mean(np.abs(a-b))
            elif channel==1:delta=np.mean([hist_dist(x,y) for x,y in zip(a,b)])
            else:delta=hist_dist(a,b)
            gap[i,j]=gap[j,i]=delta
        score=np.array([np.median(np.delete(row,i)) for i,row in enumerate(gap)])
        order=np.argsort(score);bad=int(order[-1]);peers=list(order[:-1])
        spread=[gap[a,b] for a,b in itertools.combinations(peers,2)]
        # [src:measured] 离群者连最近同伴都比其余成员的典型距离远，且最高差异超过本组通常的相邻分差。
        winner=bad if (min(gap[bad,i] for i in peers)>np.median(spread) and
                        score[bad]-score[order[-2]]>np.median(np.diff(score[order]))) else None
        votes.append(winner)
    # [src:common-sense] 斜拍的无量纲轮廓与至少一个视角的实物涂装同时指向同一离群件才更换。
    bad=votes[0]
    return (bad if bad is not None and bad in votes[1:] else None),votes


def measure(ctx, t, prompts, arm, looks=LOOKS, azims=None):
    """Wrist look(s) at thing t with `arm` (only that arm moves): its precise shape. -> True if the look gave one."""
    from . import _sort_nesting_dolls_by_size_dome as dome
    from . import _sort_nesting_dolls_by_size_bearing as bearing
    def needs_top(e):
        if bearing.measured_axis(e) is None:
            return True
        # [src:model] 两次测中心的平面差超过指垫尖端半宽，需从俯视重新定夹线。
        return np.linalg.norm(np.asarray(e.centre)-t.xy)>.0055
    extra=needs_top if looks==LOOKS else None
    neighbours=[item.est for item in ctx.mem.get("row_things",[]) if item is not t and item.precise and item.est is not None]
    compare=ctx.mem.get("collect_family_views",False)
    if compare:
        looks=("low","top")
        extra=None
    est=t.info.pop("recount_view",None)
    if est is None:
        est=yield from S.inspect(ctx,t.found,prompts,looks=looks,arm=arm,only_arm=True,azims=azims,
                                 protect_subject=True,need_top=extra,measured_neighbours=neighbours,cross_masks=True,keep_images=compare)
    if compare:
        t.info["family_look"]=yield from ctx.call(measured_family_look,est,t.xy,prompts,pool="cpu")
    if ctx.mem.get("measuring_initial_set") and est is not None:
        t.info["initial_scale_views"]=tuple(est.views)
    corrected=None
    observed_axis=None
    if est is not None and est.ok and est.height_seen:
        observed_axis=yield from ctx.call(bearing.measured_axis,est,pool="cpu")
        if any(v.name=="top" for v in est.views):
            checked=yield from ctx.call(choose_reobserved_shape,est,np.array(t.xy),ctx.mem.get("measuring_initial_set",False))
            support=est.info.get("initial_head_support")
            if support is not None:
                ctx.note("initial head support for wrist shape",t.k,*support)
            t.info.pop("wrist_height_range",None)
            if checked is not None:
                est=checked
                if "wrist_height_range" in checked.info:
                    t.info["wrist_height_range"] = checked.info["wrist_height_range"]
                    ctx.note("two reconstructions of height",t.k,np.round(t.info["wrist_height_range"],4).tolist())
            ctx.note("initial pinch cross-check",t.k,checked is not None)
        corrected=yield from ctx.call(dome.adjust,est,pool="cpu")
        if corrected is not None:
            ctx.note("rounded cap geometry",t.k,round(est.height,4),round(corrected.height,4))
            est=corrected
    if est is not None and est.ok and est.height > 0.02 and est.height_seen > 0 and np.linalg.norm(np.array(est.centre) - t.xy) < 0.05:
        if corrected is not None and "checked_cap_size" not in t.info and "first_head_size" in t.info:
            t.info["checked_cap_size"]=(est.height,est.res)
        if observed_axis is not None:
            # [src:measured] 多视角同一最大截圆确实落在各实拍轮廓内，只校正夹取的横向轴。
            est.info["validated_axis_offset"]=np.asarray(observed_axis)-np.asarray(est.centre)
            ctx.note("validated grasp centre",t.k,np.round(est.centre,4).tolist(),np.round(observed_axis,4).tolist())
        t.est, t.precise, t.put = est, True, None  # measured where it stands now
        if "initial_standing_shape" not in t.info and not est.info.get("suspect"):
            from . import _sort_nesting_dolls_by_size_posture as posture
            ref = posture.profile(est, [0., 0., 1.])
            if ref is not None:
                t.info["initial_standing_shape"] = ref
        t.xy, t.h = np.array(est.centre, dtype=np.float64), float(est.height)
        t.r = float(np.clip(0.5 * max(est.size[0], 0.8 * t.r * 2), *R_SANE))
        t.size = 0.7 * math.log(max(0.01, est.height)) + 0.3 * math.log(max(0.008, est.size[0]))
        t.info["h_precise"] = round(float(est.height), 4)
        g = grasp_cands(est, [])
        t.zt = g[0].zt if g else _zt_guess(t.h)
        t.top = bool(g) and is_top(g[0], t.h)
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
    ctx.mem["measuring_initial_set"]=True
    try:
        n, _, _ = yield from run_jobs(ctx, left + right)
    finally:
        ctx.mem.pop("measuring_initial_set",None)
    ctx.note("measured", n, "of", len(things), [(t.k, round(t.h, 3), round(t.r, 3), round(t.size, 3), t.precise) for t in things])


def check_family_sizes(ctx,things):
    from . import _sort_nesting_dolls_by_size_family_scale as family_scale
    # [src:measured] 同一套中只有独立看清头顶的成员提供比例参考。
    references=[(t.k,t.est) for t in things if t.precise and "checked_cap_size" in t.info]
    for t in things:
        views=t.info.pop("initial_scale_views",())
        if "checked_cap_size" in t.info or len(references)<2 or len(views)<2:
            continue
        val,details=yield from ctx.call(family_scale.from_family,references,views,t.found,t.est,pool="cpu")
        ctx.note("size from same family outlines",t.k,val,details)
        if val is not None:
            # [src:measured] 借来的轮廓只确定排列中的高度范围，夹持仍用本件原有实测。
            t.info["family_size_range"]=val


def new_members(previous,seen,n):
    if len(seen)!=n or not previous:
        return []
    used=set()
    for item in previous:
        # [src:measured] 用原成员最近一次放置/量测和已有终检匹配范围，必须能逐一确认。
        near=[j for j,t in enumerate(seen) if np.linalg.norm(t.xy-item.xy)<.06]
        if len(near)!=1 or near[0] in used:
            return []
        used.add(near[0])
    return [t for j,t in enumerate(seen) if j not in used]


def confirmed_views(obs):
    if obs is None or not obs.ok or not obs.height_seen or obs.info.get("suspect"):
        return False
    views=[v for v in obs.views if v.name in ("top","low") and not v.truncated]
    if len(views)!=2 or {v.name for v in views}!={"top","low"}:
        return False
    for view in views:
        actual=view.mask
        predicted=O.cone_region(view.cam,obs.points,actual.shape,dilate=view.dilate)
        # [src:hand-set] 两个腕视角的轮廓与所得物体的重投影各自须过半重合。
        if (predicted&actual).sum()<=.5*(predicted|actual).sum():
            return False
    return True


def uncover(ctx,things,plan,prompts,n,grid):
    jobs=plan_jobs(ctx,plan,things,prompts)
    finished=set()
    pending=list(jobs)
    while pending:
        ready=[]
        for j in pending:
            if all(d in finished for d in j.deps) and all(other.arm!=j.arm for other in ready):
                ready.append(j)
        if not ready:
            return None
        # 只移动已观察到、有完整抓放路径的成员；每次腾出新视野，先查指令中的缺件。
        # 临时揭挡的搬运动作也用正式执行器，原分派抓不到时就地重求同件抓法。
        indices={j.jid for j in ready}
        wave=dict(plan,steps=[replace(s,deps=()) for s in plan["steps"] if s.i in indices])
        ctx.mem["row_plan"]=plan
        moved,done,failed=yield from execute_row(ctx,wave,things,prompts,grid)
        pending=[j for j in pending if j not in ready]
        finished.update(done)
        if not moved:
            return None
        seen=yield from find_set(ctx,prompts,n)
        for known in things:
            known.scene_i=_scene_match(ctx,known.found.mask)
            known.info["scene_all"]=_scene_parts(ctx,known.found.mask)
        fresh=new_members(things,seen,n)
        accepted=bool(fresh)
        for t in fresh:
            # [src:measured] 同套成员的原图涂装差异提供当前容差，单幅通用名词掩码须经双腕核对。
            spread=max((hist_dist(x.desc,y.desc) for i,x in enumerate(things) for y in things[i+1:]),default=0.)
            if min(hist_dist(t.desc,x.desc) for x in things)>spread+.1:
                accepted=False;break
            obs=yield from S.inspect(ctx,t.found,prompts,looks=("top","low"),arm=int(t.xy[0]>0),only_arm=True)
            if not confirmed_views(obs):
                accepted=False;break
            t.info["recount_view"]=obs
        ctx.note("recount after clearing sight",len(things),len(seen),[t.k for t in fresh],accepted)
        if failed and not accepted:
            return None
        if accepted:
            reusable=[]
            for candidate in seen:
                if "recount_view" in candidate.info:
                    reusable.append(candidate.k)
                    continue
                old=[t for t in things if np.linalg.norm(t.xy-candidate.xy)<.06]
                if len(old)!=1 or not old[0].precise or old[0].est is None:
                    continue
                # [src:measured] 上一次腕部外形投到本次头图，须有过半重合，兼用于放下后的位置核实。
                stored=old[0].est
                projected=ctx.head.silhouette(stored.points,dilate=2)
                actual=candidate.found.mask
                if (projected & actual).sum()>.5*(projected | actual).sum():
                    candidate.info["recount_view"]=stored
                    reusable.append(candidate.k)
            ctx.note("reused wrist shapes after uncover",reusable)
            return seen
    return None


def doubtful_member(things,prompts):
    # [src:instruction] 前两个头图词是指令名词及其直接同义词。单个宽泛名词要有同套外观或腕图支持。
    # [src:measured] 只比较当前掩码的外观；不预设任务物体是什么颜色。
    doubtful=[]
    for t in things:
        specific=prompts[:2]
        colour=t.found.info.get("colour")
        if t.precise or t.found.prompt in specific or not colour:
            continue
        others=[o for o in things if o is not t]
        if len(others)<2 or not all(o.found.prompt in specific and o.found.info.get("colour") and
                                    o.found.info["colour"]!=colour for o in others):
            continue
        doubtful.append(t)
    return doubtful[0] if len(doubtful)==1 else None


def plan_jobs(ctx, plan, things, prompts):
    jobs = []
    for s in plan["steps"]:
        xs = [s.src[0], s.dst[0]] + [w[0] for w in s.path]
        jobs.append(Job(s.i, s.arm, min(xs) - 0.05, max(xs) + 0.05, s.deps, (lambda s=s: move_thing(ctx, things, things[s.k], s, prompts, True))))
    return jobs


def recover_route(ctx, things, step, grid):
    """两臂退开后，用眼前量到的物体和当前关节，检查另一只手、不同预抓点和可交接的空位。"""
    t = things[step.k]
    ref = np.asarray(t.est.centre)
    dest = np.asarray(step.dst)
    others = others_of(ctx, things, skip=t)
    clutter = clutter_of(ctx, things)
    ob, mask = S.obstacles_except(ctx, t.found.mask)
    ob = ob if len(ob) else None
    pos = {u.k: u.xy for u in things}
    rs = {u.k: u.r for u in things}
    targets = dict(enumerate(ctx.mem["row_plan"]["targets"]))
    # [src:hand-set] 在两手工作区交界靠近原搬运路线的位置先试三个空位。
    middle = (ref + dest) / 2
    middle[0] = 0.0  # [src:model] 双臂共用的桌面中线
    stops = _spots(t.k, pos, rs, targets, clutter, middle, limit=3)
    for dst in [dest] + stops:
        relay = not np.array_equal(dst, dest)
        if _blocked(dst, rs[t.k], pos, rs, skip={t.k}):
            continue
        if relay:
            hs = {u.k: clearance_height(u) for u in things}
            zts = {u.k: u.zt for u in things}
            if not move_options(t.k, dst, dest, pos, rs, hs, zts, clutter, grid, upright_top=False):
                continue
        routes = [[ref] + list(step.path) + [dst]] if not relay else []
        routes.extend(([ref, dst], [ref, np.array([ref[0], dst[1]]), dst], [ref, np.array([dst[0], ref[1]]), dst]))
        seen = set()
        for path in routes:
            path = [p for i,p in enumerate(path) if i == 0 or not np.allclose(p,path[i-1])]
            key = tuple(map(tuple,path))
            if key in seen or len(path) < 2:
                continue
            seen.add(key)
            cb = path_bottom(t, path, things, clutter)
            # [src:hand-set] 搬运和释放使用 move_thing 的相同离桌余量。
            lift = cb + 0.01
            def reach(p):
                off = p[:2] - ref
                return [np.r_[q+off, cb+p[2]] for q in path[1:]] + [np.r_[dst+off, p[2]+0.004]]
            for arm in (1-step.arm, step.arm):
                dx, dy = ref - ctx.arms.base[arm,:2].numpy()
                # [src:model] 合爪线垂直肩到物体的方向时，腕可沿伸臂方向倾斜。
                tangent = math.atan2(dy, dx) + math.pi / 2
                gs = grasp_cands(t.est, others, dst, lean_top=True, headings=(tangent,) + HEADINGS)
                # [src:hand-set] 伸臂边缘允许向前后多倾斜到 30 度。预抓点至少留出指垫越过物体顶部的距离。
                for g in gs:
                    g.tilts = tuple(math.radians(v) for v in (0, 10, -10, 20, -20, 30, -30))
                for pre in (0.08, 0.04):  # [src:hand-set] 默认八厘米，受限时试四厘米
                    usable = gs if pre == 0.08 else [g for g in gs if g.zt + pre * math.cos(math.radians(30)) > t.h + t.est.res]
                    if not usable:
                        continue
                    plan = yield from ctx.call(G.plan_pick, ctx.arms, usable, ctx.q.clone(), (arm,), (), lift=lift,
                                               cam=ctx.head, other_mask=mask, obstacles=ob, pre_d=pre, reach=reach, pool="cpu")
                    if plan is not None:
                        new = Step(step.i,t.k,ref,dst,"stage" if relay else step.kind,arm,path[1:-1],cb)
                        ctx.note("reach repair route", t.k, arm, new.kind, pre, round(cb,3))
                        return new, ([plan.g], pre)
    return None


def execute_row(ctx, plan, things, prompts, grid):
    result, done, failed = yield from run_jobs(ctx, plan_jobs(ctx, plan, things, prompts))
    repairs = ctx.mem.pop("reach_repair", {})
    if ctx.mem.get("row_abort"):
        return result, done, failed
    for k, (step, all_tried) in repairs.items():
        route = None if all_tried else (yield from recover_route(ctx, things, step, grid))
        if route is None:
            # 旧轮廓的抓法全无解，从另一只手的腕相机重新量，再求解。
            yield from measure(ctx, things[k], prompts, 1-step.arm, looks=REMEASURE_LOOKS, azims=REMEASURE_AZIMS)
            if ordered(things, ctx.mem["row_small_left"]) != list(plan["order"]):
                ctx.mem["row_abort"] = True
                break
            yield from _back_out(ctx, 1-step.arm)
            route = yield from recover_route(ctx, things, step, grid)
        if route is None:
            ctx.note("reach repair unresolved", k)
            order = ordered(things, ctx.mem["row_small_left"])
            offsets = np.r_[0.0, np.cumsum(_pitches([things[j].r for j in order]))]
            # [src:measured] 如果这一件已经可以留在合序的行内，按它实测的位置确定整行。
            x0 = things[k].xy[0] - offsets[order.index(k)]
            if x0 >= RT.RX[0] and x0 + offsets[-1] <= RT.RX[-1]:
                grid_args = ([u.xy for u in things], [u.r for u in things], [clearance_height(u) for u in things],
                             [u.zt for u in things], order, clutter_of(ctx, things), grid)
                anchored = yield from ctx.call(plan_row, *grid_args, keep_row=(things[k].xy[1], x0),
                                               upright_top=False, tops={u.k for u in things if u.top}, pool="cpu")
                if anchored is not None and k in anchored["stay"]:
                    ctx.mem["row_plan"] = anchored
                    ctx.note("reach repair anchored row", k)
                    break
            continue
        new, pick = route
        ok = yield from move_thing(ctx, things, things[k], new, prompts, recovery_pick=pick)
        yield from _back_out(ctx, new.arm)
        ctx.note("reach repair placed", k, new.arm, bool(ok))
        result += bool(ok)
        if ok and np.array_equal(new.dst, step.dst):
            failed.discard(step.i)
            done.add(step.i)
    return result, done, failed


def checked_order(keys,head,heights,wrist=None):
    initial=sorted(keys,key=keys.get)
    trusted=sorted(heights,key=lambda k:heights[k][0])
    # [src:hand-set] 同图中其余至少三件的头部估高和腕部测高全同序时才校核未测准的一件。
    reliable=len(trusted)>=3 and all(head[a][0]<head[b][0] for a,b in zip(trusted,trusted[1:]))
    ranges=dict(wrist or {})
    ranges.update({k:(v-r,v+r) for k,(v,r) in heights.items()})
    required={k:set() for k in initial}
    for a,b in itertools.combinations(initial,2):
        if a in heights and b in heights:
            va,ra=heights[a];vb,rb=heights[b]
            if abs(va-vb)<=ra+rb:
                continue
            smaller,larger=(a,b) if va<vb else (b,a)
        elif a in heights and b in ranges and ranges[b][0]>ranges[a][1]:
            # [src:measured] 未看到完整圆顶时，已见到的高度仍能表明它比另一件完整圆顶高。
            smaller,larger=a,b
        elif b in heights and a in ranges and ranges[a][0]>ranges[b][1]:
            smaller,larger=b,a
        elif reliable and (a in heights or b in heights):
            dh=head[a][0]-head[b][0];dw=head[a][1]-head[b][1]
            if dh*dw<=0:
                continue
            smaller,larger=(a,b) if dh<0 else (b,a)
        else:
            continue
        required[larger].add(smaller)
    left=list(initial);ordered=[]
    while left:
        k=next((k for k in left if not (required[k]&set(left))),None)
        if k is None:
            return initial
        ordered.append(k);left.remove(k)
    return ordered


def ordered(things, small_left):
    """Thing indices from the row's left end (-x) to its right end."""
    keys={t.k:t.size for t in things}
    head={t.k:t.info["first_head_size"] for t in things if "first_head_size" in t.info}
    h={t.k:t.info["checked_cap_size"] for t in things if "checked_cap_size" in t.info}
    wrist={t.k:t.info["wrist_height_range"] for t in things if "wrist_height_range" in t.info and not t.info.get("touch_cuts")}
    # [src:measured] 与圆顶测量同用高度及误差区间，重叠时不靠该测量分先后。
    for t in things:
        if t.k not in h and "family_size_range" in t.info:
            low,high=t.info["family_size_range"]
            h[t.k]=((low+high)/2,(high-low)/2)
    o=checked_order(keys,head,h,wrist) if len(head)==len(things) else sorted(keys,key=keys.get)
    return o if small_left else o[::-1]


def check_row(things, order):
    """The row as it is believed to stand now: y spread, x steps between neighbours."""
    P = np.array([things[k].xy for k in order])
    return {"dy": round(float(P[:, 1].max() - P[:, 1].min()), 3), "dx": np.round(np.diff(P[:, 0]), 3).tolist()}


def make_plan(ctx, things, order, grid, keep_row=None):
    clutter = clutter_of(ctx, things)
    ban = {k: tuple(v) for k, v in ctx.mem.get("row_ban", {}).items() if v}
    tops = {t.k for t in things if t.top}
    zts = [t.zt if t.zt > 0 else _zt_guess(t.h) for t in things]
    base = ([t.xy for t in things], [t.r for t in things], [clearance_height(t) for t in things], zts, order)
    plan = yield from ctx.call(plan_row, *base, clutter, grid, keep_row, ban=ban, tops=tops, pool="cpu")
    if plan is None and keep_row is not None:
        plan = yield from ctx.call(plan_row, *base, clutter, grid, None, ban=ban, tops=tops, pool="cpu")
    if plan is None:  # look harder: more candidate rows, more relay spots
        plan = yield from ctx.call(plan_row, *base, clutter, grid, None, 500, 40, ban=ban, tops=tops, pool="cpu")
    if plan is None:  # a thing held by its top may lean the hand after all
        plan = yield from ctx.call(plan_row, *base, clutter, grid, keep_row, 500, 40, upright_top=False, ban=ban, tops=tops, pool="cpu")
        if plan is not None:
            ctx.note("row: planned with leaning hands for things held by the top")
    if plan is None:
        ctx.note("no row plan; inputs", [(np.round(t.xy, 3).tolist(), round(t.r, 3), round(t.h, 3), round(z, 3)) for t, z in zip(things, zts)], order,
                 [(np.round(c, 3).tolist(), round(r, 3), round(h, 3)) for c, r, h in clutter])
        # the coarse shapes of the other things are generous (single head view + monocular height): try with them shrunk, then without
        small = [(c, 0.6 * r, h) for c, r, h in clutter]
        plan = yield from ctx.call(plan_row, *base, small, grid, None, 200, 25, upright_top=False, ban=ban, tops=tops, pool="cpu")
        if plan is None:
            plan = yield from ctx.call(plan_row, *base, [], grid, None, 200, 25, upright_top=False, ban=ban, tops=tops, pool="cpu")
        ctx.note("fallback plan", plan is not None)
    if plan is None and ban:  # the arm bans leave no plan: plan without them
        plan = yield from ctx.call(plan_row, *base, clutter, grid, None, 500, 40, upright_top=False, tops=tops, pool="cpu")
        ctx.note("row: planned without the arm bans", plan is not None)
    if plan is None:
        ctx.note("no row plan")
        return None
    ctx.note("row", {"y": round(plan["y"], 3), "x0": round(plan["x0"], 3), "cost": round(plan["cost"], 3), "stay": plan["stay"], "order": order, "tried": plan["tried"],
                     "span": plan.get("span"),
                     "steps": [(s.i, s.kind, s.k, np.round(s.dst, 3).tolist(), s.arm, [np.round(w, 3).tolist() for w in s.path], round(s.bottom, 3), s.deps)
                               for s in plan["steps"]]})
    return plan


def arrange(ctx, prompts, n, small_left=True):
    """The whole task: find the set, measure each, plan the row, move; then the head camera checks the row and what is out of place is
    redone until it is right, and both hands go home (skills.work_until_done)."""
    W = {"grid": None, "ok": False}
    ctx.mem["row_small_left"] = small_left

    def first(ctx,observed=None):
        """Find, measure, plan, move. -> False if nothing could be planned (no set found, no row plan)."""
        things = observed if observed is not None else (yield from find_set(ctx, prompts, n))
        grid = W["grid"] = yield from get_grid(ctx)
        ctx.mem["row_things"] = things
        if len(things) < 2:
            ctx.result["fail"] = f"found {len(things)}"
            return False
        if len(things) < n:
            ctx.note("only", len(things), "of", n, "found")
        extra=ctx.mem.pop("extra_family_view",None) if observed is None else None
        sample=things+[extra] if extra is not None else things
        for t in sample:
            t.info["first_head_size"]=(t.h,t.size)
        ctx.mem["row_things"]=sample
        ctx.mem["collect_family_views"]=extra is not None
        try:
            yield from measure_all(ctx,sample,prompts)
        finally:
            ctx.mem.pop("collect_family_views",None)
            ctx.mem["row_things"]=things
        if extra is not None:
            bad,votes=yield from ctx.call(family_outlier,sample,pool="cpu")
            ctx.note("sixth noun family comparison",np.round(extra.xy,3).tolist(),bad,votes)
            if bad is not None and bad<len(things):
                extra.k=bad
                things[bad]=extra
                ctx.note("verified family substitution",bad,np.round(extra.xy,3).tolist())
            ctx.note("set",None,[],"chosen",list(range(len(things))),
                     [(np.round(t.xy,3).tolist(),round(t.r,3),round(t.h,3),round(t.size,3)) for t in things])
            ctx.note("measured",sum(t.precise for t in things),"of",len(things),
                     [(t.k,round(t.h,3),round(t.r,3),round(t.size,3),t.precise) for t in things])
        if observed is None and len(things)==n:
            weak=doubtful_member(things,prompts)
            if weak is not None:
                ctx.note("unconfirmed generic member",weak.k,weak.found.prompt,np.round(weak.xy,4).tolist())
                # 不把无法确认的掩码搬进排列；它仍计作障碍，腾开视野后再查全套。
                things=[t for t in things if t is not weak]
                ctx.mem["row_things"]=things
        for k,t in enumerate(things):
            t.k=k
        yield from check_family_sizes(ctx,things)
        order = ordered(things, small_left)
        plan = yield from make_plan(ctx, things, order, grid)
        if plan is None:
            ctx.result["fail"] = "no plan"
            return False
        if len(things)<n:
            complete=yield from uncover(ctx,things,plan,prompts,n,grid)
            # 临时移位工作中的分派和阻塞只属于那一份局部计划。
            for key in ("row_ban","reach_repair","row_abort"):
                ctx.mem.pop(key,None)
            if complete is None:
                ctx.result["fail"]="still locating full set"
                return False
            return (yield from first(ctx,complete))
        ctx.result.pop("fail", None)
        ctx.mem["row_plan"] = plan
        W["ok"] = True
        n_ok, done, failed = yield from execute_row(ctx, plan, things, prompts, grid)
        ctx.note("moves", n_ok, "of", len(plan["steps"]), "failed", sorted(failed), check_row(things, order))
        ctx.result.update(moves=len(plan["steps"]), moved=n_ok, stay=len(plan["stay"]))
        return True

    def check(ctx):
        """The row as the head camera sees it now (see _look_row): done when every thing stands on its place in the planned row."""
        if not W["ok"]:
            return False, ("start", None)
        kind, new = yield from _look_row(ctx, prompts, n, W["grid"])
        return kind == "done", (kind, new)

    def idle(ctx):
        """Nothing can be done about it now: the hands leave the table (home), so the next look sees the row from there."""
        if not S.at_home(ctx):
            yield from S.go_home(ctx)
        return False

    def repair(ctx, what):
        """No row planned yet: start again. Moves to make: measure the things that moved, then make them. -> False when there is
        nothing it can do (a thing lost or lying down, no plan, no move could be made); then the hands go home first."""
        kind, new = what
        if kind == "start":
            ok = yield from first(ctx)
            return ok if ok else (yield from idle(ctx))
        if kind != "plan":
            return (yield from idle(ctx))
        things = ctx.mem.get("row_things") or []
        for t in things:
            if not t.precise and any(s.k == t.k for s in new["steps"]):
                yield from measure(ctx, t, prompts, 0 if t.xy[0] < 0 else 1)
        ctx.mem["row_plan"] = new
        n_ok, _, failed = yield from execute_row(ctx, new, things, prompts, W["grid"])
        ctx.note("repair moves", n_ok, "of", len(new["steps"]), "failed", sorted(failed))
        return True if n_ok > 0 else (yield from idle(ctx))

    yield from first(ctx)
    yield from S.work_until_done(ctx, check, repair)


def _in_place(t, target):
    """Whether thing t is on its place in the row: as close as a thing the plan leaves standing. A thing the hand let go and no look
    has seen moved since is where the hand let it go (the centre of its moved estimate, t.xy, can sit 1-2 cm off that point: it is
    the centre of the points' shadow, not the grasp reference the hand carried); any other thing is where it is believed to stand."""
    p = t.put if t.put is not None else t.xy
    return abs(float(p[0]) - float(target[0])) < STAY_DX and abs(float(p[1]) - float(target[1])) < STAY_DY


def _back_moves(ctx, things, plan, off, grid):
    """Moves that put the things `off` back on their places of the planned row, the others staying where they are (the row is not
    planned anew: a new plan from today's radii would shift places that are already taken). -> plan dict or None."""
    clutter = clutter_of(ctx, things)
    xy = np.array([t.xy for t in things], dtype=np.float64)
    rs = np.array([t.r for t in things], dtype=np.float64)
    hs = np.array([clearance_height(t) for t in things], dtype=np.float64)
    zts = {k: float(t.zt if t.zt > 0 else _zt_guess(t.h)) for k, t in enumerate(things)}
    T = {k: np.array(plan["targets"][k], dtype=np.float64) for k in range(len(things))}
    ban = {k: tuple(v) for k, v in ctx.mem.get("row_ban", {}).items() if v}
    tops = {t.k for t in things if t.top}
    got = yield from ctx.call(_order_moves, xy, rs, hs, zts, T, list(off), clutter, grid, ban=ban, tops=tops, pool="cpu")
    if got is None:
        return None
    steps, extra, _ = got
    _deps(steps, rs)
    return {"targets": plan["targets"], "steps": steps, "cost": float(extra), "y": plan["y"], "x0": plan["x0"],
            "stay": [k for k in plan["order"] if k not in off], "order": plan["order"], "tried": 1}


def _look_row(ctx, prompts, n, grid):
    """Look at the row again (from where the hands are when the head camera sees the things' places past them; else, or when a thing
    is not found from there, from the observation pose), match what is seen to the things (nearest to where each is believed to be),
    and compare each with its place in the planned row. -> ('done' (every thing on its place) | 'plan' (moves to make) | 'lost' |
    'lying' | 'noplan' | 'unseen', plan or None)."""
    things = ctx.mem.get("row_things") or []
    plan = ctx.mem.get("row_plan")
    if not things or plan is None:
        return "noplan", None
    places = np.array([[float(t.xy[0]), float(t.xy[1]), TZ + 0.5 * float(t.h)] for t in things])
    from_obs = not S.head_sees(ctx, places)[0]
    if from_obs:
        yield from S.observe_pose(ctx)
    while True:
        kind, ests, found = yield from _match_row(ctx, prompts, things)
        if kind != "lost" or from_obs:
            break
        ctx.note("check: look again from the observation pose")
        from_obs = True
        yield from S.observe_pose(ctx)
    if kind != "ok":
        return kind, None
    order = plan["order"]
    small_left = ctx.mem.get("row_small_left")
    if small_left is not None and ordered(things, small_left) != list(order):
        ctx.mem["row_abort"] = False
        now = ordered(things, small_left)
        ctx.note("check: the size order changed (a height cut by touch)", list(order), "->", now)
        new = yield from make_plan(ctx, things, now, grid)
        if new is None:
            return "noplan", None
        return ("done" if not new["steps"] else "plan"), new
    off = [k for k in order if not _in_place(things[k], plan["targets"][k])]
    ctx.note("check row", check_row(things, order), "off their places", off)
    if not off:
        return "done", plan
    if (yield from confirm_observed_row(ctx, prompts, things, list(order), off, small_left)):
        return "done", plan
    new = yield from _back_moves(ctx, things, plan, off, grid)
    if new is None:
        ctx.note("check: no moves back to the planned places; the row is planned again")
        new = yield from make_plan(ctx, things, order, grid, keep_row=(plan["y"], plan["x0"]))
    if new is None:
        return "noplan", None
    return ("done" if not new["steps"] else "plan"), new


def observed_row_geometry(xy, heights, radii, small_left):
    """在实拍中心上核一条横向直线、相邻空隙、同一套件沿行的大小变化。"""
    xy, h, r = np.asarray(xy), np.asarray(heights), np.asarray(radii)
    if len(xy) < 2 or not np.isfinite(xy).all() or not np.isfinite(h).all():
        return False
    dx = np.diff(xy[:, 0])
    # [src:common-sense] 以相邻可见物件的直径作队列间隙尺度。
    return (np.ptp(xy[:, 1]) <= 2 * STAY_DY and np.all(dx >= MIN_PITCH) and
            np.all(dx-r[:-1]-r[1:] <= 2*np.maximum(r[:-1],r[1:])) and
            np.all((1 if small_left else -1) * np.diff(h) > 0))


def distinct_head_masks(masks):
    # [src:measured] 同一固定相机中相邻两件之间至少有一个可见像素间隙。
    kernel=np.ones((3,3),np.uint8)
    return all(not np.any(cv2.dilate(a.astype(np.uint8),kernel) & b)
               for a,b in zip(masks,masks[1:]))



def confirm_observed_row(ctx, prompts, things, order, off, small_left):
    from . import _sort_nesting_dolls_by_size_posture as posture
    ordered_things = [things[k] for k in order]
    estimates = [item.found.coarse for item in ordered_things]
    if small_left is None or any(e is None or not e.ok for e in estimates):
        return False
    xy = np.array([e.centre for e in estimates])
    heights = [e.height for e in estimates]
    radii = [item.r for item in ordered_things]
    if not distinct_head_masks([item.found.mask for item in ordered_things]) or not observed_row_geometry(xy, heights, radii, small_left):
        return False
    if any(things[k].info.get("initial_standing_shape") is None for k in off):
        return False
    confirmed = xy.copy()
    for k in off:
        t = things[k]
        arm = int(t.found.coarse.centre[0] > 0)
        obs = yield from S.inspect(ctx, t.found, prompts, looks=("top","low"),
                                   arm=arm, only_arm=True, protect_subject=True)
        shape = None
        if obs is not None and obs.ok and not obs.info.get("suspect"):
            shape = yield from ctx.call(choose_reobserved_shape, obs, np.asarray(t.found.coarse.centre))
        orientation = "unknown" if shape is None else posture.assess(t.info["initial_standing_shape"],shape)[0]
        yield from _back_out(ctx,arm)
        ctx.note("placed member wrist verification", k, orientation,
                 None if shape is None else np.round(shape.centre,3).tolist())
        if orientation != "upright":
            return False
        confirmed[order.index(k)] = shape.centre
    if not observed_row_geometry(confirmed, heights, radii, small_left):
        return False
    # [src:measured] 腕相机撤离后重新拍全行，要求各件与原实拍逐一唯一对应，防止近看时带动邻件。
    found = yield from S.see(ctx,prompts,threshold=0.25,max_area=20000)
    if not found:
        return False
    yield from S.scene(ctx)
    fresh = yield from S.estimate_all(ctx,found[:12])
    matched = []
    for p in xy:
        possible = [e for e in fresh if e.ok and np.linalg.norm(np.asarray(e.centre)-p) <= SEE_TOL]
        if len(possible) != 1 or any(possible[0] is taken for taken in matched):
            return False
        matched.append(possible[0])
    final = [e.centre for e in matched]
    masks_by_estimate = {id(e): f.mask for e, f in zip(fresh, found)}
    final_masks = [masks_by_estimate[id(e)] for e in matched]
    ok = distinct_head_masks(final_masks) and observed_row_geometry(final, [e.height for e in matched], radii, small_left)
    ctx.note("full visible row after wrist verification", list(order), np.round(final,3).tolist(), bool(ok))
    return bool(ok)


def _match_row(ctx, prompts, things):
    """One head look: match what is seen to the things; a thing seen more than SEE_TOL from where it is believed to stand is taken to
    be where it is seen (and is measured again before it is grasped). -> ('ok' | 'lost' | 'lying' | 'unseen', ests, found)."""
    found = yield from S.see(ctx, prompts, threshold=0.25, max_area=20000)
    yield from S.scene(ctx)
    found = found[:12]
    if not found:
        return "unseen", None, None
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
            ctx.note("check: lost thing", t.k, "(fallen or out of view)")
            return "lost", None, None
        e = ests[match[t.k][1]]
        if e.height < 0.6 * t.h:
            ctx.note("check: thing", t.k, "seems to lie down", round(e.height, 3), "was", round(t.h, 3))
            return "lying", None, None
    ctx.note("check: offsets from where put", {t.k: round(match[t.k][0], 3) for t in things}, "from where let go",
             {t.k: round(float(np.linalg.norm(np.array(ests[match[t.k][1]].centre[:2]) - t.put)), 3) for t in things if t.put is not None})
    for t in things:
        d, i = match[t.k]
        e = ests[i]
        t.found = found[i]
        t.info["head_height"] = float(e.height)
        t.scene_i = _scene_match(ctx, found[i].mask)
        t.info["scene_all"] = _scene_parts(ctx, found[i].mask)
        if d > SEE_TOL:  # not where it was put: measure it again before grasping
            ctx.note("check: thing", t.k, "moved", round(d, 3))
            t.est, t.precise, t.put = e, False, None
            t.xy = np.array(e.centre, dtype=np.float64)
    return "ok", ests, found
